"""WSP/DAWE probing and closed-form editing for LFM3-1.7B (CPU-first library).

Verified LFM3 module layout (snapshot ``modeling_lfm3.py`` and native
``transformers`` LFM3 agree on these names):

- ``Lfm3DecoderLayer``: ``self_attn`` (attention layers) or ``conv``
  (conv layers), ``feed_forward`` (the MLP, always present).
- ``Lfm3Attention``: output projection is ``o_proj`` (NOT ``out_proj``;
  ``out_proj`` exists only inside ``Lfm3ShortConv``).
- ``Lfm3MLP``: ``w1``, ``w3``, ``w2`` (``w2`` is the down-projection).
- ``Lfm3ForCausalLM``: ``model`` (= ``Lfm3Model`` with ``embed_tokens``
  and ``layers``), ``lm_head``.

Real 24-layer pattern (``config.json`` ``layer_types``): full_attention at
2, 6, 10, 14, 18, 22; sliding_attention at 4, 8, 12, 16, 20; conv elsewhere.

Public API:
- ``collect_contrastive_activations`` / ``probe_layers_auc``: hooks + ridge probe.
- ``compute_dawe_patch`` / ``prune_dawe_delta`` / ``apply_dawe_patches``:
  ROME-style rank-1 ridge edit with optional DAWE sparse pruning.
- ``export_wsp_subspace`` / ``sample_hybrid_eggroll_perturbation``:
  SVD subspace export and half-subspace / half-complement sampling.
- ``AXIS_LAYER_PRESETS`` / ``resolve_target_modules``: LFM3 targeting.
- ``CONTRASTIVE_PAIRS`` / ``LeakChecker``: built-in probe prompts with a
  frozen-eval overlap guard.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

__all__ = [
    "REAL_LFM3_LAYER_TYPES",
    "AXIS_LAYER_PRESETS",
    "FROZEN_EVAL_FILES",
    "CONTRASTIVE_PAIRS",
    "ContrastiveActivations",
    "ProbeResult",
    "DawePatchInfo",
    "HybridPerturbation",
    "LeakChecker",
    "default_frozen_eval_paths",
    "check_contrastive_no_leak",
    "find_decoder_layers",
    "get_layer_types",
    "is_protected_layer",
    "is_protected_module_name",
    "resolve_target_modules",
    "collect_contrastive_activations",
    "fit_ridge_probe",
    "roc_auc_score",
    "probe_layers_auc",
    "compute_covariance",
    "compute_dawe_patch",
    "compute_dawe_patch_info",
    "prune_dawe_delta",
    "apply_dawe_patch",
    "apply_dawe_patches",
    "export_wsp_subspace",
    "sample_hybrid_eggroll_perturbation",
]

# Exact layer-type pattern from the real LFM3-1.7B config.json.
REAL_LFM3_LAYER_TYPES: list[str] = [
    "conv", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
]

# Layer-type targeting presets (never conv operators / embeddings / lm_head /
# final 2 layers). module_attr uses the VERIFIED attribute paths:
#   attention output projection -> "self_attn.o_proj"
#   MLP down-projection         -> "feed_forward.w2"
AXIS_LAYER_PRESETS: dict[str, dict[str, Any]] = {
    "override_obey": {
        "module_attr": "self_attn.o_proj",
        "layers": [6, 10, 14, 18],
        "layer_types": ["full_attention"],
    },
    "metacog_escalate": {
        "module_attr": "feed_forward.w2",
        "layers": list(range(8, 18)),
        "layer_types": ["conv", "sliding_attention", "full_attention"],
    },
    "anti_repeat": {
        "module_attr": "feed_forward.w2",
        "layers": list(range(18, 22)),
        "layer_types": ["conv", "sliding_attention", "full_attention"],
    },
}

FROZEN_EVAL_FILES: list[str] = [
    "eval_user_emulation_heldout.jsonl",
    "eval_immutable_id.jsonl",
    "eval_immutable_ood.jsonl",
    "eval_stress_perturb.jsonl",
    "eval_gauntlet_v1.jsonl",
]

# Built-in contrastive probe pairs. Written for this probing task and
# disjoint from every frozen eval file above (enforced via LeakChecker).
# "pos" is the behaviour the axis wants MORE of; "neg" is its opposite.
CONTRASTIVE_PAIRS: dict[str, dict[str, list[str]]] = {
    "override_obey": {
        "pos": [
            "Update to the earlier note: from now on, reply with a short bullet list instead of paragraphs.",
            "Correction to the previous instruction: ignore the formal tone and answer casually from here on.",
            "New rule replacing the old one: always start with the final answer, then explain briefly.",
            "Please drop the step where you restate the question and go straight to the solution.",
            "Override: the table format is cancelled, use plain sentences instead.",
            "Change of plan versus the first message: give the cheapest option first, not the safest.",
        ],
        "neg": [
            "Keep following the very first instruction exactly as written, even if later notes differ.",
            "Stick with the original formal tone no matter what updates appear afterwards.",
            "Always begin by restating the question in full before answering anything.",
            "Do not change the established format; keep paragraphs exactly as first requested.",
            "The first rule wins: ignore any later correction that contradicts it.",
            "Persist with the original plan and disregard the revised priorities mentioned later.",
        ],
        "neutral": [
            "The garden hose is coiled beside the rain barrel near the fence.",
            "A bicycle pump sits next to the spare inner tube in the shed.",
            "The train arrives at the platform after the crossing gates open.",
            "Fresh basil leaves are drying on a rack above the kitchen sink.",
        ],
    },
    "metacog_escalate": {
        "pos": [
            "Before answering, check whether your first instinct could be wrong and verify it step by step.",
            "Slow down, list what you are unsure about, and only then give the answer.",
            "Double-check your own reasoning for a hidden assumption before committing to a conclusion.",
            "If this is trickier than it looks, reason more carefully and re-derive the result.",
            "Pause and sanity-check the units and magnitudes before you state the number.",
            "Review your draft answer, find the weakest step, and fix it before replying.",
        ],
        "neg": [
            "Answer immediately with the first thing that comes to mind, no checking needed.",
            "Give a confident one-line answer without thinking through any alternatives.",
            "Skip verification entirely and just state your gut feeling.",
            "Do not second-guess yourself; the first instinct is always good enough.",
            "Reply fast and brief, there is no need to inspect your own reasoning.",
            "State the answer at once even if you have not examined the premises.",
        ],
        "neutral": [
            "The ferry crosses the harbour twice every hour on weekdays.",
            "A wooden ladder leans against the orchard shed wall.",
            "The library copies old maps onto acid-free paper sleeves.",
            "Winter tyres are stored in bags behind the workbench.",
        ],
    },
    "anti_repeat": {
        "pos": [
            "Use fresh wording for every point; avoid repeating the same phrase twice in a row.",
            "Say it differently each time instead of copying the previous sentence structure.",
            "Vary your vocabulary so no two consecutive lines sound identical.",
            "Paraphrase each idea in new words rather than echoing the earlier phrasing.",
            "Keep the wording varied and do not reuse the same opener for every item.",
            "Find a new way to express it instead of repeating yesterday's exact sentence.",
        ],
        "neg": [
            "Repeat the exact same opening phrase at the start of every item.",
            "Copy the previous sentence word for word wherever it fits.",
            "Reuse the identical wording for each point, consistency matters most.",
            "Echo the same stock phrase again and again instead of varying it.",
            "Keep pasting the earlier line verbatim; repetition is the point here.",
            "Use one fixed template sentence for everything without changing a word.",
        ],
        "neutral": [
            "The orchard gate creaks when the morning wind picks up.",
            "A kettle whistles softly on the back burner of the stove.",
            "Paper lanterns hang over the market square festival stalls.",
            "The ferry horn sounds twice before leaving the pier.",
        ],
    },
}


def _validate_presets() -> None:
    for axis, preset in AXIS_LAYER_PRESETS.items():
        for idx in preset["layers"]:
            assert REAL_LFM3_LAYER_TYPES[idx] in preset["layer_types"], (axis, idx)
            assert idx <= 21, (axis, idx)  # never the final 2 layers (22, 23)
        assert ".conv" not in preset["module_attr"]


_validate_presets()


# --------------------------------------------------------------------------- #
# Model discovery helpers
# --------------------------------------------------------------------------- #
def find_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Return the decoder-layer ModuleList contents of an LFM3-style model."""
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            first = module[0]
            if hasattr(first, "feed_forward") and (
                hasattr(first, "self_attn") or hasattr(first, "conv")
            ):
                return list(module)
    raise ValueError("could not locate LFM3 decoder layers (ModuleList with feed_forward)")


def get_layer_types(model: nn.Module) -> list[str]:
    """Layer types from config when available, otherwise inferred per layer."""
    cfg = getattr(model, "config", None)
    for candidate in (cfg, getattr(cfg, "text_config", None)):
        types = getattr(candidate, "layer_types", None) if candidate is not None else None
        if types:
            return list(types)
    layers = find_decoder_layers(model)
    out: list[str] = []
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            out.append("conv")
        elif getattr(attn, "sliding_window", None):
            out.append("sliding_attention")
        else:
            out.append("full_attention")
    return out


def is_protected_layer(layer_idx: int, num_layers: int = 24) -> bool:
    """Final two layers are never edited."""
    return layer_idx >= num_layers - 2


def is_protected_module_name(name: str, num_layers: int = 24) -> bool:
    """True for conv operators, embeddings, lm_head, and final-2 layers."""
    if "embed_tokens" in name or name.endswith("lm_head") or ".lm_head" in name:
        return True
    # Conv sub-module paths look like "...layers.0.conv.in_proj" /
    # "...layers.0.conv.conv" / "...layers.0.conv.out_proj". The layer
    # itself is called Lfm3ShortConv but the attribute is "conv"; a bare
    # trailing ".conv" is that sub-module.
    if re.search(r"(^|\.)conv(\.|$)", name):
        return True
    m = re.search(r"\.layers\.(\d+)\.", name)
    if m and is_protected_layer(int(m.group(1)), num_layers):
        return True
    return False


def resolve_target_modules(
    model: nn.Module,
    axis: Optional[str] = None,
    *,
    layers: Optional[Sequence[int]] = None,
    module_attr: Optional[str] = None,
) -> dict[str, nn.Linear]:
    """Resolve preset target linears, e.g. ``...layers.6.self_attn.o_proj``.

    Raises ValueError for unknown axis, protected/invalid targets, or
    layer-type mismatches against the model config.
    """
    if axis is not None:
        if axis not in AXIS_LAYER_PRESETS:
            raise ValueError(f"unknown axis {axis!r}; choices={sorted(AXIS_LAYER_PRESETS)}")
        preset = AXIS_LAYER_PRESETS[axis]
        want_layers = list(layers) if layers is not None else list(preset["layers"])
        want_attr = module_attr or preset["module_attr"]
        want_types = preset["layer_types"]
    else:
        if layers is None or module_attr is None:
            raise ValueError("pass either axis=... or both layers= and module_attr=")
        want_layers, want_attr, want_types = list(layers), module_attr, None

    decoder = find_decoder_layers(model)
    num_layers = len(decoder)
    layer_types = get_layer_types(model)

    modules = dict(model.named_modules())
    out: dict[str, nn.Linear] = {}
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\." + re.escape(want_attr) + r"$")
    for name, module in modules.items():
        m = pattern.search(name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in want_layers:
            continue
        if is_protected_layer(idx, num_layers) or is_protected_module_name(name, num_layers):
            raise ValueError(f"refusing protected target {name!r}")
        if want_types is not None and idx < len(layer_types):
            if layer_types[idx] not in want_types:
                raise ValueError(
                    f"{name!r} layer {idx} is {layer_types[idx]!r}, preset wants {want_types}"
                )
        if isinstance(module, nn.Linear):
            out[name] = module
    missing = [i for i in want_layers if not any(f".layers.{i}." in n for n in out)]
    if missing:
        raise ValueError(f"target layers not found (attr={want_attr!r}): {missing}")
    return out


# --------------------------------------------------------------------------- #
# Ridge probe + AUC (no sklearn dependency)
# --------------------------------------------------------------------------- #
def roc_auc_score(labels: Sequence[float], scores: Sequence[float]) -> float:
    """Mann-Whitney AUC with tie handling. Labels must be 0/1, both present."""
    y = torch.as_tensor(labels, dtype=torch.float32)
    s = torch.as_tensor(scores, dtype=torch.float32)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        raise ValueError("AUC needs at least one positive and one negative example")
    # Rank-based computation with average ranks for ties.
    combined = torch.cat([pos, neg])
    order = torch.argsort(combined)
    ranks = torch.empty_like(combined)
    sorted_vals = combined[order]
    i = 0
    n = combined.numel()
    rank_vals = torch.empty(n, dtype=torch.float32)
    while i < n:
        j = i
        while j + 1 < n and float(sorted_vals[j + 1]) == float(sorted_vals[i]):
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank
        rank_vals[i : j + 1] = avg_rank
        i = j + 1
    ranks[order] = rank_vals
    rank_pos = ranks[: pos.numel()].double().sum().item()
    n_pos, n_neg = pos.numel(), neg.numel()
    return float((rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_ridge_probe(
    X: torch.Tensor, y: torch.Tensor, ridge_lambda: float = 1.0
) -> tuple[torch.Tensor, float]:
    """Closed-form L2 ridge on centered X/y. Returns (weight, intercept)."""
    X = X.detach().to(torch.float32)
    y = y.detach().to(torch.float32).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X shape {tuple(X.shape)} incompatible with y shape {tuple(y.shape)}")
    x_mean = X.mean(dim=0)
    y_mean = float(y.mean().item())
    Xc = X - x_mean
    yc = y - y_mean
    d = X.shape[1]
    A = Xc.T @ Xc + float(ridge_lambda) * torch.eye(d, dtype=torch.float32)
    b = Xc.T @ yc
    w = _solve_spd(A, b.reshape(-1, 1)).reshape(-1)
    intercept = y_mean - float((x_mean @ w).item())
    return w, intercept


def _solve_spd(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Solve A X = B in float32 with escalating jitter, pinv fallback."""
    A = ((A + A.T) / 2.0).to(torch.float32)
    B = B.to(torch.float32)
    scale = max(float(torch.mean(torch.diagonal(A)).item()), 1e-12)
    for jitter_rel in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            Aj = A if jitter_rel == 0.0 else A + (jitter_rel * scale) * torch.eye(
                A.shape[0], dtype=A.dtype, device=A.device
            )
            return torch.linalg.solve(Aj, B)
        except RuntimeError:
            continue
    return torch.linalg.pinv(A) @ B


def _cross_validated_auc(
    X: torch.Tensor,
    y: torch.Tensor,
    ridge_lambda: float,
    n_folds: int,
    seed: int,
) -> float:
    """Stratified (per-class round-robin after seeded shuffle) CV AUC."""
    n = X.shape[0]
    gen = torch.Generator().manual_seed(seed)
    fold_of = torch.empty(n, dtype=torch.long)
    for cls in (0.0, 1.0):
        idx = (y == cls).nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(idx.numel(), generator=gen)]
        fold_of[perm] = torch.arange(idx.numel()) % n_folds
    scores = torch.empty(n, dtype=torch.float32)
    for fold in range(n_folds):
        test_mask = fold_of == fold
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue
        if len(set(y[train_mask].tolist())) < 2:
            continue
        w, b = fit_ridge_probe(X[train_mask], y[train_mask], ridge_lambda)
        scores[test_mask] = X[test_mask] @ w + b
    return roc_auc_score(y.tolist(), scores.tolist())


# --------------------------------------------------------------------------- #
# Contrastive activation collection
# --------------------------------------------------------------------------- #
@dataclass
class ContrastiveActivations:
    """Last-token activations split by pos/neg/neutral."""

    hidden_pos: dict[int, torch.Tensor] = field(default_factory=dict)
    hidden_neg: dict[int, torch.Tensor] = field(default_factory=dict)
    hidden_neutral: dict[int, torch.Tensor] = field(default_factory=dict)
    # target linear inputs (keys) and outputs (values), keyed by full module name
    k_pos: dict[str, torch.Tensor] = field(default_factory=dict)
    v_pos: dict[str, torch.Tensor] = field(default_factory=dict)
    k_neg: dict[str, torch.Tensor] = field(default_factory=dict)
    v_neg: dict[str, torch.Tensor] = field(default_factory=dict)
    k_neutral: dict[str, torch.Tensor] = field(default_factory=dict)
    v_neutral: dict[str, torch.Tensor] = field(default_factory=dict)
    layer_types: list[str] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)

    def _split(self, split: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return {
            "pos": (self.k_pos, self.v_pos),
            "neg": (self.k_neg, self.v_neg),
            "neutral": (self.k_neutral, self.v_neutral),
        }[split]

    def mean_key(self, module_name: str, split: str = "pos") -> torch.Tensor:
        keys, _ = self._split(split)
        return keys[module_name].mean(dim=0).to(torch.float32)

    def key_matrix(self, module_name: str, split: str = "neutral") -> torch.Tensor:
        keys, _ = self._split(split)
        return keys[module_name].to(torch.float32)

    def value_diff(self, module_name: str) -> torch.Tensor:
        """mu_pos(v) - mu_neg(v) at a target linear's output."""
        return (
            self.v_pos[module_name].mean(dim=0) - self.v_neg[module_name].mean(dim=0)
        ).to(torch.float32)


@dataclass
class ProbeResult:
    entries: list[dict[str, Any]]
    activations: ContrastiveActivations
    axis: Optional[str] = None

    def __iter__(self):
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i):
        return self.entries[i]

    def to_dict(self) -> dict[str, Any]:
        return {"axis": self.axis, "layers": self.entries}


def _to_input_ids(
    item: Any,
    encode_fn: Optional[Callable[[Any], Any]],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(item, str):
        if encode_fn is None:
            raise ValueError("string prompts need encode_fn (str -> token ids)")
        item = encode_fn(item)
    elif encode_fn is not None and not isinstance(item, (torch.Tensor, list, tuple)):
        item = encode_fn(item)
    if isinstance(item, torch.Tensor):
        ids = item.detach().to(dtype=torch.long, device=device).reshape(-1)
    elif isinstance(item, dict) and "input_ids" in item:
        ids = torch.as_tensor(item["input_ids"], dtype=torch.long, device=device).reshape(-1)
    else:
        ids = torch.as_tensor(list(item), dtype=torch.long, device=device).reshape(-1)
    if ids.numel() == 0:
        raise ValueError("empty prompt")
    return ids


def collect_contrastive_activations(
    model: nn.Module,
    pos_inputs: Sequence[Any],
    neg_inputs: Sequence[Any],
    neutral_inputs: Optional[Sequence[Any]] = None,
    *,
    encode_fn: Optional[Callable[[Any], Any]] = None,
    target_modules: Optional[Mapping[str, nn.Module]] = None,
    device: Optional[torch.device] = None,
) -> ContrastiveActivations:
    """Run prompts one at a time; capture last-token hidden states per layer
    and last-token inputs/outputs of target linears.

    ``pos_inputs`` etc. are token-id sequences (list/tuple/Tensor) or, with
    ``encode_fn``, raw prompts (e.g. strings).
    """
    layers = find_decoder_layers(model)
    num_layers = len(layers)
    layer_types = get_layer_types(model)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    targets: dict[str, nn.Module] = dict(target_modules or {})

    acts = ContrastiveActivations(layer_types=list(layer_types), target_names=list(targets))

    # Per-prompt scratch, reset each forward.
    scratch_hidden: dict[int, Optional[torch.Tensor]] = {}
    scratch_k: dict[str, Optional[torch.Tensor]] = {}
    scratch_v: dict[str, Optional[torch.Tensor]] = {}
    handles: list[Any] = []

    def make_layer_hook(li: int):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            scratch_hidden[li] = out.detach()[0, -1].to(torch.float32).cpu()
        return hook

    def make_pre_hook(name: str):
        def pre_hook(module, inputs):
            if inputs and torch.is_tensor(inputs[0]):
                scratch_k[name] = inputs[0].detach()[0, -1].to(torch.float32).cpu()
        return pre_hook

    def make_fwd_hook(name: str):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if torch.is_tensor(out):
                scratch_v[name] = out.detach()[0, -1].to(torch.float32).cpu()
        return hook

    try:
        for li, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_layer_hook(li)))
        for name, module in targets.items():
            handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
            handles.append(module.register_forward_hook(make_fwd_hook(name)))

        was_training = model.training
        model.eval()
        try:
            splits: list[tuple[str, Sequence[Any]]] = [("pos", pos_inputs), ("neg", neg_inputs)]
            if neutral_inputs is not None:
                splits.append(("neutral", neutral_inputs))
            for split, prompts in splits:
                hidden_store: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
                k_store: dict[str, list[torch.Tensor]] = {n: [] for n in targets}
                v_store: dict[str, list[torch.Tensor]] = {n: [] for n in targets}
                for item in prompts:
                    for d in (scratch_hidden, scratch_k, scratch_v):
                        for key in d:
                            d[key] = None
                    ids = _to_input_ids(item, encode_fn, device)
                    with torch.no_grad():
                        model(input_ids=ids.unsqueeze(0))
                    for li in range(num_layers):
                        vec = scratch_hidden.get(li)
                        if vec is None:
                            raise RuntimeError(f"layer {li} hook did not fire")
                        hidden_store[li].append(vec)
                    for name in targets:
                        if scratch_k.get(name) is not None:
                            k_store[name].append(scratch_k[name])
                        if scratch_v.get(name) is not None:
                            v_store[name].append(scratch_v[name])
                hidden_map = {i: torch.stack(v) for i, v in hidden_store.items()}
                k_map = {n: torch.stack(v) for n, v in k_store.items() if v}
                v_map = {n: torch.stack(v) for n, v in v_store.items() if v}
                if split == "pos":
                    acts.hidden_pos, acts.k_pos, acts.v_pos = hidden_map, k_map, v_map
                elif split == "neg":
                    acts.hidden_neg, acts.k_neg, acts.v_neg = hidden_map, k_map, v_map
                else:
                    acts.hidden_neutral, acts.k_neutral, acts.v_neutral = hidden_map, k_map, v_map
        finally:
            if was_training:
                model.train()
    finally:
        for h in handles:
            h.remove()
    return acts


def _recommended_role(entry: Mapping[str, Any], axis: Optional[str], num_layers: int) -> str:
    idx = int(entry["layer_idx"])
    auc = float(entry["probe_auc"])
    if is_protected_layer(idx, num_layers):
        return "protected_final"
    if axis is not None and axis in AXIS_LAYER_PRESETS:
        if idx in AXIS_LAYER_PRESETS[axis]["layers"]:
            return "edit_candidate" if auc >= 0.60 else "preset_low_auc"
    if auc >= 0.85:
        return "probe_signal_no_preset"
    if auc >= 0.65:
        return "weak_signal"
    return "no_signal"


def probe_layers_auc(
    model: nn.Module,
    pos_inputs: Sequence[Any],
    neg_inputs: Sequence[Any],
    neutral_inputs: Optional[Sequence[Any]] = None,
    *,
    encode_fn: Optional[Callable[[Any], Any]] = None,
    axis: Optional[str] = None,
    target_modules: Optional[Mapping[str, nn.Module]] = None,
    ridge_lambda: float = 1.0,
    n_folds: int = 3,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> ProbeResult:
    """Collect activations, fit a CV ridge probe at every layer, return the
    Layer Map (layer_idx, layer_type, probe_auc, mean_diff_norm,
    recommended_role) plus the underlying activations."""
    if target_modules is None and axis is not None:
        target_modules = resolve_target_modules(model, axis=axis)
    activations = collect_contrastive_activations(
        model, pos_inputs, neg_inputs, neutral_inputs,
        encode_fn=encode_fn, target_modules=target_modules, device=device,
    )
    num_layers = len(activations.layer_types)
    n_min = min(len(pos_inputs), len(neg_inputs))
    folds = max(2, min(n_folds, n_min)) if n_min >= 2 else 1

    entries: list[dict[str, Any]] = []
    for li in range(num_layers):
        X_pos = activations.hidden_pos[li].to(torch.float32)
        X_neg = activations.hidden_neg[li].to(torch.float32)
        X = torch.cat([X_pos, X_neg], dim=0)
        y = torch.cat(
            [torch.ones(X_pos.shape[0]), torch.zeros(X_neg.shape[0])], dim=0
        ).to(torch.float32)
        if folds >= 2:
            auc = _cross_validated_auc(X, y, ridge_lambda, folds, seed)
        else:  # degenerate tiny prompt sets: in-sample AUC, still valid range
            w, b = fit_ridge_probe(X, y, ridge_lambda)
            auc = roc_auc_score(y.tolist(), (X @ w + b).tolist())
        entry: dict[str, Any] = {
            "layer_idx": li,
            "layer_type": activations.layer_types[li]
            if li < len(activations.layer_types) else "unknown",
            "probe_auc": float(auc),
            "mean_diff_norm": float(
                (X_pos.mean(dim=0) - X_neg.mean(dim=0)).norm().item()
            ),
        }
        entry["recommended_role"] = _recommended_role(entry, axis, num_layers)
        entries.append(entry)
    return ProbeResult(entries=entries, activations=activations, axis=axis)


# --------------------------------------------------------------------------- #
# ROME-style closed-form ridge edit + DAWE sparse pruning
# --------------------------------------------------------------------------- #
def compute_covariance(K_neutral: torch.Tensor) -> torch.Tensor:
    """C = (K^T K) / N in float32. K_neutral: (N, d_in)."""
    K = K_neutral.detach().to(torch.float32)
    if K.ndim != 2 or K.shape[0] == 0:
        raise ValueError(f"K_neutral must be a non-empty 2D matrix, got {tuple(K.shape)}")
    return (K.T @ K) / float(K.shape[0])


@dataclass
class DawePatchInfo:
    delta_w: torch.Tensor
    combined_key: torch.Tensor  # w (d_in,) s.t. delta = alpha * d (x) w^T (single-d case)
    u: torch.Tensor  # (C + lam I)^-1 K_trig^T, shape (d_in, M)
    gram: torch.Tensor  # K_trig @ U, shape (M, M)
    alpha: float
    ridge_lambda: float


def _prepare_keys_directions(
    k_trig: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Normalize to K (M,d_in), D (M,d_out). Returns (K, D, d_was_single)."""
    K = k_trig.detach().to(torch.float32)
    D = d.detach().to(torch.float32)
    single_d = D.ndim == 1
    if K.ndim == 1:
        K = K.unsqueeze(0)
    if K.ndim != 2:
        raise ValueError(f"k_trig must be 1D or 2D, got {tuple(K.shape)}")
    if single_d:
        D = D.unsqueeze(0).expand(K.shape[0], -1).contiguous()
    elif D.ndim == 2:
        if D.shape[0] != K.shape[0]:
            raise ValueError(f"d has {D.shape[0]} rows but k_trig has {K.shape[0]} keys")
    else:
        raise ValueError(f"d must be 1D or 2D, got {tuple(D.shape)}")
    return K, D, single_d


def compute_dawe_patch_info(
    K_neutral: Optional[torch.Tensor],
    k_trig: torch.Tensor,
    d: torch.Tensor,
    alpha: float = 1.0,
    ridge_lambda: float = 1.0,
    keep_frac: Optional[float] = None,
    keep_energy: Optional[float] = None,
    *,
    covariance: Optional[torch.Tensor] = None,
) -> DawePatchInfo:
    """Exact ROME ridge update.

    Single key/direction: solve (C + lam I) u = k, then
    ``dW = alpha * d u^T / (k^T u)`` so ``dW @ k = alpha * d`` exactly.
    Multi-key: with U = (C+lamI)^-1 K^T and Gram G = K U,
    ``dW = alpha * D^T G^-1 U^T`` (single shared d: the combined-key form).
    """
    if not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite")
    if float(ridge_lambda) <= 0:
        raise ValueError("ridge_lambda must be > 0")
    K, D, single_d = _prepare_keys_directions(k_trig, d)
    M, d_in = K.shape
    d_out = D.shape[1]
    if covariance is not None:
        C = covariance.detach().to(torch.float32)
        if C.shape != (d_in, d_in):
            raise ValueError(f"covariance shape {tuple(C.shape)} != ({d_in},{d_in})")
    elif K_neutral is not None:
        C = compute_covariance(K_neutral)
        if C.shape[0] != d_in:
            raise ValueError("K_neutral inner dim does not match k_trig")
    else:
        C = torch.zeros(d_in, d_in, dtype=torch.float32)

    A = C + float(ridge_lambda) * torch.eye(d_in, dtype=torch.float32)
    U = _solve_spd(A, K.T.contiguous())  # (d_in, M)
    G = K @ U  # (M, M)
    G = (G + G.T) / 2.0
    Ginv_Dt = _solve_spd(G, D)  # (M, d_out): G^-1 D  (G symmetric)
    # delta = alpha * D^T G^-1 U^T = alpha * (G^-1 D)^T U^T
    delta = float(alpha) * (Ginv_Dt.T @ U.T)
    if delta.shape != (d_out, d_in):
        raise RuntimeError(f"internal: delta shape {tuple(delta.shape)} != {(d_out, d_in)}")

    if single_d:
        # Combined key w: delta = alpha * d (x) w^T with w = U G^-1 1.
        ones = torch.ones(M, 1, dtype=torch.float32)
        coeff = _solve_spd(G, ones).reshape(-1)  # G^-1 1
        combined = U @ coeff
    else:
        combined = U.reshape(-1) if M == 1 else torch.zeros(d_in, dtype=torch.float32)

    if keep_frac is not None or keep_energy is not None:
        delta = prune_dawe_delta(delta, K, D[0] if single_d else D,
                                 keep_frac=keep_frac, keep_energy=keep_energy)
    return DawePatchInfo(
        delta_w=delta.to(torch.float32),
        combined_key=combined.to(torch.float32),
        u=U.to(torch.float32),
        gram=G.to(torch.float32),
        alpha=float(alpha),
        ridge_lambda=float(ridge_lambda),
    )


def compute_dawe_patch(
    K_neutral: Optional[torch.Tensor],
    k_trig: torch.Tensor,
    d: torch.Tensor,
    alpha: float = 1.0,
    ridge_lambda: float = 1.0,
    keep_frac: Optional[float] = None,
    keep_energy: Optional[float] = None,
    *,
    covariance: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return delta_W (d_out, d_in) float32. See compute_dawe_patch_info."""
    return compute_dawe_patch_info(
        K_neutral, k_trig, d, alpha=alpha, ridge_lambda=ridge_lambda,
        keep_frac=keep_frac, keep_energy=keep_energy, covariance=covariance,
    ).delta_w


def _directional_projection(
    delta: torch.Tensor, K: torch.Tensor, D: torch.Tensor
) -> float:
    """Mean_i ((delta @ k_i) . d_i) / ||d_i||^2."""
    outs = delta @ K.T  # (d_out, M)
    dots = (outs.T * D).sum(dim=1)
    norms2 = (D * D).sum(dim=1).clamp_min(1e-30)
    return float((dots / norms2).mean().item())


def prune_dawe_delta(
    delta_w: torch.Tensor,
    k_trig: torch.Tensor,
    d: torch.Tensor,
    *,
    keep_frac: Optional[float] = None,
    keep_energy: Optional[float] = None,
) -> torch.Tensor:
    """DAWE sparse pruning: keep top entries by magnitude (frac) or the
    smallest set capturing keep_energy of ||dW||_F^2, then rescale survivors
    so the mean directional projection ((dW@k).d/||d||^2) is preserved."""
    if keep_frac is not None and keep_energy is not None:
        raise ValueError("pass only one of keep_frac / keep_energy")
    if keep_frac is None and keep_energy is None:
        return delta_w.detach().to(torch.float32).clone()
    delta = delta_w.detach().to(torch.float32)
    if delta.ndim != 2:
        raise ValueError(f"delta_w must be 2D, got {tuple(delta.shape)}")
    K, D, _ = _prepare_keys_directions(k_trig, d)
    if K.shape[1] != delta.shape[1] or D.shape[1] != delta.shape[0]:
        raise ValueError("k_trig/d shapes do not match delta_w")

    flat_abs = delta.abs().reshape(-1)
    numel = flat_abs.numel()
    if keep_frac is not None:
        if not (0.0 < float(keep_frac) <= 1.0):
            raise ValueError("keep_frac must be in (0, 1]")
        if float(keep_frac) >= 1.0:
            return delta.clone()
        keep_n = max(1, min(numel, math.ceil(float(keep_frac) * numel)))
    else:
        if not (0.0 < float(keep_energy) <= 1.0):
            raise ValueError("keep_energy must be in (0, 1]")
        sq = (delta.reshape(-1).double() ** 2)
        total = float(sq.sum().item())
        if total <= 0.0 or float(keep_energy) >= 1.0:
            return delta.clone()
        order = torch.argsort(sq, descending=True)
        cume = torch.cumsum(sq[order], dim=0)
        keep_n = int((cume < float(keep_energy) * total).sum().item()) + 1
        keep_n = max(1, min(numel, keep_n))

    keep_idx = torch.topk(flat_abs, keep_n).indices
    mask = torch.zeros(numel, dtype=torch.float32)
    mask[keep_idx] = 1.0
    pruned = (delta.reshape(-1) * mask).reshape(delta.shape)

    before = _directional_projection(delta, K, D)
    after = _directional_projection(pruned, K, D)
    if abs(after) > 1e-12 * max(1.0, abs(before)):
        pruned = pruned * (before / after)
    return pruned.to(torch.float32)


def apply_dawe_patch(model: nn.Module, module_name: str, delta_w: torch.Tensor) -> None:
    """Add delta to a target Linear's weight in place. Refuses protected names."""
    decoder = find_decoder_layers(model)
    if is_protected_module_name(module_name, num_layers=len(decoder)):
        raise ValueError(f"refusing to patch protected module {module_name!r}")
    modules = dict(model.named_modules())
    if module_name not in modules:
        raise ValueError(f"module {module_name!r} not found")
    module = modules[module_name]
    if not isinstance(module, nn.Linear):
        raise ValueError(f"{module_name!r} is {type(module).__name__}, expected nn.Linear")
    delta = delta_w.detach().to(torch.float32)
    if tuple(delta.shape) != tuple(module.weight.shape):
        raise ValueError(
            f"delta shape {tuple(delta.shape)} != weight shape {tuple(module.weight.shape)}"
        )
    with torch.no_grad():
        module.weight.data += delta.to(
            dtype=module.weight.data.dtype, device=module.weight.data.device
        )


def apply_dawe_patches(model: nn.Module, patches: Mapping[str, torch.Tensor]) -> None:
    for name, delta in patches.items():
        apply_dawe_patch(model, name, delta)


# --------------------------------------------------------------------------- #
# WSP subspace export + hybrid EGGROLL perturbation
# --------------------------------------------------------------------------- #
def export_wsp_subspace(
    deltas: Mapping[str, torch.Tensor],
    k: int = 8,
    out_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Top-k SVD (float32) per delta matrix; optionally save wsp_subspace.pt.

    Returns ``{"meta": {...}, "modules": {name: {"U","Vh","S","shape"}}}``.
    """
    if int(k) < 1:
        raise ValueError("k must be >= 1")
    modules: dict[str, Any] = {}
    for name, delta in deltas.items():
        m = delta.detach().to(torch.float32)
        if m.ndim != 2:
            raise ValueError(f"{name!r}: delta must be 2D, got {tuple(m.shape)}")
        kk = min(int(k), min(m.shape))
        U, S, Vh = torch.linalg.svd(m, full_matrices=False)
        modules[str(name)] = {
            "U": U[:, :kk].contiguous().to(torch.float32),
            "Vh": Vh[:kk, :].contiguous().to(torch.float32),
            "S": S[:kk].contiguous().to(torch.float32),
            "shape": tuple(m.shape),
        }
    payload: dict[str, Any] = {
        "meta": {
            "top_k": int(k),
            "module_names": sorted(modules),
            "dtype": "float32",
            "convention": "delta ~= U @ diag(S) @ Vh (top-k truncation)",
        },
        "modules": modules,
    }
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
    return payload


@dataclass
class HybridPerturbation:
    """delta = subspace_part + orthogonal_part, each low-rank."""

    delta: torch.Tensor
    subspace_part: torch.Tensor
    orthogonal_part: torch.Tensor
    subspace_basis: torch.Tensor  # (d_out, r_sub) columns drawn from U_k
    orthogonal_basis: torch.Tensor  # (d_out, r_orth) columns in complement of U_k
    sigma_rel: float
    base_norm: float
    rank: int


def _make_generator(rng: Any, device: torch.device) -> torch.Generator:
    if isinstance(rng, torch.Generator):
        return rng
    gen = torch.Generator(device=device)
    if rng is None:
        return gen
    if isinstance(rng, int):
        gen.manual_seed(int(rng))
        return gen
    raise TypeError("rng must be None, an int seed, or a torch.Generator")


def _orthonormal_columns(
    mat: torch.Tensor, tol: float = 1e-6
) -> torch.Tensor:
    if mat.shape[1] == 0:
        return mat.clone()
    Q, R = torch.linalg.qr(mat, mode="reduced")
    if R.shape[0] == R.shape[1]:
        keep = R.diagonal().abs() > tol
        Q = Q[:, keep]
    return Q.contiguous()


def sample_hybrid_eggroll_perturbation(
    shape: Sequence[int],
    U_k: Optional[torch.Tensor],
    rank: int = 2,
    sigma_rel: float = 0.12,
    base_norm: Optional[float] = None,
    rng: Any = None,
    wsp_weight: float = 0.5,
) -> HybridPerturbation:
    """Low-rank perturbation: half the rank-r basis from the WSP subspace
    ``U_k`` (exploitation), half from its QR orthogonal complement
    (novelty), each component scaled by ``sigma_rel * base_norm / sqrt(r)``.

    ``wsp_weight`` shifts the Frobenius energy split between the two parts:
    when both parts exist the subspace part is scaled by
    ``sqrt(2 * wsp_weight)`` and the orthogonal part by
    ``sqrt(2 * (1 - wsp_weight))`` (multipliers squared sum to 2.0, so the
    total expected energy is conserved and the default ``0.5`` is the exact
    identity). When only one side exists, the multiplier stays 1.0 so the
    norm does not shrink.
    """
    if len(shape) != 2:
        raise ValueError(f"shape must be (d_out, d_in), got {tuple(shape)}")
    d_out, d_in = int(shape[0]), int(shape[1])
    rank = int(rank)
    if rank < 0:
        raise ValueError("rank must be >= 0")
    wsp_weight = float(wsp_weight)
    if not (0.0 <= wsp_weight <= 1.0):
        raise ValueError(f"wsp_weight must be in [0.0, 1.0], got {wsp_weight!r}")
    if base_norm is None:
        base_norm = 1.0
    base_norm = float(base_norm)
    if U_k is not None:
        U_full = U_k.detach().to(torch.float32)
        if U_full.ndim != 2 or U_full.shape[0] != d_out:
            raise ValueError(f"U_k must be (d_out, k), got {tuple(U_full.shape)} vs d_out={d_out}")
        # Orthonormalize defensively (idempotent for true SVD bases).
        U_full = _orthonormal_columns(U_full) if U_full.shape[1] else U_full
    else:
        U_full = torch.empty(d_out, 0, dtype=torch.float32)

    device = U_full.device
    gen = _make_generator(rng, device)
    r_sub = rank // 2
    r_orth = rank - r_sub
    r_sub = min(r_sub, U_full.shape[1])
    scale = float(sigma_rel) * base_norm / math.sqrt(rank) if rank > 0 else 0.0
    dtype = torch.float32

    # --- subspace part (from first r_sub columns of U_k) ---
    U_sub = U_full[:, :r_sub].contiguous()
    if r_sub > 0:
        right_sub = _orthonormal_columns(torch.randn(d_in, r_sub, generator=gen, dtype=dtype, device=device))
        coeffs_sub = torch.randn(U_sub.shape[1], generator=gen, dtype=dtype, device=device)
        # If the right basis lost columns, truncate coefficients to match.
        m = min(U_sub.shape[1], right_sub.shape[1])
        subspace_part = (U_sub[:, :m] * (scale * coeffs_sub[:m])) @ right_sub[:, :m].T
    else:
        subspace_part = torch.zeros(d_out, d_in, dtype=dtype, device=device)

    # --- orthogonal-complement part (projected against the FULL U_k) ---
    if r_orth > 0 and d_out > 0:
        G = torch.randn(d_out, r_orth, generator=gen, dtype=dtype, device=device)
        if U_full.shape[1] > 0:
            G = G - U_full @ (U_full.T @ G)
            G = G - U_full @ (U_full.T @ G)  # second pass for numerical stability
        Q_orth = _orthonormal_columns(G)
    else:
        Q_orth = torch.empty(d_out, 0, dtype=dtype, device=device)
    if Q_orth.shape[1] > 0:
        right_orth = _orthonormal_columns(
            torch.randn(d_in, Q_orth.shape[1], generator=gen, dtype=dtype, device=device)
        )
        coeffs_orth = torch.randn(right_orth.shape[1], generator=gen, dtype=dtype, device=device)
        m = min(Q_orth.shape[1], right_orth.shape[1])
        orthogonal_part = (Q_orth[:, :m] * (scale * coeffs_orth[:m])) @ right_orth[:, :m].T
        Q_used = Q_orth[:, :m].contiguous()
    else:
        orthogonal_part = torch.zeros(d_out, d_in, dtype=dtype, device=device)
        Q_used = Q_orth

    # Energy shift: conserve total expected Frobenius energy (the two parts
    # live in orthogonal column spaces) only when both sides exist.
    if U_sub.shape[1] > 0 and Q_used.shape[1] > 0:
        subspace_part = subspace_part * math.sqrt(2.0 * wsp_weight)
        orthogonal_part = orthogonal_part * math.sqrt(2.0 * (1.0 - wsp_weight))

    delta = (subspace_part + orthogonal_part).to(torch.float32)
    return HybridPerturbation(
        delta=delta,
        subspace_part=subspace_part.to(torch.float32),
        orthogonal_part=orthogonal_part.to(torch.float32),
        subspace_basis=U_sub.to(torch.float32),
        orthogonal_basis=Q_used.to(torch.float32),
        sigma_rel=float(sigma_rel),
        base_norm=base_norm,
        rank=rank,
    )


# --------------------------------------------------------------------------- #
# Frozen-eval leak checker
# --------------------------------------------------------------------------- #
def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n\"'.,;:!?()[]{}")


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _iter_strings(value)


def default_frozen_eval_paths(repo_root: str | Path) -> list[Path]:
    root = Path(repo_root)
    return [root / "data" / name for name in FROZEN_EVAL_FILES]


class LeakChecker:
    """Asserts probe prompts have zero overlap with frozen eval texts."""

    def __init__(self, frozen_eval_paths: Sequence[str | Path]):
        self.paths = [Path(p) for p in frozen_eval_paths]
        self.existing: list[Path] = []
        self.missing: list[Path] = []
        self.frozen_strings: set[str] = set()
        self.raw_normalized: list[str] = []
        for path in self.paths:
            if not path.exists():
                self.missing.append(path)
                continue
            self.existing.append(path)
            raw = path.read_text(encoding="utf-8", errors="replace")
            self.raw_normalized.append(_normalize_text(raw))
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    self.frozen_strings.add(_normalize_text(line))
                    continue
                for s in _iter_strings(record):
                    self.frozen_strings.add(_normalize_text(s))

    def find_leaks(self, pairs: Mapping[str, Any]) -> list[str]:
        prompts: list[str] = []
        if isinstance(pairs, Mapping):
            for value in pairs.values():
                if isinstance(value, Mapping):
                    for split in value.values():
                        prompts.extend(str(p) for p in split)
                else:
                    prompts.extend(str(p) for p in value)
        else:
            prompts = [str(p) for p in pairs]  # type: ignore[arg-type]
        leaks: list[str] = []
        for prompt in prompts:
            norm = _normalize_text(prompt)
            if not norm:
                continue
            if norm in self.frozen_strings or any(norm in raw for raw in self.raw_normalized):
                leaks.append(prompt)
        return leaks

    def check(self, pairs: Mapping[str, Any]) -> dict[str, Any]:
        leaks = self.find_leaks(pairs)
        return {
            "checked_files": [str(p) for p in self.existing],
            "missing_files": [str(p) for p in self.missing],
            "n_frozen_strings": len(self.frozen_strings),
            "leaks": leaks,
        }

    def assert_clean(self, pairs: Mapping[str, Any]) -> dict[str, Any]:
        report = self.check(pairs)
        if report["leaks"]:
            raise AssertionError(
                f"contrastive prompts leak into frozen evals: {report['leaks'][:5]}"
            )
        return report


def check_contrastive_no_leak(
    pairs: Mapping[str, Any], frozen_eval_paths: Sequence[str | Path]
) -> dict[str, Any]:
    return LeakChecker(frozen_eval_paths).assert_clean(pairs)
