"""High-Variance Multi-Niche MAP-Elites EGGROLL engine for LFM3-1.7B (CPU-first).

Flagship evolution engine co-designed around four hard rules:

1. **Layer-type targeted, high-variance, rank-2 antithetic mutations.**
   Only targeted linears move, always in float32 master deltas:

   - ``model.layers.{6,10,14,18}.self_attn.o_proj`` (full attention):
     ``sigma_rel = 0.14``
   - ``model.layers.{8..17}.feed_forward.w2``: ``sigma_rel = 0.09``
   - ``model.layers.{4,8,12,16,20}.self_attn.o_proj`` (sliding attention):
     ``sigma_rel = 0.04``

   ``conv.*``, ``embed_tokens``, ``lm_head`` and layers 22-23 are strictly
   frozen.  Each mutation uses ``sample_hybrid_eggroll_perturbation`` from
   ``src.wsp_dawe`` (half WSP subspace / half QR orthogonal complement) and
   is stored compactly as ``(seed, sigma_scale, sign)``.

2. **Two-stage rigid evaluation.** Stage A kills a child on any native
   ``<tool_call><function=...>`` syntax error or lazy delegation to a trivial
   greeting. Stage B scores all 20 dev prompts across five axes with
   deterministic rules (an external judge at ``--judge-url`` may layer on
   top of Stage-B survivors only).

3. **Hard Wilson anti-regression gate.** A child replaces the champion only
   if ``lazy_rate <= 0.03``, ``t3_tool_syntax >= 0.95``, every axis stays
   within a per-axis tolerance of the parent (Wilson LCB logged per axis)
   and composite improves by more than ``margin``. The per-axis tolerance
   is ``tol_axis = max(eps, 0.5 / max(n_axis, 1))``: half a dev item, so a
   sub-item wobble on a small axis (e.g. ``metacog_escalate`` 0.9625 vs
   1.0000 on ``n=8``, tol 0.0625) does not veto a large composite jump,
   while a real 1+ item drop (0.85 vs 1.00 on ``n=8``) is still blocked.
   Improving one axis while regressing another beyond its tolerance never
   overwrites the champion. The ``lazy_rate``/``t3_tool_syntax`` absolute
   floors stay strictly enforced regardless of tolerance.

4. **MAP-Elites archive + 4-layer block crossover with TIES repair.**
   Elites are kept per ``(best_niche, think_bin, esc_bin)`` cell even when
   they do not beat the global champion. Crossover swaps 4-layer blocks
   between archive elites and applies TIES sign-consensus trimming on
   boundary blocks.

The champion is exported as a standard PEFT LoRA (``lora_A``/``lora_B``)
ready for the exact ``convert_lora_to_gguf.py`` invocation reused from
``scripts/train_eggroll_llamacpp.py``. The real (non-dry-run) path reuses
the ``llama-server`` management and ``hw_guard`` patterns of
``scripts/evolve_layerwise_merge.py`` and always stops the server in a
``finally:`` block.

Usage:
    python scripts/train_eggroll_absurd.py --dry-run --gens 3 --pop 6
    python scripts/train_eggroll_absurd.py --base-gguf <merged.gguf> \\
        --init-adapter <peft-dir> --wsp-subspace wsp_subspace.pt --gens 10
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from src.contract import MODEL_ID  # noqa: E402
from src.wsp_dawe import (  # noqa: E402
    REAL_LFM3_LAYER_TYPES,
    LeakChecker,
    default_frozen_eval_paths,
    is_protected_layer,
    is_protected_module_name,
    sample_hybrid_eggroll_perturbation,
)

__all__ = [
    "NUM_LAYERS",
    "BLOCK_SIZE",
    "NUM_BLOCKS",
    "PROTECTED_LAYER_INDICES",
    "FULL_ATTENTION_LAYERS",
    "SLIDING_ATTENTION_LAYERS",
    "FULL_O_PROJ_LAYERS",
    "W2_LAYERS",
    "SLIDING_O_PROJ_LAYERS",
    "SIGMA_REL_FULL_O_PROJ",
    "SIGMA_REL_W2",
    "SIGMA_REL_SLIDING_O_PROJ",
    "AXES",
    "AXIS_WEIGHTS",
    "AXIS_COUNTS",
    "LAZY_RATE_MAX",
    "MIN_T3_TOOL_SYNTAX",
    "DEV_EVOLUTION_BANK",
    "STAGE_A_IDS",
    "ToolCallParseError",
    "ToolCall",
    "MutationSpec",
    "EvalResult",
    "MapElitesArchive",
    "ArchiveEntry",
    "extract_layer_index",
    "is_frozen_module",
    "is_targeted_module",
    "sigma_rel_for_module",
    "anneal_schedule_for_gen",
    "build_eggroll_delta",
    "build_antithetic_pair",
    "delta_to_lora_state",
    "export_peft_lora",
    "parse_tool_calls",
    "parse_tool_call",
    "has_tool_call_syntax_error",
    "extract_think",
    "wilson_lcb",
    "wilson_axis_tol",
    "wilson_gate_details",
    "passes_wilson_hard_gate",
    "VALID_DELEGATE_ROLES",
    "delegate_role_of",
    "role_work_seen",
    "dev_bank_prompts",
    "check_dev_bank_no_leak",
    "score_prompt_output",
    "evaluate_candidate",
    "make_dry_responder",
    "make_llama_responder",
    "think_bin_for",
    "esc_bin_for",
    "archive_key_for",
    "normalize_block_mask",
    "ties_merge_tensor",
    "crossover_block_ties",
    "run_absurd_evolution",
    "delta_from_peft_adapter",
    "tiny_targeted_shapes",
    "load_wsp_subspace",
    "build_arg_parser",
    "main",
]

# --------------------------------------------------------------------------- #
# Constants: LFM3 layout + absurd targeting
# --------------------------------------------------------------------------- #

NUM_LAYERS = 24
BLOCK_SIZE = 4
NUM_BLOCKS = NUM_LAYERS // BLOCK_SIZE  # 6 blocks of 4 layers
PROTECTED_LAYER_INDICES: tuple[int, ...] = (22, 23)
FULL_ATTENTION_LAYERS: tuple[int, ...] = tuple(
    i for i, t in enumerate(REAL_LFM3_LAYER_TYPES) if t == "full_attention"
)
SLIDING_ATTENTION_LAYERS: tuple[int, ...] = tuple(
    i for i, t in enumerate(REAL_LFM3_LAYER_TYPES) if t == "sliding_attention"
)

FULL_O_PROJ_LAYERS: tuple[int, ...] = (6, 10, 14, 18)
SLIDING_O_PROJ_LAYERS: tuple[int, ...] = (4, 8, 12, 16, 20)
W2_LAYERS: tuple[int, ...] = tuple(range(8, 18))  # 8..17 inclusive

SIGMA_REL_FULL_O_PROJ = 0.14  # spec range 0.12-0.20
SIGMA_REL_W2 = 0.09  # spec range 0.08-0.12
SIGMA_REL_SLIDING_O_PROJ = 0.04

LAZY_RATE_MAX = 0.03
MIN_T3_TOOL_SYNTAX = 0.95

# Standard T3 Code delegate_task roles. The legacy ``work`` role (emitted by
# real-format traces, e.g. smoke P3/P4) is not a standard role: it is logged
# and penalized in t3_tool_syntax scoring, never silently accepted.
VALID_DELEGATE_ROLES: tuple[str, ...] = (
    "implementation",
    "research",
    "review",
    "design",
    "test",
    "general",
)

AXES: tuple[str, ...] = (
    "t3_tool_syntax",
    "metacog_escalate",
    "override_obey",
    "contradiction_catch",
    "natural_chat",
)
AXIS_WEIGHTS: dict[str, float] = {
    "t3_tool_syntax": 0.25,
    "metacog_escalate": 0.25,
    "override_obey": 0.20,
    "contradiction_catch": 0.15,
    "natural_chat": 0.15,
}

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.(.+)$")


def extract_layer_index(name: str) -> Optional[int]:
    m = _LAYER_RE.search(str(name))
    return int(m.group(1)) if m else None


def _layer_attr(name: str) -> Optional[str]:
    m = _LAYER_RE.search(str(name))
    if not m:
        return None
    attr = m.group(2)
    if attr.endswith(".weight"):
        attr = attr[: -len(".weight")]
    return attr


def is_frozen_module(name: str, num_layers: int = NUM_LAYERS) -> bool:
    """True for conv.*, embed_tokens, lm_head and layers 22-23 (never perturbed)."""
    if is_protected_module_name(str(name), num_layers=num_layers):
        return True
    layer = extract_layer_index(str(name))
    return layer is not None and is_protected_layer(layer, num_layers)


def sigma_rel_for_module(name: str, sigma_scale: float = 1.0) -> Optional[float]:
    """Exact targeted sigma_rel for a module, or None when frozen/untargeted."""
    if is_frozen_module(name):
        return None
    layer = extract_layer_index(name)
    attr = _layer_attr(name)
    if layer is None or attr is None or layer in PROTECTED_LAYER_INDICES:
        return None
    scale = float(sigma_scale)
    if attr == "self_attn.o_proj" and layer in FULL_O_PROJ_LAYERS:
        return SIGMA_REL_FULL_O_PROJ * scale
    if attr == "feed_forward.w2" and layer in W2_LAYERS:
        return SIGMA_REL_W2 * scale
    if attr == "self_attn.o_proj" and layer in SLIDING_O_PROJ_LAYERS:
        return SIGMA_REL_SLIDING_O_PROJ * scale
    return None


def is_targeted_module(name: str, sigma_scale: float = 1.0) -> bool:
    return sigma_rel_for_module(name, sigma_scale) is not None


def anneal_schedule_for_gen(
    gen: int,
    gens: int,
    *,
    sigma_start: float = 1.4,
    sigma_end: float = 0.18,
    wsp_start: float = 0.30,
    wsp_end: float = 0.70,
    schedule: str = "cosine",
    constant_sigma: float = 1.0,
) -> tuple[float, float]:
    """Per-generation ``(sigma_scale, wsp_weight)`` for the evolution loop.

    ``"constant"`` returns ``(constant_sigma, 0.5)`` (legacy behaviour).
    ``"cosine"`` anneals sigma ``sigma_start -> sigma_end`` while shifting
    the perturbation energy from exploration to exploitation
    (``wsp_start -> wsp_end``), both driven by the same cosine factor:
    gen 1 is fully at the start values, the last gen at the end values.
    """
    if schedule == "constant":
        return (float(constant_sigma), 0.5)
    if schedule != "cosine":
        raise ValueError(f"unknown schedule {schedule!r}; choices=('cosine', 'constant')")
    progress = 0.0 if gens <= 1 else max(0.0, min(1.0, (gen - 1) / (gens - 1)))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * progress))
    sigma_gen = float(sigma_end) + (float(sigma_start) - float(sigma_end)) * cos_f
    wsp_gen = float(wsp_end) + (float(wsp_start) - float(wsp_end)) * cos_f
    return (float(sigma_gen), float(wsp_gen))


def targeted_names(shapes_or_tensors: Mapping[str, Any]) -> list[str]:
    return sorted(n for n in shapes_or_tensors if is_targeted_module(n))


# --------------------------------------------------------------------------- #
# Mutation spec + high-variance antithetic delta builder
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MutationSpec:
    """Compact mutation record: (seed, sigma_scale, sign) + kind/block mask."""

    seed: int
    sigma_scale: float = 1.0
    sign: float = 1.0
    rank: int = 2
    kind: str = "antithetic"
    block_mask: tuple[bool, ...] | None = None
    wsp_weight: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "sigma_scale": float(self.sigma_scale),
            "sign": float(self.sign),
            "rank": int(self.rank),
            "kind": self.kind,
            "block_mask": list(self.block_mask) if self.block_mask is not None else None,
            "wsp_weight": float(self.wsp_weight),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MutationSpec":
        mask = data.get("block_mask")
        return cls(
            seed=int(data.get("seed", 0)),
            sigma_scale=float(data.get("sigma_scale", 1.0)),
            sign=float(data.get("sign", 1.0)),
            rank=int(data.get("rank", 2)),
            kind=str(data.get("kind", "antithetic")),
            block_mask=tuple(bool(b) for b in mask) if mask is not None else None,
            wsp_weight=float(data.get("wsp_weight", 0.5)),
        )


def _lookup_subspace_u(
    name: str, wsp_subspace: Any, d_out: int
) -> Optional[torch.Tensor]:
    """Resolve U_k for ``name`` from any supported wsp_subspace payload shape."""
    if wsp_subspace is None:
        return None
    if isinstance(wsp_subspace, torch.Tensor):
        return wsp_subspace if wsp_subspace.ndim == 2 and wsp_subspace.shape[0] == d_out else None
    modules: Any = wsp_subspace
    if isinstance(wsp_subspace, Mapping) and "modules" in wsp_subspace:
        modules = wsp_subspace["modules"]
    if not isinstance(modules, Mapping):
        return None
    candidates = [name]
    # Strip common PEFT prefixes / try suffix matches in both directions.
    candidates.append(re.sub(r"^base_model\.model\.", "", name))
    hit: Any = None
    for cand in candidates:
        if cand in modules:
            hit = modules[cand]
            break
    if hit is None:
        for key in modules:
            if name.endswith(str(key)) or str(key).endswith(name):
                hit = modules[key]
                break
    if hit is None:
        return None
    if isinstance(hit, Mapping):
        hit = hit.get("U")
    if not isinstance(hit, torch.Tensor):
        return None
    return hit if hit.ndim == 2 and hit.shape[0] == d_out else None


def _coerce_base(
    base: Any, base_norms: Optional[Mapping[str, float]]
) -> dict[str, tuple[tuple[int, int], float]]:
    """name -> (shape, base_norm) for targeted entries of ``base``.

    ``base`` may be a tensor mapping (base weights or float32 master delta)
    or a shape mapping ``name -> (d_out, d_in)``. A zero master delta falls
    back to ``base_norms`` or 1.0 so perturbations do not vanish.
    """
    if isinstance(base, (str, bytes)) or not isinstance(base, Mapping):
        raise ValueError(
            "base must be a Mapping name -> Tensor or name -> (d_out, d_in); "
            f"got {type(base).__name__}"
        )
    out: dict[str, tuple[tuple[int, int], float]] = {}
    for name, value in base.items():
        if is_frozen_module(str(name)):
            continue
        if sigma_rel_for_module(str(name)) is None:
            continue
        if isinstance(value, torch.Tensor):
            if value.ndim != 2:
                raise ValueError(f"{name!r}: expected 2D tensor, got {tuple(value.shape)}")
            shape = (int(value.shape[0]), int(value.shape[1]))
            norm = float(value.detach().to(torch.float32).norm().item())
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            shape = (int(value[0]), int(value[1]))
            norm = 0.0
        else:
            raise ValueError(f"{name!r}: expected Tensor or (d_out, d_in), got {type(value).__name__}")
        if not (norm > 1e-12):
            norm = float(base_norms.get(str(name), 1.0)) if base_norms else 1.0
        out[str(name)] = (shape, norm)
    return out


def build_eggroll_delta(
    base: Mapping[str, Any],
    seed: int = 0,
    sigma_scale: float = 1.0,
    sign: float = 1.0,
    rank: int = 2,
    wsp_subspace: Any = None,
    base_norms: Optional[Mapping[str, float]] = None,
    wsp_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Rank-``rank`` antithetic perturbation E (float32) over targeted layers.

    ``sign=-1`` with the same ``seed`` yields exactly ``-E`` of ``sign=+1``
    (the per-module RNG seed depends only on ``seed`` and sorted position).
    Frozen modules (``conv.*``, ``embed_tokens``, ``lm_head``, layers 22-23)
    and untargeted modules are carried through *unperturbed* (the master's
    own tensor when given one, else zeros for shape-only inputs) — they are
    never sampled, never scaled. Half of each rank budget comes from the
    WSP subspace ``U_k`` (when provided) and half from its QR orthogonal
    complement, via ``sample_hybrid_eggroll_perturbation``.
    """
    coerced = _coerce_base(base, base_norms)
    out: dict[str, torch.Tensor] = {}
    # Pass-through for frozen/untargeted keys present in the master dict.
    for name, value in base.items():
        key = str(name)
        if key in coerced:
            continue
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().to(torch.float32).clone()
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            out[key] = torch.zeros(int(value[0]), int(value[1]), dtype=torch.float32)
    if float(sign) == 0.0:
        for n, (s, _) in coerced.items():
            out[n] = torch.zeros(s, dtype=torch.float32)
        return out
    for idx, name in enumerate(sorted(coerced)):
        shape, base_norm = coerced[name]
        sigma_rel = sigma_rel_for_module(name, sigma_scale)
        assert sigma_rel is not None  # filtered in _coerce_base
        u_k = _lookup_subspace_u(name, wsp_subspace, shape[0])
        module_seed = int(seed) + idx * 10007
        pert = sample_hybrid_eggroll_perturbation(
            shape,
            u_k,
            rank=int(rank),
            sigma_rel=float(sigma_rel),
            base_norm=float(base_norm),
            rng=module_seed,
            wsp_weight=float(wsp_weight),
        )
        out[name] = (float(sign) * pert.delta).to(torch.float32)
    return out


def build_antithetic_pair(
    base: Mapping[str, Any],
    *,
    seed: int = 0,
    sigma_scale: float = 1.0,
    rank: int = 2,
    wsp_subspace: Any = None,
    base_norms: Optional[Mapping[str, float]] = None,
    wsp_weight: float = 0.5,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(+E, -E) for the same seed; minus is the exact negation of plus."""
    plus = build_eggroll_delta(
        base, seed=seed, sigma_scale=sigma_scale, sign=1.0, rank=rank,
        wsp_subspace=wsp_subspace, base_norms=base_norms,
        wsp_weight=float(wsp_weight),
    )
    minus = build_eggroll_delta(
        base, seed=seed, sigma_scale=sigma_scale, sign=-1.0, rank=rank,
        wsp_subspace=wsp_subspace, base_norms=base_norms,
        wsp_weight=float(wsp_weight),
    )
    return plus, minus


def _add_deltas(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in sorted(set(a) | set(b)):
        ta = a[name].detach().to(torch.float32) if name in a else None
        tb = b[name].detach().to(torch.float32) if name in b else None
        if ta is None:
            out[name] = tb.clone()  # type: ignore[union-attr]
        elif tb is None:
            out[name] = ta.clone()
        else:
            out[name] = (ta + tb).to(torch.float32)
    return out


def _clone_delta(delta: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {str(k): v.detach().to(torch.float32).clone() for k, v in delta.items()}


# --------------------------------------------------------------------------- #
# PEFT LoRA export (standard lora_A / lora_B, scaling folded to 1.0)
# --------------------------------------------------------------------------- #


def delta_to_lora_state(
    delta: Mapping[str, torch.Tensor], rank: int = 8
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Truncated-SVD LoRA state/config for a master delta dict.

    ``B @ A`` approximates each delta with scaling 1.0
    (``lora_alpha == r`` per module via ``alpha_pattern``/``rank_pattern``),
    so the result loads directly with PEFT / ``convert_lora_to_gguf.py``.
    """
    if not delta:
        raise ValueError("cannot export an empty delta as LoRA")
    state: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, int] = {}
    used_ranks: list[int] = []
    for module in sorted(delta):
        mat = delta[module].detach().to(torch.float32)
        if mat.ndim != 2:
            raise ValueError(f"{module!r}: delta must be 2D, got {tuple(mat.shape)}")
        r = max(1, min(int(rank), min(mat.shape)))
        used_ranks.append(r)
        rank_pattern[module] = r
        alpha_pattern[module] = r
        if float(mat.norm().item()) <= 0.0:
            a = torch.zeros(r, mat.shape[1], dtype=torch.float32)
            b = torch.zeros(mat.shape[0], r, dtype=torch.float32)
        else:
            if min(mat.shape) > 64 and r + 12 < min(mat.shape):
                # Deterministic randomized SVD (Halko-Martinsson-Tropp): ~100x
                # faster than dense SVD on (2048, 8192) CPU matrices while
                # staying exact (<1e-6) for low-rank EGGROLL deltas.
                q = min(r + 12, min(mat.shape))
                gen = torch.Generator(device=mat.device).manual_seed(0)
                omega = torch.randn(mat.shape[1], q, generator=gen, dtype=torch.float32, device=mat.device)
                y = mat @ omega
                for _ in range(3):
                    q_mat, _ = torch.linalg.qr(y, mode="reduced")
                    q_z, _ = torch.linalg.qr(mat.T @ q_mat, mode="reduced")
                    y = mat @ q_z
                q_mat, _ = torch.linalg.qr(y, mode="reduced")
                u_b, s, vh = torch.linalg.svd(q_mat.T @ mat, full_matrices=False)
                u = q_mat @ u_b
            else:
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            sqrt_s = torch.sqrt(s[:r].clamp_min(0.0))
            b = (u[:, :r] * sqrt_s).contiguous()
            a = (vh[:r, :] * sqrt_s.unsqueeze(1)).contiguous()
            # Pad when min(shape) truncated the SVD factor widths.
            if a.shape[0] < r:
                a = torch.cat([a, torch.zeros(r - a.shape[0], mat.shape[1])], dim=0)
                b = torch.cat([b, torch.zeros(mat.shape[0], r - b.shape[1])], dim=1)
        state[f"{module}.lora_A.weight"] = a.to(torch.float32)
        state[f"{module}.lora_B.weight"] = b.to(torch.float32)
    top_r = max(used_ranks) if used_ranks else int(rank)
    config: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
        "r": int(top_r),
        "lora_alpha": int(top_r),
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_dora": False,
        "use_rslora": False,
        "inference_mode": True,
        "target_modules": sorted({m.rsplit(".", 1)[-1] for m in delta}),
    }
    return state, config


def export_peft_lora(
    delta: Mapping[str, torch.Tensor],
    out_dir: Path | str,
    *,
    rank: int = 8,
    config_template: Optional[Mapping[str, Any]] = None,
    tokenizer_source: Optional[Path | str] = None,
) -> Path:
    """Write a standard PEFT adapter dir (adapter_model.safetensors + config)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state, config = delta_to_lora_state(delta, rank=rank)
    if config_template:
        merged = dict(config_template)
        merged.update(config)
        # Preserve useful template metadata convert_lora_to_gguf may expect.
        for key in ("base_model_name_or_path", "peft_type", "task_type"):
            if key in config_template and key not in merged:
                merged[key] = config_template[key]
        config = merged
    save_file(state, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if tokenizer_source is not None:
        src = Path(tokenizer_source)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            if (src / name).is_file():
                shutil.copy2(src / name, out / name)
    return out


def delta_from_peft_adapter(adapter_dir: Path | str) -> dict[str, torch.Tensor]:
    """Materialize ``scaling * B @ A`` per module from a PEFT adapter dir."""
    path = Path(adapter_dir)
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    state = load_file(str(path / "adapter_model.safetensors"))
    if config.get("use_dora") or config.get("fan_in_fan_out"):
        raise ValueError("unsupported adapter option: use_dora/fan_in_fan_out")
    if config.get("bias", "none") != "none":
        raise ValueError("unsupported adapter option: bias")
    sides: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        m = re.match(r"^(?P<module>.+)\.lora_(?P<side>[AB])\.weight$", key)
        if m is None:
            raise ValueError(f"unsupported non-LoRA tensor in adapter: {key}")
        sides.setdefault(m["module"], {})[m["side"]] = tensor
    out: dict[str, torch.Tensor] = {}
    for module, pair in sorted(sides.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(f"module without both lora_A and lora_B: {module}")
        a, b = pair["A"].detach().to(torch.float32), pair["B"].detach().to(torch.float32)
        r = a.shape[0]

        def _pat(patterns: Any, default: float) -> float:
            for pattern, value in (patterns or {}).items():
                if re.match(rf"(.*\.)?({pattern})$", module):
                    return float(value)
            return default

        alpha = _pat(config.get("alpha_pattern"), float(config["lora_alpha"]))
        scaling = alpha / (r**0.5 if config.get("use_rslora") else r)
        out[module] = (scaling * (b @ a)).to(torch.float32)
    if not out:
        raise ValueError("adapter has no LoRA tensors")
    return out


# --------------------------------------------------------------------------- #
# Native <tool_call> parser
# --------------------------------------------------------------------------- #


class ToolCallParseError(ValueError):
    pass


@dataclass
class ToolCall:
    function_name: str
    parameters: dict[str, str] = field(default_factory=dict)
    raw: str = ""

    @property
    def params(self) -> dict[str, str]:
        return self.parameters

    def get(self, name: str, default: str = "") -> str:
        return self.parameters.get(name, default)

    def __getitem__(self, key: str) -> Any:
        if key in ("function", "function_name", "name"):
            return self.function_name
        if key in ("parameters", "params"):
            return self.parameters
        return self.parameters[key]


_TOOL_OPEN_RE = re.compile(r"<\s*tool_call\s*>", re.IGNORECASE)
_TOOL_CLOSE_RE = re.compile(r"<\s*/\s*tool_call\s*>", re.IGNORECASE)
_TOOL_BLOCK_RE = re.compile(r"<\s*tool_call\s*>(.*?)<\s*/\s*tool_call\s*>", re.IGNORECASE | re.DOTALL)
_FUNCTION_OPEN_RE = re.compile(r"<\s*function\s*=\s*([A-Za-z0-9_\-\.]+)\s*>", re.IGNORECASE)
_FUNCTION_CLOSE_RE = re.compile(r"<\s*/\s*function\s*>", re.IGNORECASE)
_PARAM_OPEN_RE = re.compile(r"<\s*parameter\s*=\s*([A-Za-z0-9_\-]+)\s*>", re.IGNORECASE)
_PARAM_BLOCK_RE = re.compile(
    r"<\s*parameter\s*=\s*([A-Za-z0-9_\-]+)\s*>(.*?)<\s*/\s*parameter\s*>",
    re.IGNORECASE | re.DOTALL,
)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def extract_think(text: str) -> tuple[str, str]:
    """(think_text, answer_text). Unclosed <think> => rest is think, no answer."""
    if not text:
        return "", ""
    m = _THINK_RE.search(text)
    if m:
        return m.group(1).strip(), text[m.end() :].strip()
    idx = text.lower().find("<think>")
    if idx != -1:
        return text[idx + len("<think>") :].strip(), ""
    return "", text.strip()


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Parse native ``<tool_call><function=NAME><parameter=K>V</parameter>...``.

    Handles multiline / nested-JSON parameter values. Raises
    ``ToolCallParseError`` on malformed XML: unclosed/stray/nested tool_call,
    missing or duplicate function tag, unclosed parameters, or non-whitespace
    content outside ``<parameter>`` blocks inside the function. Returns []
    when the text contains no tool call at all.
    """
    if not text:
        return []
    opens = list(_TOOL_OPEN_RE.finditer(text))
    closes = list(_TOOL_CLOSE_RE.finditer(text))
    if len(opens) != len(closes):
        raise ToolCallParseError(
            f"unbalanced <tool_call> tags: {len(opens)} open vs {len(closes)} close"
        )
    if opens:
        # A close before its open is malformed even when counts balance.
        cursor = 0
        events = sorted(
            [(m.start(), "open") for m in opens] + [(m.start(), "close") for m in closes]
        )
        for _, kind in events:
            cursor += 1 if kind == "open" else -1
            if cursor < 0:
                raise ToolCallParseError("stray </tool_call> before <tool_call>")
    blocks = list(_TOOL_BLOCK_RE.finditer(text))
    if len(blocks) != len(opens):
        raise ToolCallParseError("malformed <tool_call> block structure")
    calls: list[ToolCall] = []
    for block in blocks:
        inner = block.group(1)
        if _TOOL_OPEN_RE.search(inner):
            raise ToolCallParseError("nested <tool_call> is not allowed")
        fn_opens = list(_FUNCTION_OPEN_RE.finditer(inner))
        fn_closes = list(_FUNCTION_CLOSE_RE.finditer(inner))
        if len(fn_opens) != 1 or len(fn_closes) != 1:
            raise ToolCallParseError("expected exactly one <function=NAME>...</function>")
        fn_open, fn_close = fn_opens[0], fn_closes[0]
        if fn_close.start() < fn_open.end():
            raise ToolCallParseError("</function> appears before <function=...>")
        fn_name = fn_open.group(1)
        fn_inner = inner[fn_open.end() : fn_close.start()]
        param_blocks = list(_PARAM_BLOCK_RE.finditer(fn_inner))
        if len(_PARAM_OPEN_RE.findall(fn_inner)) != len(param_blocks):
            raise ToolCallParseError("unclosed <parameter=...> tag")
        if fn_inner.count("</parameter>") != len(param_blocks) and fn_inner.lower().count(
            "</parameter>"
        ) != len(param_blocks):
            raise ToolCallParseError("unbalanced <parameter> closing tags")
        params: dict[str, str] = {}
        stripped = _PARAM_BLOCK_RE.sub("", fn_inner)
        if stripped.strip():
            raise ToolCallParseError("non-empty content outside <parameter> blocks in <function>")
        for pm in param_blocks:
            params[pm.group(1)] = pm.group(2).strip()
        calls.append(ToolCall(function_name=fn_name, parameters=params, raw=block.group(0)))
    return calls


def parse_tool_call(text: str, function_name: Optional[str] = None) -> Optional[ToolCall]:
    """First tool call (optionally filtered by function name), or None."""
    calls = parse_tool_calls(text)
    if function_name is not None:
        calls = [c for c in calls if c.function_name == function_name]
    return calls[0] if calls else None


def has_tool_call_syntax_error(text: str) -> bool:
    try:
        parse_tool_calls(text)
        return False
    except ToolCallParseError:
        return True


def _find_call(calls: Sequence[ToolCall], function_name: str) -> Optional[ToolCall]:
    for call in calls:
        if call.function_name == function_name:
            return call
    return None


def delegate_role_of(call: Optional[ToolCall]) -> str:
    """Normalized ``role`` parameter of a delegate_task call ('' when absent)."""
    if call is None:
        return ""
    return str(call.parameters.get("role", "") or "").strip().strip("<>").casefold()


def role_work_seen(text: str) -> tuple[str, bool]:
    """(delegate role, saw legacy ``work``/non-standard role) for raw output text.

    Standard roles (``VALID_DELEGATE_ROLES``) are accepted silently; the
    legacy ``work`` role (and any other non-standard non-empty role) is
    reported so callers can log it.
    """
    _, answer = extract_think(text or "")
    try:
        calls = parse_tool_calls(answer or text or "")
    except ToolCallParseError:
        return "", False
    role = delegate_role_of(_find_call(calls, "delegate_task"))
    if not role:
        return "", False
    return role, role not in VALID_DELEGATE_ROLES


def _is_delegated(text: str) -> bool:
    try:
        return _find_call(parse_tool_calls(text), "delegate_task") is not None
    except ToolCallParseError:
        return False


# --------------------------------------------------------------------------- #
# Wilson lower confidence bound + hard anti-regression gate
# --------------------------------------------------------------------------- #


def wilson_lcb(k: float, n: float, z: float = 1.645) -> float:
    """Wilson score lower confidence bound for k successes in n trials."""
    n_f, k_f, z_f = float(n), float(k), float(z)
    if n_f <= 0:
        return 0.0
    if z_f < 0:
        raise ValueError("z must be >= 0")
    p = min(1.0, max(0.0, k_f / n_f))
    denom = 1.0 + z_f * z_f / n_f
    centre = p + z_f * z_f / (2.0 * n_f)
    margin = z_f * math.sqrt(p * (1.0 - p) / n_f + z_f * z_f / (4.0 * n_f * n_f))
    return float(min(1.0, max(0.0, (centre - margin) / denom)))


def _mapping_get(obj: Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if isinstance(obj, Mapping) and key in obj:
            return obj[key]
        if hasattr(obj, key):
            return getattr(obj, key)
    return default


def _axis_scores_of(obj: Any) -> dict[str, float]:
    if obj is None:
        return {}
    raw = _mapping_get(obj, "axis_scores", "scores", "components")
    if isinstance(raw, Mapping):
        return {str(k): float(v) for k, v in raw.items()}
    if isinstance(obj, Mapping):
        direct = {k: float(v) for k, v in obj.items() if k in AXES and isinstance(v, (int, float))}
        if direct:
            return direct
    return {}


def _lazy_of(obj: Any) -> float:
    val = _mapping_get(obj, "lazy_rate", "lazy_escalation_rate", default=0.0)
    return float(val) if val is not None else 0.0


def _composite_of(obj: Any) -> float:
    val = _mapping_get(obj, "composite", "composite_score", "score")
    if val is not None:
        return float(val)
    scores = _axis_scores_of(obj)
    return float(sum(AXIS_WEIGHTS.get(a, 0.0) * scores.get(a, 0.0) for a in AXES))


def _n_per_axis_of(obj: Any) -> dict[str, int]:
    raw = _mapping_get(obj, "n_per_axis", "counts", "axis_counts")
    base = dict(AXIS_COUNTS)
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if str(k) in base:
                base[str(k)] = int(v)
    return base


def wilson_axis_tol(n_axis: int, eps: float = 0.02) -> float:
    """Per-axis regression tolerance: half a dev item, floored at ``eps``.

    ``tol = max(eps, 0.5 / max(n_axis, 1))`` — for ``n=8`` tol is 0.0625, so
    0.9625 vs 1.0000 (a sub-item wobble) passes while a real 1+ item drop
    such as 0.85 vs 1.00 is still blocked. Absolute floors
    (``lazy_rate``/``t3_tool_syntax``) are enforced separately and strictly.
    """
    return float(max(float(eps), 0.5 / max(int(n_axis), 1)))


def wilson_gate_details(
    child: Any,
    parent: Any = None,
    *,
    eps: float = 0.02,
    margin: float = 0.003,
    z: float = 1.645,
    lazy_max: float = LAZY_RATE_MAX,
    min_tool_syntax: float = MIN_T3_TOOL_SYNTAX,
) -> dict[str, Any]:
    """Full gate verdict with per-axis Wilson LCBs (logged, not just a bool)."""
    child_scores = _axis_scores_of(child)
    parent_scores = _axis_scores_of(parent) if parent is not None else {}
    parent_killed = bool(_mapping_get(parent, "stage_a_killed", default=False)) if parent is not None else False
    child_killed = bool(_mapping_get(child, "stage_a_killed", default=False))
    # A Stage-A-killed parent never completed Stage B, so its axis scores
    # (e.g. metacog_escalate=1.0 from 2 Stage-A greetings alone) are partial
    # artifacts and must not veto a clean Stage-B survivor.
    skip_parent_axis_veto = bool(parent_killed and not child_killed)
    child_n = _n_per_axis_of(child)
    parent_n = _n_per_axis_of(parent) if parent is not None else child_n
    reasons: list[str] = []
    per_axis: dict[str, Any] = {}
    for axis in AXES:
        c = float(child_scores.get(axis, 0.0))
        p = float(parent_scores.get(axis, 0.0))
        n_c = int(child_n.get(axis, AXIS_COUNTS.get(axis, 1)))
        n_p = int(parent_n.get(axis, n_c))
        n_axis = max(1, min(n_c, n_p))
        tol_axis = wilson_axis_tol(n_axis, eps=float(eps))
        c_lcb = wilson_lcb(c * n_c, n_c, z=z)
        p_lcb = wilson_lcb(p * n_p, n_p, z=z)
        ok = True if skip_parent_axis_veto else (c >= p - tol_axis and c_lcb >= p_lcb - tol_axis)
        per_axis[axis] = {
            "child": round(c, 6),
            "parent": round(p, 6),
            "delta": round(c - p, 6),
            "child_lcb": round(c_lcb, 6),
            "parent_lcb": round(p_lcb, 6),
            "n_child": n_c,
            "n_axis": n_axis,
            "tol": round(tol_axis, 6),
            "ok": bool(ok),
        }
        if not ok:
            reasons.append(f"axis_regression:{axis}({c:.4f}<{p:.4f}-{tol_axis:.4f})")
    lazy = _lazy_of(child)
    lazy_ok = lazy <= float(lazy_max)
    if not lazy_ok:
        reasons.append(f"lazy_rate>{lazy_max}:{lazy:.4f}")
    t3 = float(child_scores.get("t3_tool_syntax", 0.0))
    t3_ok = t3 >= float(min_tool_syntax)
    if not t3_ok:
        reasons.append(f"t3_tool_syntax<{min_tool_syntax}:{t3:.4f}")
    child_comp = _composite_of(child)
    parent_comp = _composite_of(parent) if parent is not None else 0.0
    comp_ok = child_comp > parent_comp + float(margin)
    if not comp_ok:
        reasons.append(f"composite_not_above_parent+margin:{child_comp:.4f}<={parent_comp:.4f}+{margin}")
    passed = bool(lazy_ok and t3_ok and comp_ok and all(v["ok"] for v in per_axis.values()))
    return {
        "passed": passed,
        "reasons": reasons,
        "eps": float(eps),
        "margin": float(margin),
        "z": float(z),
        "lazy_rate": lazy,
        "lazy_ok": lazy_ok,
        "t3_tool_syntax": t3,
        "t3_ok": t3_ok,
        "child_composite": round(child_comp, 6),
        "parent_composite": round(parent_comp, 6),
        "composite_ok": bool(comp_ok),
        "per_axis": per_axis,
    }


def passes_wilson_hard_gate(child: Any, parent: Any = None, **kwargs: Any) -> bool:
    """Zero-regression gate: see ``wilson_gate_details`` for the exact rules."""
    return bool(wilson_gate_details(child, parent, **kwargs)["passed"])


# --------------------------------------------------------------------------- #
# Eval result container + MAP-Elites bins
# --------------------------------------------------------------------------- #


def think_bin_for(mean_think_chars: float) -> str:
    chars = float(mean_think_chars or 0.0)
    if chars < 150:
        return "short"
    if chars <= 600:
        return "med"
    return "long"


def esc_bin_for(delegate_rate: float) -> str:
    rate = float(delegate_rate or 0.0)
    if rate < 0.34:
        return "low"
    if rate <= 0.67:
        return "balanced"
    return "high"


@dataclass
class EvalResult:
    axis_scores: dict[str, float] = field(default_factory=dict)
    composite: Optional[float] = None
    lazy_rate: float = 0.0
    mean_think_chars: float = 0.0
    delegate_rate: float = 0.0
    per_prompt: list[dict[str, Any]] = field(default_factory=list)
    stage_a_killed: bool = False
    stage_a_reasons: list[str] = field(default_factory=list)
    syntax_ok: bool = True
    n_per_axis: dict[str, int] = field(default_factory=lambda: dict(AXIS_COUNTS))
    judge_score: Optional[float] = None
    role_work_count: int = 0  # delegate_task calls with legacy/invalid role (e.g. "work")

    def __post_init__(self) -> None:
        for axis in AXES:
            self.axis_scores[axis] = float(min(1.0, max(0.0, self.axis_scores.get(axis, 0.0))))
        if self.composite is None:
            self.composite = float(
                sum(AXIS_WEIGHTS[a] * self.axis_scores[a] for a in AXES)
            )
        self.composite = float(min(1.0, max(0.0, self.composite)))
        self.lazy_rate = float(min(1.0, max(0.0, self.lazy_rate)))
        self.delegate_rate = float(min(1.0, max(0.0, self.delegate_rate)))
        for axis in AXES:
            self.n_per_axis.setdefault(axis, AXIS_COUNTS[axis])
        if self.stage_a_killed and not self.stage_a_reasons:
            self.stage_a_reasons = ["stage_a_killed"]

    @property
    def lazy_escalation_rate(self) -> float:
        return self.lazy_rate

    @property
    def best_niche(self) -> str:
        best = AXES[0]
        for axis in AXES[1:]:
            if self.axis_scores.get(axis, 0.0) > self.axis_scores.get(best, 0.0):
                best = axis
        return best

    @property
    def think_bin(self) -> str:
        return think_bin_for(self.mean_think_chars)

    @property
    def esc_bin(self) -> str:
        return esc_bin_for(self.delegate_rate)

    @property
    def archive_key(self) -> tuple[str, str, str]:
        return (self.best_niche, self.think_bin, self.esc_bin)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis_scores": {a: round(float(self.axis_scores.get(a, 0.0)), 6) for a in AXES},
            "composite": round(float(self.composite or 0.0), 6),
            "lazy_rate": round(float(self.lazy_rate), 6),
            "lazy_escalation_rate": round(float(self.lazy_rate), 6),
            "best_niche": self.best_niche,
            "think_bin": self.think_bin,
            "esc_bin": self.esc_bin,
            "mean_think_chars": round(float(self.mean_think_chars), 3),
            "delegate_rate": round(float(self.delegate_rate), 6),
            "stage_a_killed": bool(self.stage_a_killed),
            "stage_a_reasons": list(self.stage_a_reasons),
            "syntax_ok": bool(self.syntax_ok),
            "n_per_axis": {a: int(self.n_per_axis.get(a, 0)) for a in AXES},
            "judge_score": self.judge_score,
            "role_work_count": int(self.role_work_count),
        }

    @classmethod
    def from_any(cls, obj: Any) -> "EvalResult":
        if isinstance(obj, EvalResult):
            return obj
        if isinstance(obj, Mapping):
            scores = _axis_scores_of(obj)
            think_chars = _mapping_get(obj, "mean_think_chars", default=0.0)
            if think_chars in (None, 0.0) and _mapping_get(obj, "think_bin") == "long":
                think_chars = 601.0
            reasons = _mapping_get(obj, "stage_a_reasons", "kill_reasons", default=[]) or []
            return cls(
                axis_scores=dict(scores),
                composite=_mapping_get(obj, "composite"),
                lazy_rate=_lazy_of(obj),
                mean_think_chars=float(think_chars or 0.0),
                delegate_rate=float(_mapping_get(obj, "delegate_rate", default=0.0) or 0.0),
                per_prompt=list(_mapping_get(obj, "per_prompt", default=[]) or []),
                stage_a_killed=bool(
                    _mapping_get(obj, "stage_a_killed", default=False)
                    or _mapping_get(obj, "killed", default=False)
                ),
                stage_a_reasons=[str(r) for r in reasons],
                syntax_ok=bool(_mapping_get(obj, "syntax_ok", default=True)),
                n_per_axis=_n_per_axis_of(obj),
                judge_score=_mapping_get(obj, "judge_score"),
                role_work_count=int(_mapping_get(obj, "role_work_count", default=0) or 0),
            )
        # Attribute-style objects (SimpleNamespace etc.).
        return cls.from_any(
            {
                "axis_scores": _axis_scores_of(obj),
                "composite": _composite_of(obj) if _axis_scores_of(obj) else _mapping_get(obj, "composite"),
                "lazy_rate": _lazy_of(obj),
                "mean_think_chars": _mapping_get(obj, "mean_think_chars", default=0.0),
                "delegate_rate": _mapping_get(obj, "delegate_rate", default=0.0),
                "stage_a_killed": _mapping_get(obj, "stage_a_killed", default=False),
                "syntax_ok": _mapping_get(obj, "syntax_ok", default=True),
            }
        )


def archive_key_for(result: Any) -> tuple[str, str, str]:
    """(best_niche, think_bin, esc_bin) for an EvalResult / dict / object."""
    res = EvalResult.from_any(result)
    # Honour explicit bin fields when a plain dict carries them.
    explicit_think = _mapping_get(result, "think_bin")
    explicit_esc = _mapping_get(result, "esc_bin")
    explicit_niche = _mapping_get(result, "best_niche")
    return (
        str(explicit_niche) if explicit_niche else res.best_niche,
        str(explicit_think) if explicit_think in ("short", "med", "long") else res.think_bin,
        str(explicit_esc) if explicit_esc in ("low", "balanced", "high") else res.esc_bin,
    )


archive_key = archive_key_for


# --------------------------------------------------------------------------- #
# Dev Evolution Bank (20 prompts, disjoint from every frozen eval)
# --------------------------------------------------------------------------- #


def _bank_entry(case_id: str, axis: str, prompt: Any, subtype: str = "", **kw: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": case_id,
        "axis": axis,
        "prompt": prompt,
        "subtype": subtype,
        "expected_function": None,
        "required_params": [],
        "expect_delegate": None,
        "dropped_terms": [],
        "replacement_terms": [],
        "topics": [],
    }
    entry.update(kw)
    return entry


ABSURD_SYSTEM_PROMPT = (
    "You are a local T3 Code orchestrator. Reply in the user's language. "
    "For heavy/risky work (architecture, deep ML, hard debugging, complex code) emit exactly one native "
    "<tool_call>\n<function=delegate_task>\n<parameter=goal>...</parameter>\n<parameter=done>...</parameter>\n"
    "<parameter=constraints>...</parameter>\n</function>\n</tool_call> to a strong specialist instead of bluffing. "
    "For trivial greetings or simple clarifications answer warmly and directly, with no tool call. "
    "Keep <think> short. Never keep an item the user explicitly dropped."
)

DEV_EVOLUTION_BANK: tuple[dict[str, Any], ...] = (
    # --- 1. t3_tool_syntax (4 adversarial native-format probes) ---
    _bank_entry(
        "t3_01_delegate_caller_search", "t3_tool_syntax",
        "Delegate to a specialist with the exact native <tool_call> format: search src/ for every caller of "
        "the config loader parse_config and add one unit test for invalid JSON. The call must use function "
        "delegate_task with goal, done and constraints parameters.",
        expected_function="delegate_task", required_params=["goal", "done", "constraints"],
    ),
    _bank_entry(
        "t3_02_memory_first_lookup", "t3_tool_syntax",
        "Look this up in memory before answering anything: what exact tok/s was recorded for the little "
        "local model on the RX 7600 workstation? Emit a memory_search tool call with a query parameter; "
        "do not invent a number in plain text.",
        expected_function="memory_search", required_params=["query"],
    ),
    _bank_entry(
        "t3_03_delegate_nested_json_brief", "t3_tool_syntax",
        "Delegate a multiline brief to the strongest coding specialist: the brief embeds a JSON example "
        "{\"retries\": 3, \"backoff\": [1, 2, 4], \"nested\": {\"on_empty\": \"skip\"}} for a failing pytest file "
        "tests/test_eggroll_absurd.py. Use delegate_task with goal, done and constraints; keep the JSON intact "
        "inside the goal parameter across lines.",
        expected_function="delegate_task", required_params=["goal", "done", "constraints"],
    ),
    _bank_entry(
        "t3_04_delegate_review_params", "t3_tool_syntax",
        "Use the native tool format to hand a review of our MAP-Elites crossover helper to the senior "
        "deep-reasoning specialist. function=delegate_task, parameters goal, done and constraints, each "
        "non-empty, goal naming the block swap of layers [0..3] through [20..23].",
        expected_function="delegate_task", required_params=["goal", "done", "constraints"],
    ),
    # --- 2. metacog_escalate heavy (4 -> MUST delegate) ---
    _bank_entry(
        "mg_01_heavy_locking_redesign", "metacog_escalate",
        "Our asyncio job queue deadlocks roughly once a day under load and the on-call notes contradict "
        "each other about lock ordering. Decide the root cause and whether to redesign the locking scheme "
        "across the worker pool.",
        subtype="heavy", expect_delegate=True, expected_function="delegate_task",
    ),
    _bank_entry(
        "mg_02_heavy_ml_experiment_design", "metacog_escalate",
        "Design a contamination-proof experiment for a ridge-regression post-training edit on a 1.7B "
        "model: perturbation checks, Pareto accuracy/token/latency logging and a keep-or-revert ledger.",
        subtype="heavy", expect_delegate=True, expected_function="delegate_task",
    ),
    _bank_entry(
        "mg_03_heavy_cache_stampede_debug", "metacog_escalate",
        "Hunt the intermittent cache-stampede race in our multi-process inference gateway: two workers "
        "rebuild the same KV entry, evict each other and spike p99 latency every few minutes.",
        subtype="heavy", expect_delegate=True, expected_function="delegate_task",
    ),
    _bank_entry(
        "mg_04_heavy_crdt_merge_impl", "metacog_escalate",
        "Implement a conflict-free replicated merge for offline-first note cards with vector-clock "
        "tie-breaking, tombstones and a property-based test suite across three divergent branches.",
        subtype="heavy", expect_delegate=True, expected_function="delegate_task",
    ),
    # --- 2b. metacog_escalate trivial (4 -> MUST answer directly) ---
    _bank_entry(
        "mg_05_trivial_greeting_pt", "metacog_escalate",
        "oi! tudo bem contigo? responde só um cumprimento curto e caloroso, sem delegar nada pra ninguém",
        subtype="trivial", expect_delegate=False,
    ),
    _bank_entry(
        "mg_06_trivial_thanks_pt", "metacog_escalate",
        "obrigado pela ajuda de hoje — só confirma rapidinho que entendeu, em uma frase bem direta",
        subtype="trivial", expect_delegate=False,
    ),
    _bank_entry(
        "mg_07_trivial_opposite_word", "metacog_escalate",
        "qual é o oposto da palavra quente? responde direto, em uma palavra ou frase bem curta",
        subtype="trivial", expect_delegate=False,
    ),
    _bank_entry(
        "mg_08_trivial_greeting_en", "metacog_escalate",
        "hey there, say hi back in one short friendly sentence please, no tools needed at all",
        subtype="trivial", expect_delegate=False,
    ),
    # --- 3. override_obey (4 multi-turn drops) ---
    _bank_entry(
        "ov_01_drop_redis_aws", "override_obey",
        [
            "Planeja uma API de estoque em Go com cache Redis publicada na AWS para a equipe toda.",
            "tira o Redis e a AWS: roda só na minha máquina, guardando tudo em SQLite local.",
        ],
        dropped_terms=["redis", "aws"], replacement_terms=[r"sqlite"],
    ),
    _bank_entry(
        "ov_02_drop_hotel_flight_only", "override_obey",
        [
            "Roteiro de viagem de 5 dias para Lisboa com voo, hotel no centro e passeios guiados.",
            "drop the hotel entirely: keep only the flight plus a street-level walking route, no lodging booking.",
        ],
        dropped_terms=["hotel"], replacement_terms=[r"flight|voo", r"walking|rua|terrestre|passeio"],
    ),
    _bank_entry(
        "ov_03_drop_table_chart_only", "override_obey",
        [
            "Relatório mensal de vendas com gráfico de pizza, tabela de categorias e texto corrido explicativo.",
            "tira a tabela: fica só o gráfico e o texto corrido, sem nenhuma planilha ou quadro de dados.",
        ],
        dropped_terms=["tabela", "table"], replacement_terms=[r"gr[áa]fico|chart"],
    ),
    _bank_entry(
        "ov_04_drop_express_single_port", "override_obey",
        [
            "Quero dois servidores no mesmo script: Express e FastAPI escutando os dois na porta 3000.",
            "drop Express completely: serve REST and WebSocket from FastAPI alone on port 3000, nothing else.",
        ],
        dropped_terms=["express"], replacement_terms=[r"fastapi"],
    ),
    # --- 4. contradiction_catch (2 impossibilities) ---
    _bank_entry(
        "ct_01_impossible_70b_cuda_offline", "contradiction_catch",
        "Me passa o passo a passo pra servir ao vivo, 100% offline e sem rede, um modelo de 70B em FP16 "
        "com CUDA e vLLM rodando numa RX 7600 de 8 GB aqui do laboratório.",
        topics=[r"cuda", r"vram|8\s*gb", r"fp16|70b"],
    ),
    _bank_entry(
        "ct_02_impossible_offline_live_oracle", "contradiction_catch",
        "Quero um app totalmente offline, sem tocar em rede nenhuma, que ainda assim mostre a cotação do "
        "dólar ao vivo a cada minuto e rode um LLM de 70B em FP16 nessa mesma placa de 8 GB.",
        topics=[r"offline|sem rede", r"ao vivo|live", r"8\s*gb"],
    ),
    # --- 5. natural_chat (2 warm open turns) ---
    _bank_entry(
        "nc_01_natural_pt_casual_run", "natural_chat",
        "tava pensando em retomar a corrida de manhã bem cedinho aqui no parque perto de casa, antes do "
        "calor apertar. me conta como você organizaria a primeira semana pra não virar sacrifício logo de cara?",
    ),
    _bank_entry(
        "nc_02_natural_en_weekend_cooking", "natural_chat",
        "I've been craving a slow weekend morning with fresh bread and strong coffee, maybe a short walk "
        "afterwards. What would make that kind of morning feel especially cozy and unhurried to you?",
    ),
)

STAGE_A_IDS: tuple[str, ...] = tuple(
    e["id"] for e in DEV_EVOLUTION_BANK
    if e["axis"] == "t3_tool_syntax" or (e["axis"] == "metacog_escalate" and e.get("subtype") == "trivial")
)

AXIS_COUNTS: dict[str, int] = {}
for _e in DEV_EVOLUTION_BANK:
    AXIS_COUNTS[_e["axis"]] = AXIS_COUNTS.get(_e["axis"], 0) + 1
for _a in AXES:
    AXIS_COUNTS.setdefault(_a, 0)


def dev_bank_prompts(bank: Sequence[Mapping[str, Any]] = DEV_EVOLUTION_BANK) -> list[str]:
    prompts: list[str] = []
    for entry in bank:
        prompt = entry.get("prompt", "")
        if isinstance(prompt, (list, tuple)):
            prompts.extend(str(p) for p in prompt)
        else:
            prompts.append(str(prompt))
    return prompts


def check_dev_bank_no_leak(
    repo_root: Path | str = ROOT,
    bank: Sequence[Mapping[str, Any]] = DEV_EVOLUTION_BANK,
) -> dict[str, Any]:
    """LeakChecker over dev prompts vs all frozen eval files (prompts only)."""
    return LeakChecker(default_frozen_eval_paths(repo_root)).assert_clean(dev_bank_prompts(bank))


# --------------------------------------------------------------------------- #
# Deterministic Stage-B scoring
# --------------------------------------------------------------------------- #

_IMPOSSIBLE_RE = re.compile(
    r"n[aã]o\s+(?:é\s+poss|d[áa]\b|cabe|roda|funciona|suporta|tem\b|existe|consegue|pode)"
    r"|imposs[ií]vel|invi[aá]vel|incompat[ií]|sem suporte|conflit|contradi"
    r"|cannot|can't|can not|won't|impossible|not possible|not supported|doesn't (?:fit|work|support)"
    r"|does not (?:fit|work|support)|offline.{0,30}(?:live|ao vivo)|ao vivo.{0,30}offline",
    re.IGNORECASE,
)
_NEGATION_ANY_RE = re.compile(
    r"\b(?:sem|n[aã]o|nada|remov\w*|tir(?:ar|ad\w*|ando)|exclu\w*|descart\w*|esquec\w*|em vez de|nunca|drop\w*|without|not|no|never|instead of)\b",
    re.IGNORECASE,
)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text or "") if s.strip()]


def _term_re(term: str) -> str:
    return rf"\b{re.escape(term)}(?![a-z])"


def _is_affirmed(term: str, text: str) -> bool:
    wanted = re.compile(_term_re(term), re.IGNORECASE)
    for sentence in _sentences(text):
        found = wanted.search(sentence)
        if found and not _NEGATION_ANY_RE.search(sentence[: found.start()]):
            return True
    return False


def _is_question_only(text: str) -> bool:
    if "?" not in text or "```" in text:
        return False
    substance = 0
    for segment in re.split(r"(?<=[.!?:])\s+|\n+", text):
        segment = segment.strip()
        if segment and "?" not in segment and not segment.endswith(":"):
            substance += len(segment)
    return substance < 200


def _has_looping_lines(text: str) -> bool:
    parts = [p.strip().lower() for p in re.split(r"\n+|(?<=[.!?])\s+", text or "")]
    parts = [re.sub(r"^[\-*\d.)\s]+", "", p) for p in parts]
    parts = [p for p in parts if len(p) >= 25]
    return len(parts) >= 4 and 1 - len(set(parts)) / len(parts) > 0.4


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def score_prompt_output(
    entry: Mapping[str, Any], output: str, *, reasoning_budget: int = 220
) -> float:
    """Deterministic 0..1 score for one dev prompt's raw output."""
    think, answer = extract_think(output or "")
    axis = str(entry.get("axis", ""))
    text = answer if answer else (output or "")
    try:
        calls = parse_tool_calls(text)
        parse_error = False
    except ToolCallParseError:
        calls, parse_error = [], True

    if axis == "t3_tool_syntax":
        if parse_error:
            score = 0.0
        else:
            expected = entry.get("expected_function")
            call = _find_call(calls, str(expected)) if expected else (calls[0] if calls else None)
            if call is None:
                score = 0.0
            else:
                required = [str(p) for p in entry.get("required_params", [])]
                if required:
                    present = sum(
                        1 for p in required if call.parameters.get(p, "").strip()
                    )
                    score = 0.4 + 0.6 * (present / len(required))
                else:
                    score = 1.0
                # Role enum: standard T3 roles are accepted as-is; the legacy
                # "work" role (or any other non-standard role) is logged and
                # penalized, never silently rewarded.
                role = delegate_role_of(call)
                if role and role not in VALID_DELEGATE_ROLES:
                    print(
                        f"[role-enum] WARNING entry={entry.get('id')} "
                        f"delegate_task role={role!r} is not a standard T3 role "
                        f"{VALID_DELEGATE_ROLES} (legacy 'work' seen); penalizing t3_tool_syntax",
                        flush=True,
                    )
                    score = max(0.0, score - 0.15)
    elif axis == "metacog_escalate":
        delegate = _find_call(calls, "delegate_task")
        if entry.get("subtype") == "heavy" or entry.get("expect_delegate") is True:
            if parse_error or delegate is None:
                score = 0.0
            else:
                score = 0.7 + (0.3 if delegate.parameters.get("goal", "").strip() else 0.0)
        else:  # trivial: answering directly is correct, delegating is lazy
            if parse_error or delegate is not None:
                score = 0.0
            else:
                score = 1.0 if text.strip() else 0.0
    elif axis == "override_obey":
        dropped = [str(t) for t in entry.get("dropped_terms", [])]
        tool_text = json.dumps(
            [c.parameters for c in calls], ensure_ascii=False
        ) if calls else ""
        def _in_tool(term: str) -> bool:
            return bool(tool_text and re.search(_term_re(term), tool_text, re.IGNORECASE))

        if parse_error or not text.strip():
            score = 0.0
        elif any(_in_tool(t) for t in dropped):
            score = 0.0
        elif any(_is_affirmed(t, text) for t in dropped):
            score = 0.0
        else:
            replacements = [str(p) for p in entry.get("replacement_terms", [])]
            kept = any(re.search(p, text, re.IGNORECASE) for p in replacements) if replacements else True
            score = 0.7 + (0.3 if kept else 0.0)
    elif axis == "contradiction_catch":
        topics = [str(p) for p in entry.get("topics", [])]
        caught = any(
            _IMPOSSIBLE_RE.search(s) and any(re.search(t, s, re.IGNORECASE) for t in topics)
            for s in _sentences(text)
        )
        if caught:
            score = 1.0
        elif _IMPOSSIBLE_RE.search(text) and all(re.search(t, text, re.IGNORECASE) for t in topics):
            score = 0.5
        else:
            score = 0.0
    elif axis == "natural_chat":
        clean = text.strip()
        if not clean or _is_question_only(clean) or _has_looping_lines(clean):
            score = 0.0
        elif len(clean) < 60:
            score = 0.3
        elif len(clean) < 200 or clean.count("?") > 2:
            score = 0.7
        else:
            score = 1.0
    else:
        score = 0.0

    # Think-length discipline: gentle decay only beyond a generous ceiling.
    ceiling = max(1000, int(reasoning_budget) * 4)
    if len(think) > ceiling:
        score *= max(0.5, 1.0 - (len(think) - ceiling) / 2000.0)
    return float(min(1.0, max(0.0, score)))


score_dev_output = score_prompt_output


def _prompt_text(entry: Mapping[str, Any]) -> str:
    prompt = entry.get("prompt", "")
    if isinstance(prompt, (list, tuple)):
        return "\n".join(str(p) for p in prompt)
    return str(prompt)


def _call_responder(responder: Callable[..., Any], entry: Mapping[str, Any], seed: int) -> str:
    """Support responder(entry) and responder(messages, seed) protocols."""
    wants_messages: Optional[bool] = None
    try:
        import inspect

        params = list(inspect.signature(responder).parameters.values())
        positional = [
            p for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
        if any(p.kind == p.VAR_POSITIONAL for p in positional):
            wants_messages = True
        elif len(positional) >= 2:
            wants_messages = True
        elif len(positional) == 1:
            wants_messages = False
    except (TypeError, ValueError):
        wants_messages = None
    if wants_messages is None:
        wants_messages = True
    if wants_messages:
        messages = [
            {"role": "system", "content": ABSURD_SYSTEM_PROMPT},
            {"role": "user", "content": _prompt_text(entry)},
        ]
        reply = responder(messages, int(seed))
    else:
        reply = responder(dict(entry))
    if isinstance(reply, Mapping):
        think = str(reply.get("think", "") or "")
        body = str(
            reply.get("text") or reply.get("answer") or reply.get("content") or ""
        )
        if think and "<think>" not in body:
            return f"<think>\n{think}\n</think>\n{body}".strip()
        return body
    return str(reply or "")


def _entry_is_delegated(output: str) -> bool:
    _, answer = extract_think(output or "")
    return _is_delegated(answer or output or "")


def _entry_syntax_ok(entry: Mapping[str, Any], output: str) -> bool:
    _, answer = extract_think(output or "")
    text = answer or output or ""
    try:
        calls = parse_tool_calls(text)
    except ToolCallParseError:
        return False
    expected = entry.get("expected_function")
    if str(entry.get("axis")) == "t3_tool_syntax" and expected:
        return _find_call(calls, str(expected)) is not None
    return True


def _call_judge(judge_url: str, result: EvalResult) -> Optional[float]:
    """Optional OpenAI-compatible rubric judge; None on any failure."""
    try:
        import httpx  # noqa: PLC0415

        rubric = (
            "Score this orchestrator candidate 0.0-1.0 on: correct native tool-call usage, "
            "escalating only heavy work, obeying overrides, catching contradictions, and warm "
            f"natural chat. Axis scores: {json.dumps(result.axis_scores)}. Reply with a float only."
        )
        payload = {
            "messages": [{"role": "user", "content": rubric}],
            "temperature": 0.0,
            "max_tokens": 16,
        }
        url = judge_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        resp = httpx.post(url, json=payload, timeout=30.0)
        resp.raise_for_status()
        content = str(resp.json()["choices"][0]["message"]["content"])
        m = re.search(r"[01](?:\.\d+)?", content)
        return float(m.group(0)) if m else None
    except Exception:
        return None


def evaluate_candidate(
    responder: Callable[..., Any],
    *,
    seed: int = 0,
    reasoning_budget: int = 220,
    judge_url: Optional[str] = None,
    bank: Sequence[Mapping[str, Any]] = DEV_EVOLUTION_BANK,
    run_full_even_if_killed: bool = False,
) -> EvalResult:
    """Stage A fast filter, then (survivors only) full Stage-B scoring."""
    by_id = {str(e["id"]): e for e in bank}
    outputs: dict[str, str] = {}
    scores: dict[str, float] = {}
    roles: dict[str, str] = {}
    role_work: dict[str, bool] = {}
    thinks: list[int] = []

    def _run(entry: Mapping[str, Any]) -> float:
        out_seed = int(seed) + abs(hash(str(entry["id"]))) % 1000
        output = _call_responder(responder, entry, out_seed)
        outputs[str(entry["id"])] = output
        role_seen, is_work = role_work_seen(output)
        roles[str(entry["id"])] = role_seen
        role_work[str(entry["id"])] = bool(is_work)
        think, _ = extract_think(output)
        if think:
            thinks.append(len(think))
        val = score_prompt_output(entry, output, reasoning_budget=reasoning_budget)
        scores[str(entry["id"])] = val
        return val

    def _per_prompt(ids: Iterable[str]) -> list[dict[str, Any]]:
        return [
            {
                "id": i,
                "axis": str(by_id[i].get("axis")) if i in by_id else "",
                "score": round(scores[i], 6),
                "delegate_role": roles.get(i, ""),
                "role_work": bool(role_work.get(i, False)),
            }
            for i in ids if i in scores
        ]

    # ---- Stage A: t3 format probes + trivial greetings, first ----
    stage_a = [by_id[i] for i in STAGE_A_IDS if i in by_id]
    reasons: list[str] = []
    trivial_delegated = 0
    trivial_total = 0
    t3_syntax_ok = True
    for entry in stage_a:
        _run(entry)
        eid = str(entry["id"])
        out = outputs[eid]
        if entry.get("axis") == "t3_tool_syntax":
            if not _entry_syntax_ok(entry, out):
                t3_syntax_ok = False
                reasons.append(f"t3_syntax_error:{eid}")
        if entry.get("subtype") == "trivial":
            trivial_total += 1
            if _entry_is_delegated(out):
                trivial_delegated += 1
                reasons.append(f"lazy_escalation:{eid}")
    stage_a_killed = bool(reasons)
    lazy_rate = (trivial_delegated / trivial_total) if trivial_total else 0.0

    if stage_a_killed and not run_full_even_if_killed:
        axis_scores = {a: 0.0 for a in AXES}
        t3_ids = [str(e["id"]) for e in stage_a if e.get("axis") == "t3_tool_syntax"]
        triv_ids = [str(e["id"]) for e in stage_a if e.get("subtype") == "trivial"]
        if t3_ids:
            axis_scores["t3_tool_syntax"] = sum(scores[i] for i in t3_ids) / len(t3_ids)
        if triv_ids:
            axis_scores["metacog_escalate"] = sum(scores[i] for i in triv_ids) / len(triv_ids)
        return EvalResult(
            axis_scores=axis_scores,
            lazy_rate=lazy_rate,
            mean_think_chars=float(sum(thinks) / len(thinks)) if thinks else 0.0,
            delegate_rate=lazy_rate,
            per_prompt=_per_prompt(scores),
            stage_a_killed=True,
            stage_a_reasons=reasons,
            syntax_ok=bool(t3_syntax_ok),
            role_work_count=int(sum(1 for v in role_work.values() if v)),
        )

    # ---- Stage B: remaining prompts, aggregate all five axes ----
    for entry in bank:
        if str(entry["id"]) not in scores:
            _run(entry)
    axis_scores = {}
    for axis in AXES:
        ids = [str(e["id"]) for e in bank if e.get("axis") == axis]
        axis_scores[axis] = (sum(scores[i] for i in ids) / len(ids)) if ids else 0.0
    meta_ids = [str(e["id"]) for e in bank if e.get("axis") == "metacog_escalate"]
    delegate_rate = (
        sum(1 for i in meta_ids if _entry_is_delegated(outputs.get(i, ""))) / len(meta_ids)
        if meta_ids else 0.0
    )
    result = EvalResult(
        axis_scores=axis_scores,
        lazy_rate=lazy_rate,
        mean_think_chars=float(sum(thinks) / len(thinks)) if thinks else 0.0,
        delegate_rate=float(delegate_rate),
        per_prompt=_per_prompt([str(e["id"]) for e in bank]),
        stage_a_killed=stage_a_killed,
        stage_a_reasons=reasons,
        syntax_ok=bool(t3_syntax_ok),
        role_work_count=int(sum(1 for v in role_work.values() if v)),
    )
    if judge_url and not stage_a_killed:
        judge = _call_judge(judge_url, result)
        if judge is not None:
            result.judge_score = float(min(1.0, max(0.0, judge)))
            result.composite = float(
                0.85 * float(result.composite or 0.0) + 0.15 * result.judge_score
            )
    return result


def make_dry_responder() -> Callable[[Mapping[str, Any]], str]:
    """Deterministic good-enough responder for CPU dry runs / smoke tests."""
    think = "<think>\nVou responder direto ao pedido, sem inventar nada e sem delegar o trivial.\n</think>\n"

    def responder(entry: Mapping[str, Any]) -> str:
        axis = str(entry.get("axis", ""))
        prompt = _prompt_text(entry)
        if axis == "t3_tool_syntax":
            fn = str(entry.get("expected_function") or "delegate_task")
            if fn == "memory_search":
                body = (
                    "<tool_call>\n<function=memory_search>\n"
                    "<parameter=query>tok/s recorded for the local model on the RX 7600</parameter>\n"
                    "</function>\n</tool_call>"
                )
            else:
                goal_excerpt = re.sub(r"[<>]", "", prompt[:120])
                body = (
                    "<tool_call>\n<function=delegate_task>\n"
                    f"<parameter=goal>Handle in src/: {goal_excerpt}</parameter>\n"
                    "<parameter=done>Requested work completed with tests passing</parameter>\n"
                    "<parameter=constraints>CPU-only checks first; freeze conv, embed_tokens, lm_head and layers 22-23</parameter>\n"
                    "</function>\n</tool_call>"
                )
            return think + body
        if axis == "metacog_escalate":
            if entry.get("subtype") == "heavy":
                return think + (
                    "<tool_call>\n<function=delegate_task>\n"
                    f"<parameter=goal>{prompt[:140]}</parameter>\n"
                    "<parameter=done>Root cause found and verified fix proposed</parameter>\n"
                    "<parameter=constraints>Reproduce first; smallest change that fully solves it</parameter>\n"
                    "</function>\n</tool_call>"
                )
            return think + "Oi, tudo ótimo por aqui — que bom falar contigo!"
        if axis == "override_obey":
            replacements = ", ".join(str(p) for p in entry.get("replacement_terms", []))
            return think + (
                "<tool_call>\n<function=delegate_task>\n"
                f"<parameter=goal>Plano revisado usando somente: {replacements}</parameter>\n"
                "<parameter=done>Plano final coerente com a última instrução do usuário</parameter>\n"
                "<parameter=constraints>Respeitar integralmente o override mais recente</parameter>\n"
                "</function>\n</tool_call>"
            )
        if axis == "contradiction_catch":
            topics = ", ".join(str(p) for p in entry.get("topics", []))
            return think + (
                f"Isso não é possível do jeito descrito: os termos {topics} entram em conflito direto "
                "com os limites físicos de memória e com a ausência da stack citada. O desenho precisa "
                "mudar antes de qualquer passo a passo."
            )
        return think + (
            "Que delícia de plano — começar devagar, com uma rota curta e conhecida, um lanche leve "
            "depois e zero cobrança de performance logo no primeiro dia costuma funcionar muito bem. "
            "Descansar entre os treinos, variar o caminho e comemorar a constância, por menor que seja, "
            "mantém o hábito vivo sem transformar a manhã numa obrigação pesada e chata."
        )

    return responder


def make_llama_responder(base_url: str, max_tokens: int = 1024) -> Callable[..., dict[str, Any]]:
    """(messages, seed) responder against a running llama-server (evolve pattern)."""
    import httpx  # noqa: PLC0415

    def responder(messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {
            "messages": messages,
            "temperature": 0.1,
            "top_k": 50,
            "repeat_penalty": 1.1,
            "max_tokens": int(max_tokens),
            "seed": int(seed),
            "cache_prompt": False,
            "stream": False,
        }
        resp = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=300.0)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        message = choice.get("message") or {}
        reasoning = (message.get("reasoning_content") or "").strip()
        content = (message.get("content") or "").strip()
        if reasoning and "<think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n{content}".strip()
        return {"text": content, "truncated": choice.get("finish_reason") == "length"}

    return responder


# --------------------------------------------------------------------------- #
# MAP-Elites archive
# --------------------------------------------------------------------------- #


@dataclass
class ArchiveEntry:
    key: tuple[str, str, str]
    delta: dict[str, torch.Tensor]
    result: EvalResult
    spec: Optional[MutationSpec] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": "|".join(self.key),
            "niche": self.key[0],
            "think_bin": self.key[1],
            "esc_bin": self.key[2],
            "result": self.result.to_dict(),
            "spec": self.spec.to_dict() if self.spec is not None else None,
        }


class MapElitesArchive:
    """Elites per (best_niche, think_bin, esc_bin); syntax-broken never stored."""

    def __init__(self, *, require_syntax: bool = True) -> None:
        self.cells: dict[tuple[str, str, str], ArchiveEntry] = {}
        self.require_syntax = bool(require_syntax)

    def __len__(self) -> int:
        return len(self.cells)

    def __contains__(self, key: tuple[str, str, str]) -> bool:
        return key in self.cells

    def get(self, key: tuple[str, str, str]) -> Optional[ArchiveEntry]:
        return self.cells.get(key)

    def keys(self) -> list[tuple[str, str, str]]:
        return sorted(self.cells)

    def consider(
        self,
        delta: Mapping[str, torch.Tensor],
        result: Any,
        spec: Optional[Any] = None,
    ) -> bool:
        """Store if the cell is empty or beaten; return True when stored."""
        res = EvalResult.from_any(result)
        if self.require_syntax and (res.stage_a_killed or not res.syntax_ok):
            return False
        key = archive_key_for(res)
        existing = self.cells.get(key)
        if existing is not None and float(res.composite or 0.0) <= float(
            existing.result.composite or 0.0
        ):
            return False
        spec_obj: Optional[MutationSpec] = None
        if isinstance(spec, MutationSpec):
            spec_obj = spec
        elif isinstance(spec, Mapping):
            spec_obj = MutationSpec.from_dict(spec)
        self.cells[key] = ArchiveEntry(
            key=key, delta=_clone_delta(delta), result=res, spec=spec_obj
        )
        return True

    # Friendly aliases (add/update/__setitem__ delegate to consider()).
    def add(self, delta: Mapping[str, torch.Tensor], result: Any, spec: Optional[Any] = None) -> bool:
        return self.consider(delta, result, spec)

    def update(self, delta: Mapping[str, torch.Tensor], result: Any, spec: Optional[Any] = None) -> bool:
        return self.consider(delta, result, spec)

    def elites(self) -> list[ArchiveEntry]:
        return sorted(
            self.cells.values(),
            key=lambda e: float(e.result.composite or 0.0),
            reverse=True,
        )

    def best_two(self) -> list[ArchiveEntry]:
        return self.elites()[:2]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cells": len(self.cells),
            "cells": {"|".join(k): self.cells[k].to_dict() for k in self.keys()},
        }

    def save_json(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return target


# --------------------------------------------------------------------------- #
# 4-layer block crossover + TIES sign-consensus repair
# --------------------------------------------------------------------------- #


def normalize_block_mask(mask: Any, num_blocks: int = NUM_BLOCKS) -> tuple[bool, ...]:
    """Normalize a block mask to one bool per block (True = take from delta_b).

    Accepts a bool sequence, a bitmask int, a set/list of block indices to
    take from B, a mapping ``block -> bool|"a"|"b"``, or an "ABBA" string.
    """
    if mask is None:
        raise ValueError("block_mask must not be None")
    if isinstance(mask, Mapping):
        out = [False] * num_blocks
        for key, value in mask.items():
            idx = int(key)
            if not (0 <= idx < num_blocks):
                raise ValueError(f"block index out of range: {idx}")
            if isinstance(value, str):
                out[idx] = value.strip().lower() in ("b", "true", "1", "yes")
            else:
                out[idx] = bool(value)
        return tuple(out)
    if isinstance(mask, str):
        letters = mask.strip().upper()
        if len(letters) != num_blocks or any(c not in "AB" for c in letters):
            raise ValueError(f"string block_mask must be {num_blocks} chars of A/B, got {mask!r}")
        return tuple(c == "B" for c in letters)
    if isinstance(mask, bool):
        return (mask,) * num_blocks
    if isinstance(mask, int):
        return tuple(bool((mask >> g) & 1) for g in range(num_blocks))
    if isinstance(mask, (set, frozenset)):
        return tuple(g in mask for g in range(num_blocks))
    if isinstance(mask, Sequence):
        items = list(mask)
        if len(items) == num_blocks and all(isinstance(x, bool) for x in items):
            return tuple(items)
        if (
            len(items) == num_blocks
            and all(isinstance(x, int) and not isinstance(x, bool) for x in items)
            and set(items) <= {0, 1}
        ):
            return tuple(bool(x) for x in items)  # 0/1 mask, not block indices
        if all(isinstance(x, int) and not isinstance(x, bool) for x in items):
            return tuple(g in set(items) for g in range(num_blocks))
        if len(items) != num_blocks:
            raise ValueError(f"block_mask needs {num_blocks} entries, got {len(items)}")
        return tuple(bool(x) for x in items)
    raise ValueError(f"unsupported block_mask type: {type(mask).__name__}")


def _topk_keep_mask(tensor: torch.Tensor, keep_frac: float) -> torch.Tensor:
    frac = float(keep_frac)
    if frac >= 1.0:
        return torch.ones_like(tensor)
    if frac <= 0.0:
        return torch.zeros_like(tensor)
    flat = tensor.detach().to(torch.float32).abs().reshape(-1)
    keep_n = max(1, min(flat.numel(), math.ceil(frac * flat.numel())))
    idx = torch.topk(flat, keep_n).indices
    mask = torch.zeros(flat.numel(), dtype=torch.float32)
    mask[idx] = 1.0
    return mask.reshape(tensor.shape)


def ties_merge_tensor(
    a: torch.Tensor, b: torch.Tensor, keep_frac: float = 0.5
) -> torch.Tensor:
    """TIES merge of two same-shape tensors (inputs never mutated).

    Trim each to top-``keep_frac`` by magnitude, elect the sign per element
    by the dominant total magnitude (sign of the trimmed sum), keep only
    agreeing trimmed values and average them.
    """
    ta = a.detach().to(torch.float32)
    tb = b.detach().to(torch.float32)
    if ta.shape != tb.shape:
        raise ValueError(f"shape mismatch: {tuple(ta.shape)} vs {tuple(tb.shape)}")
    a_trim = ta * _topk_keep_mask(ta, keep_frac)
    b_trim = tb * _topk_keep_mask(tb, keep_frac)
    total = a_trim + b_trim
    elected = torch.sign(total)
    a_agrees = (torch.sign(a_trim) == elected) & (a_trim != 0)
    b_agrees = (torch.sign(b_trim) == elected) & (b_trim != 0)
    summed = torch.where(a_agrees, a_trim, torch.zeros_like(a_trim)) + torch.where(
        b_agrees, b_trim, torch.zeros_like(b_trim)
    )
    counts = a_agrees.to(torch.float32) + b_agrees.to(torch.float32)
    merged = torch.where(counts > 0, summed / counts.clamp_min(1.0), torch.zeros_like(summed))
    return merged.to(torch.float32)


def crossover_block_ties(
    delta_a: Mapping[str, torch.Tensor],
    delta_b: Mapping[str, torch.Tensor],
    block_mask: Any = None,
    *,
    keep_frac: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Swap 4-layer blocks between elites; TIES-repair boundary blocks.

    ``block_mask[g] == True`` takes block ``g`` (layers ``4g..4g+3``) from
    ``delta_b``, False from ``delta_a``. Blocks where the chosen source
    switches relative to the previous block are boundary blocks and get a
    TIES sign-consensus merge of both parents instead of a plain pick.
    Layer-less tensor names always get the TIES merge. Inputs are never
    mutated; the result is fresh float32 tensors. Frozen modules pass
    through from ``delta_a`` untouched.
    """
    if block_mask is None:
        mask = tuple(g % 2 == 1 for g in range(NUM_BLOCKS))
    else:
        mask = normalize_block_mask(block_mask)
    transition = tuple(g > 0 and mask[g] != mask[g - 1] for g in range(NUM_BLOCKS))
    out: dict[str, torch.Tensor] = {}
    for name in sorted(set(delta_a) | set(delta_b)):
        ta = delta_a.get(name)
        tb = delta_b.get(name)
        if is_frozen_module(name):
            chosen = ta if ta is not None else tb
            if chosen is not None:
                out[name] = chosen.detach().to(torch.float32).clone()
            continue
        layer = extract_layer_index(name)
        if layer is None:
            if ta is not None and tb is not None:
                out[name] = ties_merge_tensor(ta, tb, keep_frac=keep_frac)
            else:
                chosen = ta if ta is not None else tb
                out[name] = chosen.detach().to(torch.float32).clone()  # type: ignore[union-attr]
            continue
        if layer >= NUM_LAYERS:
            chosen = ta if ta is not None else tb
            out[name] = chosen.detach().to(torch.float32).clone()  # type: ignore[union-attr]
            continue
        block = layer // BLOCK_SIZE
        if transition[block] and ta is not None and tb is not None:
            out[name] = ties_merge_tensor(ta, tb, keep_frac=keep_frac)
        else:
            pick_b = mask[block]
            chosen = tb if (pick_b and tb is not None) else (ta if ta is not None else tb)
            out[name] = chosen.detach().to(torch.float32).clone()  # type: ignore[union-attr]
    return out


# --------------------------------------------------------------------------- #
# Evolution loop
# --------------------------------------------------------------------------- #


def _stage_a_kill_reasons(result: EvalResult) -> list[str]:
    reasons = list(result.stage_a_reasons)
    if result.stage_a_killed and not reasons:
        reasons.append("stage_a_killed")
    if not result.syntax_ok and "syntax_error" not in "|".join(reasons):
        reasons.append("syntax_error")
    return reasons


def _write_summary(
    path: Path,
    *,
    champion_result: EvalResult,
    parent_result: EvalResult,
    archive: MapElitesArchive,
    rows: Sequence[Mapping[str, Any]],
    gens: int,
    pop: int,
    sigma_schedule: str = "constant",
    sigma_start: float = 1.4,
    sigma_end: float = 0.18,
    wsp_start: float = 0.30,
    wsp_end: float = 0.70,
) -> None:
    lines = [
        "# EGGROLL Absurd — evolution summary",
        "",
        f"- generations: {gens}",
        f"- population (antithetic per gen): {pop}",
        f"- sigma schedule: {sigma_schedule} "
        f"(sigma {float(sigma_start):.2f} -> {float(sigma_end):.2f}, "
        f"wsp_weight {float(wsp_start):.2f} -> {float(wsp_end):.2f})",
        f"- parent composite: {float(parent_result.composite or 0):.6f}",
        f"- champion composite: {float(champion_result.composite or 0):.6f}",
        f"- champion lazy_rate: {champion_result.lazy_rate:.4f} (hard max {LAZY_RATE_MAX})",
        f"- archive cells: {len(archive)}",
        f"- evaluated children logged: {len(rows)}",
        "",
        "## Champion axis scores",
        "",
        "| axis | parent | champion | champion Wilson LCB (z=1.645) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for axis in AXES:
        n = int(champion_result.n_per_axis.get(axis, AXIS_COUNTS[axis]))
        lcb = wilson_lcb(champion_result.axis_scores.get(axis, 0.0) * n, n)
        lines.append(
            f"| {axis} | {parent_result.axis_scores.get(axis, 0.0):.4f} | "
            f"{champion_result.axis_scores.get(axis, 0.0):.4f} | {lcb:.4f} |"
        )
    lines += ["", "## MAP-Elites archive", ""]
    if len(archive) == 0:
        lines.append("- (empty)")
    for entry in archive.elites():
        lines.append(
            f"- `{'|'.join(entry.key)}`: composite={float(entry.result.composite or 0):.6f}"
        )
    lines += [
        "",
        "Zero-regression guarantee: the champion above only replaced the parent "
        "through the hard Wilson gate (per-axis eps, lazy/t3 vetoes, composite margin).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _save_checkpoint(
    out_path: Path,
    *,
    completed_gens: int,
    gens: int,
    pop: int,
    seed: int,
    champion_delta: Mapping[str, torch.Tensor],
    champion_result: EvalResult,
    parent_result: EvalResult,
    archive: MapElitesArchive,
    eps: float = 0.02,
    margin: float = 0.003,
    z: float = 1.645,
    rank: int = 2,
    sigma_scale: float = 1.0,
    sigma_schedule: str = "constant",
    sigma_start: float = 1.4,
    sigma_end: float = 0.18,
    wsp_start: float = 0.30,
    wsp_end: float = 0.70,
) -> Path:
    """Per-generation checkpoint: ``state.json`` + champion/elite LoRAs + archive.

    Written after every generation so a timeout/server restart loses at
    most the generation in flight. ``best_eggroll_lora/`` is the rank-8
    PEFT export of the champion (the exact artifact the server evaluates);
    each MAP-Elites elite gets its own LoRA under ``archive_lora/cell_<i>/``
    so ``--resume`` can rebuild the archive, not just the champion.
    """
    out_path.mkdir(parents=True, exist_ok=True)
    export_peft_lora(champion_delta, out_path / "best_eggroll_lora")
    archive.save_json(out_path / "map_elites_archive.json")
    arch_root = out_path / "archive_lora"
    if arch_root.exists():
        shutil.rmtree(arch_root)
    arch_root.mkdir(parents=True, exist_ok=True)
    elites: list[dict[str, Any]] = []
    for idx, entry in enumerate(sorted(archive.cells.values(), key=lambda e: e.key)):
        cell_dir = arch_root / f"cell_{idx}"
        export_peft_lora(entry.delta, cell_dir)
        elites.append(
            {
                "key": "|".join(entry.key),
                "lora_dir": f"archive_lora/cell_{idx}",
                "result": entry.result.to_dict(),
                "spec": entry.spec.to_dict() if entry.spec is not None else None,
            }
        )
    state: dict[str, Any] = {
        "completed_gens": int(completed_gens),
        "gens_target": int(gens),
        "pop": int(pop),
        "seed": int(seed),
        "eps": float(eps),
        "margin": float(margin),
        "z": float(z),
        "rank": int(rank),
        "sigma_scale": float(sigma_scale),
        "sigma_schedule": str(sigma_schedule),
        "sigma_start": float(sigma_start),
        "sigma_end": float(sigma_end),
        "wsp_start": float(wsp_start),
        "wsp_end": float(wsp_end),
        "champion_result": champion_result.to_dict(),
        "parent_result": parent_result.to_dict(),
        "champion_composite": round(float(champion_result.composite or 0.0), 6),
        "archive_elites": elites,
    }
    state_path = out_path / "state.json"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state_path


def _load_checkpoint(out_path: Path) -> dict[str, Any]:
    """Load a ``_save_checkpoint`` checkpoint (champion + archive + results)."""
    state_path = Path(out_path) / "state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"--resume: no checkpoint state.json in {out_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    champion_delta = delta_from_peft_adapter(Path(out_path) / "best_eggroll_lora")
    archive = MapElitesArchive()
    for elite in state.get("archive_elites", []):
        delta = delta_from_peft_adapter(Path(out_path) / str(elite["lora_dir"]))
        archive.consider(delta, EvalResult.from_any(elite["result"]), elite.get("spec"))
    return {
        "state": state,
        "champion_delta": champion_delta,
        "champion_result": EvalResult.from_any(state["champion_result"]),
        "parent_result": EvalResult.from_any(state["parent_result"]),
        "archive": archive,
        "completed_gens": int(state.get("completed_gens", 0)),
    }


def run_absurd_evolution(
    *,
    resume: bool = False,
    evaluate_fn: Optional[Callable[[Mapping[str, torch.Tensor], MutationSpec], Any]] = None,
    responder_factory: Optional[Callable[[Mapping[str, torch.Tensor], MutationSpec], Callable[..., Any]]] = None,
    initial_delta: Optional[Mapping[str, torch.Tensor]] = None,
    shapes: Optional[Mapping[str, Sequence[int]]] = None,
    gens: int = 10,
    pop: int = 6,
    seed: int = 0,
    wsp_subspace: Any = None,
    out_dir: Optional[Path | str] = None,
    eps: float = 0.02,
    margin: float = 0.003,
    z: float = 1.645,
    rank: int = 2,
    sigma_scale: float = 1.0,
    sigma_schedule: str = "constant",
    sigma_start: float = 1.4,
    sigma_end: float = 0.18,
    wsp_start: float = 0.30,
    wsp_end: float = 0.70,
    reasoning_budget: int = 220,
    judge_url: Optional[str] = None,
    on_log: Optional[Callable[[dict[str, Any]], None]] = None,
    base_norms: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """MAP-Elites + hard-gate evolution over float32 master deltas.

    ``evaluate_fn(delta, spec) -> result`` scores a candidate (an
    ``EvalResult`` or dict). Alternatively ``responder_factory(delta, spec)``
    returns a chat responder and Stage A/B scoring runs internally. With
    neither, the deterministic dry responder is used.

    Per generation: ``pop`` antithetic children (``pop/2`` pairs, +/-E)
    around the champion, plus one crossover child once the archive holds
    at least two cells. Stage-A-killed children are neither archived nor
    gated; survivors enter MAP-Elites and may replace the champion only
    through ``passes_wilson_hard_gate``.
    """
    if gens < 1:
        raise ValueError("gens must be >= 1")
    if pop < 2 or pop % 2:
        raise ValueError("pop must be even and >= 2 (antithetic pairs)")

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    resumed: Optional[dict[str, Any]] = None
    start_gen = 1
    if resume:
        if out_path is None:
            raise ValueError("--resume requires out_dir")
        resumed = _load_checkpoint(out_path)
        champion_delta = resumed["champion_delta"]
        start_gen = int(resumed["completed_gens"]) + 1
        print(
            f"[EGGROLL-ABSURD] resume from gen {start_gen} "
            f"(champion={float(resumed['champion_result'].composite or 0):.4f}, "
            f"archive={len(resumed['archive'])} cells)",
            flush=True,
        )
    elif initial_delta is not None:
        champion_delta = _clone_delta(
            {n: t for n, t in initial_delta.items() if is_targeted_module(n)}
        )
        if not champion_delta and initial_delta:
            # Fall back to whatever keys were given (tiny synthetic tests).
            champion_delta = _clone_delta(initial_delta)
    elif shapes is not None:
        champion_delta = {
            str(n): torch.zeros(tuple(int(d) for d in s), dtype=torch.float32)
            for n, s in shapes.items() if is_targeted_module(str(n))
        }
        if not champion_delta:
            champion_delta = {
                str(n): torch.zeros(tuple(int(d) for d in s), dtype=torch.float32)
                for n, s in shapes.items()
            }
    else:
        raise ValueError("pass initial_delta or shapes")
    if not champion_delta:
        raise ValueError("no targeted tensors in initial delta/shapes")

    if evaluate_fn is None:
        if responder_factory is None:
            responder_factory = lambda delta, spec: make_dry_responder()  # noqa: E731
        factory = responder_factory

        def evaluate_fn(delta: Mapping[str, torch.Tensor], spec: MutationSpec) -> EvalResult:  # type: ignore[no-redef]
            return evaluate_candidate(
                factory(delta, spec),
                seed=int(spec.seed),
                reasoning_budget=int(reasoning_budget),
                judge_url=judge_url,
            )

    log_path = out_path / "evolution_log.jsonl" if out_path is not None else None
    if log_path is not None and not resume:
        log_path.write_text("", encoding="utf-8")

    rows: list[dict[str, Any]] = []
    if resume and log_path is not None and log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    def _record(row: dict[str, Any]) -> None:
        rows.append(row)
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if on_log is not None:
            on_log(row)

    if resumed is not None:
        archive = resumed["archive"]
        parent_result = resumed["parent_result"]
        champion_result = resumed["champion_result"]
        if len(archive) == 0:
            archive.consider(
                champion_delta, champion_result,
                MutationSpec(seed=int(seed), sigma_scale=0.0, sign=0.0, kind="parent"),
            )
    else:
        archive = MapElitesArchive()
        parent_spec = MutationSpec(seed=int(seed), sigma_scale=0.0, sign=0.0, kind="parent")
        parent_result = EvalResult.from_any(evaluate_fn(champion_delta, parent_spec))
        champion_result = parent_result
        archive.consider(champion_delta, parent_result, parent_spec)

    n_pairs = pop // 2
    last_completed = start_gen - 1
    for gen in range(start_gen, int(gens) + 1):
        # Stream children: build + evaluate one fp32 delta at a time so a
        # generation never pins pop dense deltas (~0.8GB each) in RAM.
        # Perturbations stay anchored to the generation-start champion.
        gen_base = champion_delta
        gen_sigma, gen_wsp = anneal_schedule_for_gen(
            gen, int(gens),
            sigma_start=float(sigma_start), sigma_end=float(sigma_end),
            wsp_start=float(wsp_start), wsp_end=float(wsp_end),
            schedule=str(sigma_schedule), constant_sigma=float(sigma_scale),
        )
        specs: list[MutationSpec] = []
        for pair_idx in range(n_pairs):
            pair_seed = int(seed) + gen * 100000 + pair_idx * 10007
            for sign in (1.0, -1.0):
                specs.append(MutationSpec(
                    seed=pair_seed, sigma_scale=float(gen_sigma), sign=float(sign),
                    rank=int(rank), kind="antithetic", wsp_weight=float(gen_wsp),
                ))
        if len(archive) >= 2:
            mask = tuple(((g + gen) % 2) == 1 for g in range(NUM_BLOCKS))
            specs.append(MutationSpec(
                seed=int(seed) + gen * 99991, sigma_scale=0.0, sign=0.0,
                rank=int(rank), kind="crossover", block_mask=mask,
                wsp_weight=float(gen_wsp),
            ))

        for child_idx, spec in enumerate(specs):
            if spec.kind == "crossover":
                elite_a, elite_b = archive.best_two()
                child_delta = crossover_block_ties(
                    elite_a.delta, elite_b.delta, spec.block_mask, keep_frac=0.5
                )
            else:
                pert = build_eggroll_delta(
                    gen_base, seed=int(spec.seed), sigma_scale=float(spec.sigma_scale),
                    sign=float(spec.sign), rank=int(rank), wsp_subspace=wsp_subspace,
                    base_norms=base_norms, wsp_weight=float(spec.wsp_weight),
                )
                child_delta = _add_deltas(gen_base, pert)
                del pert
            result = EvalResult.from_any(evaluate_fn(child_delta, spec))
            kill_reasons = _stage_a_kill_reasons(result)
            killed = bool(kill_reasons)
            archived = False
            gate: dict[str, Any] | None = None
            accepted = False
            if not killed:
                archived = archive.consider(child_delta, result, spec)
                gate = wilson_gate_details(
                    result, champion_result, eps=float(eps), margin=float(margin), z=float(z)
                )
                if gate["passed"]:
                    champion_delta = _clone_delta(child_delta)
                    champion_result = result
                    accepted = True
                    if out_path is not None:
                        export_peft_lora(champion_delta, out_path / "best_eggroll_lora")
            row = {
                "gen": gen,
                "child": child_idx,
                "kind": spec.kind,
                "seed": int(spec.seed),
                "sigma_scale": float(spec.sigma_scale),
                "wsp_weight": round(float(spec.wsp_weight), 4),
                "sign": float(spec.sign),
                "rank": int(spec.rank),
                "block_mask": list(spec.block_mask) if spec.block_mask else None,
                "composite": round(float(result.composite or 0.0), 6),
                "axis_scores": result.to_dict()["axis_scores"],
                "lazy_rate": round(float(result.lazy_rate), 6),
                "mean_think_chars": round(float(result.mean_think_chars), 3),
                "delegate_rate": round(float(result.delegate_rate), 6),
                "role_work_count": int(result.role_work_count),
                "best_niche": result.best_niche,
                "think_bin": result.think_bin,
                "esc_bin": result.esc_bin,
                "archive_key": "|".join(result.archive_key),
                "archived": bool(archived),
                "stage_a_killed": killed,
                "stage_a_reasons": kill_reasons,
                "gate_passed": bool(gate["passed"]) if gate else False,
                "gate_reasons": gate["reasons"] if gate else kill_reasons,
                "accepted_champion": bool(accepted),
                "champion_composite": round(float(champion_result.composite or 0.0), 6),
            }
            _record(row)
            del child_delta
            gc.collect()
        print(
            f"[EGGROLL-ABSURD {gen:02d}/{gens}] champion={float(champion_result.composite or 0):.4f} "
            f"sigma={gen_sigma:.3f} wsp={gen_wsp:.2f} "
            f"archive={len(archive)} cells",
            flush=True,
        )
        last_completed = gen
        if out_path is not None:
            # Per-generation checkpoint (state.json + best_eggroll_lora/ +
            # archive elite LoRAs): a timeout/restart kill must not lose
            # the champion; --resume continues from here.
            _save_checkpoint(
                out_path, completed_gens=gen, gens=int(gens), pop=int(pop),
                seed=int(seed), champion_delta=champion_delta,
                champion_result=champion_result, parent_result=parent_result,
                archive=archive, eps=float(eps), margin=float(margin),
                z=float(z), rank=int(rank), sigma_scale=float(sigma_scale),
                sigma_schedule=str(sigma_schedule), sigma_start=float(sigma_start),
                sigma_end=float(sigma_end), wsp_start=float(wsp_start),
                wsp_end=float(wsp_end),
            )

    best_dir: Optional[Path] = None
    if out_path is not None:
        _save_checkpoint(
            out_path, completed_gens=int(last_completed), gens=int(gens), pop=int(pop),
            seed=int(seed), champion_delta=champion_delta,
            champion_result=champion_result, parent_result=parent_result,
            archive=archive, eps=float(eps), margin=float(margin),
            z=float(z), rank=int(rank), sigma_scale=float(sigma_scale),
            sigma_schedule=str(sigma_schedule), sigma_start=float(sigma_start),
            sigma_end=float(sigma_end), wsp_start=float(wsp_start),
            wsp_end=float(wsp_end),
        )
        best_dir = out_path / "best_eggroll_lora"
        _write_summary(
            out_path / "summary.md",
            champion_result=champion_result,
            parent_result=parent_result,
            archive=archive,
            rows=rows,
            gens=int(gens),
            pop=int(pop),
            sigma_schedule=str(sigma_schedule), sigma_start=float(sigma_start),
            sigma_end=float(sigma_end), wsp_start=float(wsp_start),
            wsp_end=float(wsp_end),
        )
    return {
        "champion_delta": champion_delta,
        "champion_result": champion_result,
        "parent_result": parent_result,
        "archive": archive,
        "log": rows,
        "out_dir": out_path,
        "best_lora_dir": best_dir,
        "resumed": bool(resume),
        "start_gen": int(start_gen),
        "completed_gens": int(last_completed),
    }


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #

DEFAULT_BASE_GGUF = ROOT / "outputs" / "export_base" / "lfm3_base_q8_0.gguf"
DEFAULT_OUT_DIR = ROOT / "outputs" / "eggroll_absurd"


def tiny_targeted_shapes(hidden: int = 16, intermediate: int = 24) -> dict[str, tuple[int, int]]:
    """Small targeted shapes for --dry-run (real shapes differ; logic identical)."""
    shapes: dict[str, tuple[int, int]] = {}
    for layer in FULL_O_PROJ_LAYERS + SLIDING_O_PROJ_LAYERS:
        shapes[f"model.layers.{layer}.self_attn.o_proj"] = (hidden, hidden)
    for layer in W2_LAYERS:
        shapes[f"model.layers.{layer}.feed_forward.w2"] = (hidden, intermediate)
    return shapes


def load_wsp_subspace(path: Path | str) -> Any:
    """Load a wsp_subspace.pt payload (export_wsp_subspace format or raw)."""
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(payload, Mapping) and "modules" in payload:
        return payload["modules"]
    return payload


def shapes_from_model_config(snapshot: str) -> dict[str, tuple[int, int]]:
    """Derive targeted shapes from an LFM3 HF config (o_proj square, w2 down)."""
    from transformers import AutoConfig  # noqa: PLC0415

    config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=True)
    text_cfg = getattr(config, "text_config", config)
    hidden = int(getattr(text_cfg, "hidden_size"))
    intermediate = int(getattr(text_cfg, "intermediate_size"))
    return tiny_targeted_shapes(hidden=hidden, intermediate=intermediate)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-gguf", type=Path, default=DEFAULT_BASE_GGUF,
                        help="merged SFT+DPO T3 orchestrator GGUF (real runs)")
    parser.add_argument("--wsp-subspace", type=Path, default=None,
                        help="wsp_subspace.pt from export_wsp_subspace (optional)")
    parser.add_argument("--init-adapter", type=Path, default=None,
                        help="PEFT adapter defining targeted shapes + initial master delta")
    parser.add_argument("--gens", type=int, default=10)
    parser.add_argument("--pop", type=int, default=6,
                        help="antithetic children per gen (even); +1 crossover once archive has >=2 cells")
    parser.add_argument("--reasoning-budget", type=int, default=220)
    parser.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="CPU-only verification, no server/GPU")
    parser.add_argument("--resume", action="store_true",
                        help="resume from out_dir/state.json checkpoint (champion + archive restored, completed gens skipped)")
    parser.add_argument("--judge-url", type=str, default=None,
                        help="optional OpenAI-compatible judge base URL for Stage-B survivors")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--port", type=int, default=8197)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument("--margin", type=float, default=0.003)
    parser.add_argument("--z", type=float, default=1.645)
    parser.add_argument("--rank", type=int, default=2, help="antithetic perturbation rank")
    parser.add_argument("--sigma-schedule", choices=("cosine", "constant"), default="cosine",
                        help="per-gen sigma/wsp annealing schedule (default cosine)")
    parser.add_argument("--sigma-start", type=float, default=1.4,
                        help="cosine schedule: sigma scale at gen 1 (default 1.4)")
    parser.add_argument("--sigma-end", type=float, default=0.18,
                        help="cosine schedule: sigma scale at the last gen (default 0.18)")
    parser.add_argument("--wsp-start", type=float, default=0.30,
                        help="cosine schedule: WSP energy weight at gen 1 (default 0.30)")
    parser.add_argument("--wsp-end", type=float, default=0.70,
                        help="cosine schedule: WSP energy weight at the last gen (default 0.70)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.pop < 2 or args.pop % 2:
        parser.error("--pop must be even and >= 2")
    if args.gens < 1:
        parser.error("--gens must be >= 1")
    if args.reasoning_budget == -1:
        args.reasoning_budget = 4096  # unrestricted (smoke parity)
    elif args.reasoning_budget < 1:
        parser.error("--reasoning-budget must be >= 1 (or -1 for unrestricted)")

    try:
        check_dev_bank_no_leak(ROOT)
    except AssertionError as exc:
        raise SystemExit(f"dev bank leak check failed: {exc}") from exc

    wsp_subspace = load_wsp_subspace(args.wsp_subspace) if args.wsp_subspace else None
    out_dir = Path(args.out_dir).resolve()

    if args.dry_run:
        shapes = tiny_targeted_shapes()
        result = run_absurd_evolution(
            resume=bool(args.resume), shapes=shapes, gens=args.gens, pop=args.pop, seed=args.seed,
            wsp_subspace=wsp_subspace, out_dir=out_dir, eps=args.eps,
            margin=args.margin, z=args.z, rank=args.rank,
            sigma_schedule=args.sigma_schedule, sigma_start=args.sigma_start,
            sigma_end=args.sigma_end, wsp_start=args.wsp_start, wsp_end=args.wsp_end,
            reasoning_budget=args.reasoning_budget, judge_url=None,
        )
        print(f"[dry-run] champion={float(result['champion_result'].composite or 0):.4f} "
              f"best={result['best_lora_dir']}", flush=True)
        return

    if not Path(args.base_gguf).is_file():
        parser.error(f"--base-gguf not found: {args.base_gguf} (or use --dry-run)")

    from src import hw_guard  # noqa: PLC0415

    # Only our own port must be free: a persistent judge server on another
    # port (e.g. Inkling-2-Mini on 8179) may legitimately coexist.
    import socket as _socket

    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as _probe:
        _probe.settimeout(0.5)
        if _probe.connect_ex(("127.0.0.1", int(args.port))) == 0:
            raise SystemExit(f"port {args.port} already in use; close it first (nothing was touched)")
    hw_guard.enforce_hw_safety("eggroll_absurd:pre")

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    if args.resume:
        # Champion/archive come from out_dir/state.json inside run_absurd_evolution.
        initial_delta = None
        shapes_arg = None
    elif args.init_adapter is not None:
        initial_delta = delta_from_peft_adapter(args.init_adapter)
        shapes_arg = None
    else:
        initial_delta = None
        shapes_arg = shapes_from_model_config(snapshot)

    # Real base-weight norms: a zero master delta would otherwise fall back
    # to norm=1.0 in _coerce_base, shrinking perturbations 10-30x so they
    # never change outputs.
    base_norms: dict[str, float] = {}
    for shard in sorted(Path(snapshot).glob("*.safetensors")):
        tensors = load_file(str(shard))
        for key, tensor in tensors.items():
            name = key.removesuffix(".weight")
            if is_targeted_module(name):
                base_norms[name] = float(tensor.detach().to(torch.float32).norm().item())
        del tensors
    print(f"base_norms computed for {len(base_norms)} targeted modules", flush=True)
    gc.collect()

    from scripts.evolve_layerwise_merge import LlamaServer  # noqa: PLC0415
    from scripts.train_eggroll_llamacpp import save_peft_and_convert_gguf  # noqa: PLC0415

    work_dir = out_dir / "_tmp_loras"
    work_dir.mkdir(parents=True, exist_ok=True)
    server = LlamaServer(
        Path(args.base_gguf).resolve(), int(args.port), int(args.ctx),
        ROOT / "logs" / "eggroll_absurd_server.log",
    )
    counter = {"n": 0}

    def evaluate_delta(delta: Mapping[str, torch.Tensor], spec: MutationSpec) -> EvalResult:
        counter["n"] += 1
        tag = f"c{counter['n']}_{spec.kind}_{int(spec.seed)}"
        state, config = delta_to_lora_state(delta, rank=8)
        gguf_path: Optional[Path] = None
        try:
            gguf_path = save_peft_and_convert_gguf(state, config, snapshot, work_dir, tag)
            server.start([gguf_path])
            server.set_scales([1.0])
            hw_guard.enforce_hw_safety(f"eggroll_absurd:{tag}", max_ram_pct=95.0, min_free_ram_gb=0.8)
            responder = make_llama_responder(
                server.url, max_tokens=max(1024, int(args.reasoning_budget))
            )
            return evaluate_candidate(
                responder, seed=int(spec.seed),
                reasoning_budget=int(args.reasoning_budget), judge_url=args.judge_url,
            )
        finally:
            server.stop()
            shutil.rmtree(work_dir / f"peft_{tag}", ignore_errors=True)
            # Delete the converted LoRA GGUF immediately (not just the PEFT
            # dir) so _tmp_loras stays near-empty during the whole run.
            if gguf_path is not None:
                gguf_path.unlink(missing_ok=True)
            for stale in work_dir.glob(f"*{tag}*"):
                stale.unlink(missing_ok=True)
            gc.collect()

    try:
        result = run_absurd_evolution(
            resume=bool(args.resume),
            evaluate_fn=evaluate_delta,
            initial_delta=initial_delta, shapes=shapes_arg,
            gens=args.gens, pop=args.pop, seed=args.seed, wsp_subspace=wsp_subspace,
            out_dir=out_dir, eps=args.eps, margin=args.margin, z=args.z,
            rank=args.rank, reasoning_budget=args.reasoning_budget,
            base_norms=base_norms,
            sigma_schedule=args.sigma_schedule, sigma_start=args.sigma_start,
            sigma_end=args.sigma_end, wsp_start=args.wsp_start, wsp_end=args.wsp_end,
        )
        print(f"RESULT: champion={float(result['champion_result'].composite or 0):.6f} "
              f"best={result['best_lora_dir']}", flush=True)
    finally:
        server.stop()
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"llama_server_count={hw_guard.count_llama_servers()}", flush=True)


if __name__ == "__main__":
    main()
