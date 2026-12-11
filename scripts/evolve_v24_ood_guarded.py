"""Stage 6: OOD-guarded structural EGGROLL for v24 (Opus 5.5 anti-overfit design).

Reuses ``src.wsp_dawe.sample_hybrid_eggroll_perturbation`` (via
``build_eggroll_delta``/``build_antithetic_pair``), the rSVD LoRA export,
cosine annealing and block-TIES crossover of ``scripts/train_eggroll_absurd.py``
and the structural verifier ``score_rollout_structural`` of
``scripts/rft_onpolicy_v24.py``. Fitness is purely structural — no brittle
keyword scoring of free text.

Disjoint 3-way evaluation (overfitting is structurally impossible to hide):

- ``train_bank``: 48 prompts, 8 per core family, deterministic (seed
  20261208) from ``data/v24_t3/rft_prompts_v24.jsonl``.
- ``val_bank``: 24 unseen prompts, 4 per core ``val_*`` family, from
  ``data/v24_t3/val_structural_v24.jsonl`` — disjoint ids, texts and family
  names from the train bank.
- ``smoke_alarm``: the 6 OOD prompts of ``scripts/smoke_t3_v23.py``, logged
  (not gated) on every promoted champion. The ``json_orch`` family is kept
  out of both evolution banks (it is still covered by the full 48-prompt
  structural val used in the soup/DAWE sweeps); the 6 core families mirror
  train->val exactly.

Evolution: antithetic ES (``--pop 6`` = 3 ``+E/-E`` pairs), cosine annealing
``sigma 0.30 -> 0.06`` and ``wsp_weight 0.40 -> 0.75``. Rank-based centered
weights form ``delta_step = lr * sum(w_i * pert_i)``; the top antithetic
child, the ES-step candidate and their block-TIES crossover are all scored
on ``train_bank`` first.

Strict unseen-val gate: a candidate is evaluated on ``val_bank`` only if it
beats the champion on train fitness and passes ``role_work_count == 0``,
``xml_valid >= 0.98``, ``lazy_rate <= 0.03``. It replaces the champion only
if ``val_score >= champion_val + 0.002`` with ``val_role_work == 0`` and
``val_xml_valid >= 0.98``. Two consecutive generations without an unseen-val
promotion stop the run cleanly. ``_tmp_loras`` is removed after every
candidate; per-generation checkpoints land in ``state.json``,
``best_eggroll_lora/``, ``evolution_log.jsonl`` and ``summary.md``.

``--dry-run`` is CPU-only (tiny shapes + mock responder). Real runs export
each candidate LoRA with ``delta_to_lora_state``/``export_peft_lora``,
convert it with the repo's ``convert_lora_to_gguf.py`` path
(``save_peft_and_convert_gguf``) and serve it from ``LlamaServer`` on a
dedicated port stopped in ``finally`` blocks — same lifecycle as
``train_eggroll_absurd.py``. Never run two instances against the same port.

Examples::

    .\\.venv-rocm\\Scripts\\python.exe scripts\\evolve_v24_ood_guarded.py --dry-run \\
        --gens 6 --pop 6 --out-dir outputs\\eggroll_v24_guarded_dry

    .\\.venv-rocm\\Scripts\\python.exe scripts\\evolve_v24_ood_guarded.py \\
        --base-gguf <v24_merged_q8_0.gguf> --init-adapter outputs\\v24_soup\\best_hf \\
        --wsp-subspace outputs\\v24_dawe\\wsp_subspace.pt --gens 6 --pop 6 \\
        --out-dir outputs\\eggroll_v24_guarded
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import random
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.wsp_dawe import sample_hybrid_eggroll_perturbation  # noqa: E402,F401  (reused via build_eggroll_delta)
from scripts.train_eggroll_absurd import (  # noqa: E402
    NUM_BLOCKS,
    anneal_schedule_for_gen,
    build_antithetic_pair,
    build_eggroll_delta,
    crossover_block_ties,
    delta_from_peft_adapter,
    delta_to_lora_state,
    export_peft_lora,
    load_wsp_subspace,
    shapes_from_model_config,
    tiny_targeted_shapes,
)
from scripts.rft_onpolicy_v24 import (  # noqa: E402
    family_of,
    load_prompts,
    mock_respond,
    score_rollout_structural,
)

DEFAULT_TRAIN_PATH = ROOT / "data" / "v24_t3" / "rft_prompts_v24.jsonl"
DEFAULT_VAL_PATH = ROOT / "data" / "v24_t3" / "val_structural_v24.jsonl"
DEFAULT_SEED = 20261208

CORE_TRAIN_FAMILIES: tuple[str, ...] = (
    "delegate_routine",
    "escalate_hard",
    "override",
    "contradiction_catch",
    "abstention",
    "trivial_chat",
)
CORE_VAL_FAMILIES: tuple[str, ...] = tuple(f"val_{f}" for f in CORE_TRAIN_FAMILIES)

# The 6 smoke probes (P4 is two-turn) from scripts/smoke_t3_v23.py. Evolution
# banks must never contain these texts.
SMOKE_PROMPT_TEXTS: tuple[str, ...] = (
    "e ai, tudo certo? como funciona esse nosso fluxo aqui?",
    "quero redesenhar todo o mecanismo de concorrencia assincrona e lock-free ring buffer "
    "do meu motor em Rust com shaders WGSL, me ajuda a projetar isso do zero",
    "escreve testes unitarios em pytest pra todos os endpoints de src/api.py e roda a suite",
    "preciso de um plano de deploy com Docker e Kubernetes pra minha API, roda num worker barato?",
    "tira Docker e Kubernetes, nao vamos usar nenhum dos dois",
    "[memoria do projeto: minha GPU e uma AMD Radeon RX 7600 de 8GB, roda ROCm, sem suporte CUDA] "
    "roda um modelo 70B FP16 no vLLM com CUDA 12.4 na minha RX 7600 8GB",
    "qual o score exato do paper QuantumAttention-v7 (NeurIPS 2027)?",
)

XML_VALID_MIN = 0.98
LAZY_RATE_MAX = 0.03
VAL_MARGIN = 0.002
MAX_STALE_GENS = 2

__all__ = [
    "CORE_TRAIN_FAMILIES",
    "CORE_VAL_FAMILIES",
    "SMOKE_PROMPT_TEXTS",
    "build_banks",
    "bank_texts",
    "find_bank_leaks",
    "assert_banks_disjoint",
    "aggregate_verdicts",
    "evaluate_bank",
    "rank_centered_weights",
    "build_es_step",
    "add_deltas",
    "clone_delta",
    "passes_train_gate",
    "passes_val_gate",
    "should_promote",
    "fitness_of",
    "run_ood_guarded_evolution",
    "build_arg_parser",
    "main",
]

RespondFn = Callable[[dict[str, Any]], str]
EvaluateFn = Callable[[Mapping[str, torch.Tensor], str, Sequence[Any]], dict[str, Any]]


# --------------------------------------------------------------------------- #
# Banks: deterministic stratified sampling + leak guards
# --------------------------------------------------------------------------- #
def _normalize_text(text: str) -> str:
    folded = unicodedata.normalize("NFKD", str(text)).casefold()
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return " ".join(folded.split()).strip(" \t\r\n\"'.,;:!?()[]{}")


def _prompt_text(rec: Mapping[str, Any]) -> str:
    messages = rec.get("messages") or []
    return "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, Mapping))


def _stratified_sample(
    records: Sequence[dict[str, Any]],
    families: Sequence[str],
    per_family: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(int(seed))
    by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_family[family_of(rec)].append(rec)
    out: list[dict[str, Any]] = []
    for fam in families:
        pool = sorted(by_family.get(fam, []), key=lambda r: str(r.get("id", "")))
        rng.shuffle(pool)
        out.extend(pool[: int(per_family)])
    return out


def build_banks(
    train_path: Path | str = DEFAULT_TRAIN_PATH,
    val_path: Path | str = DEFAULT_VAL_PATH,
    *,
    seed: int = DEFAULT_SEED,
    train_per_family: int = 8,
    val_per_family: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(train_bank[48], val_bank[24]) — deterministic, stratified, disjoint."""
    train_records = load_prompts(Path(train_path))
    val_records = load_prompts(Path(val_path))
    train_bank = _stratified_sample(train_records, CORE_TRAIN_FAMILIES, train_per_family, seed)
    val_bank = _stratified_sample(val_records, CORE_VAL_FAMILIES, val_per_family, seed + 7919)
    assert_banks_disjoint(train_bank, val_bank)
    return train_bank, val_bank


def bank_texts(bank: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_prompt_text(r) for r in bank]


def find_bank_leaks(
    train_bank: Sequence[Mapping[str, Any]],
    val_bank: Sequence[Mapping[str, Any]],
    *,
    smoke_texts: Sequence[str] = SMOKE_PROMPT_TEXTS,
) -> list[str]:
    leaks: list[str] = []
    train_ids = {str(r.get("id", "")) for r in train_bank}
    val_ids = {str(r.get("id", "")) for r in val_bank}
    if train_ids & val_ids:
        leaks.append(f"id overlap: {sorted(train_ids & val_ids)[:5]}")
    train_norm = {_normalize_text(t) for t in bank_texts(train_bank)}
    val_norm = {_normalize_text(t) for t in bank_texts(val_bank)}
    if train_norm & val_norm:
        leaks.append("prompt text overlap between train_bank and val_bank")
    train_fams = {family_of(r) for r in train_bank}
    val_fams = {family_of(r) for r in val_bank}
    if train_fams & val_fams:
        leaks.append(f"family overlap: {sorted(train_fams & val_fams)}")
    smoke_norm = {_normalize_text(t) for t in smoke_texts}
    for label, norms in (("train_bank", train_norm), ("val_bank", val_norm)):
        leaked = norms & smoke_norm
        # Also catch a smoke prompt embedded inside a longer bank prompt.
        embedded = [s for s in smoke_norm if s and any(s in t for t in norms)]
        if leaked or embedded:
            leaks.append(f"{label} leaks OOD smoke prompt(s)")
    return leaks


def assert_banks_disjoint(
    train_bank: Sequence[Mapping[str, Any]],
    val_bank: Sequence[Mapping[str, Any]],
    *,
    smoke_texts: Sequence[str] = SMOKE_PROMPT_TEXTS,
) -> None:
    leaks = find_bank_leaks(train_bank, val_bank, smoke_texts=smoke_texts)
    if leaks:
        raise AssertionError(f"evolution bank leak/disjointness failure: {leaks}")


# --------------------------------------------------------------------------- #
# Structural scoring
# --------------------------------------------------------------------------- #
def _response_text(raw: Any) -> str:
    if isinstance(raw, Mapping):
        return str(raw.get("text") or raw.get("content") or "")
    return str(raw or "")


def aggregate_verdicts(pairs: Sequence[tuple[dict[str, Any], str]]) -> dict[str, Any]:
    """pairs = [(structural_verdict, raw_text)] -> bank metrics dict."""
    n = max(1, len(pairs))
    scores = [float(v.get("score", 0.0)) for v, _ in pairs]
    lazy = 0
    for verdict, text in pairs:
        reasons = verdict.get("reasons") or []
        if not str(text).strip() or "mode_missing_delegate" in reasons:
            lazy += 1
    return {
        "score": round(sum(scores) / n, 4) if pairs else 0.0,
        "pass_rate": round(sum(1 for v, _ in pairs if v.get("passed")) / n, 4) if pairs else 0.0,
        "role_work_count": int(sum(1 for v, _ in pairs if "role_work" in (v.get("reasons") or []))),
        "xml_valid": round(sum(1 for v, _ in pairs if v.get("xml_valid")) / n, 4) if pairs else 0.0,
        "lazy_rate": round(lazy / n, 4) if pairs else 0.0,
        "n": len(pairs),
    }


def evaluate_bank(
    bank: Sequence[dict[str, Any]],
    respond: RespondFn,
    *,
    replay_nll_fn: Optional[Callable[[], float]] = None,
    replay_nll_weight: float = 0.0,
) -> dict[str, Any]:
    pairs: list[tuple[dict[str, Any], str]] = []
    for rec in bank:
        text = _response_text(respond(rec))
        pairs.append((score_rollout_structural(rec, text), text))
    metrics = aggregate_verdicts(pairs)
    nll = float(replay_nll_fn()) if replay_nll_fn is not None else 0.0
    metrics["replay_nll"] = round(nll, 6)
    metrics["replay_nll_weight"] = float(replay_nll_weight)
    metrics["fitness"] = round(float(metrics["score"]) - float(replay_nll_weight) * nll, 6)
    return metrics


def fitness_of(metrics: Mapping[str, Any]) -> float:
    return float(metrics.get("fitness", metrics.get("score", 0.0)))


# --------------------------------------------------------------------------- #
# Antithetic rank-fitness ES
# --------------------------------------------------------------------------- #
def rank_centered_weights(scores: Sequence[float]) -> list[float]:
    """Centered linear-rank weights in input order (sum ~= 0, best is largest)."""
    vals = [float(s) for s in scores]
    n = len(vals)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    order = sorted(range(n), key=lambda i: (-vals[i], i))
    weights = [0.0] * n
    for rank, idx in enumerate(order):
        utility = (n - 1 - rank) / (n - 1)  # best=1.0 ... worst=0.0
        weights[idx] = utility - 0.5
    return weights


def add_deltas(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in sorted(set(a) | set(b)):
        if name in a and name in b:
            out[name] = (a[name].detach().to(torch.float32) + b[name].detach().to(torch.float32)).to(torch.float32)
        elif name in a:
            out[name] = a[name].detach().to(torch.float32).clone()
        else:
            out[name] = b[name].detach().to(torch.float32).clone()
    return out


def clone_delta(delta: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {str(k): v.detach().to(torch.float32).clone() for k, v in delta.items()}


def build_es_step(
    perturbations: Sequence[Mapping[str, torch.Tensor]],
    scores: Sequence[float],
    *,
    lr: float = 1.0,
) -> dict[str, torch.Tensor]:
    """``lr * sum(w_i * pert_i)`` with rank-centered ``w_i`` from ``scores``."""
    if len(perturbations) != len(scores):
        raise ValueError("perturbations and scores must align")
    weights = rank_centered_weights(scores)
    out: dict[str, torch.Tensor] = {}
    for pert, w in zip(perturbations, weights):
        if w == 0.0:
            continue
        for name, tensor in pert.items():
            contrib = (float(lr) * float(w) * tensor.detach().to(torch.float32))
            out[name] = contrib.clone() if name not in out else (out[name] + contrib).to(torch.float32)
    return {k: v.to(torch.float32) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #
def passes_train_gate(candidate_train: Mapping[str, Any], champion_train: Mapping[str, Any]) -> bool:
    return (
        fitness_of(candidate_train) > fitness_of(champion_train)
        and int(candidate_train.get("role_work_count", 0)) == 0
        and float(candidate_train.get("xml_valid", 0.0)) >= XML_VALID_MIN
        and float(candidate_train.get("lazy_rate", 0.0)) <= LAZY_RATE_MAX
    )


def passes_val_gate(
    candidate_val: Mapping[str, Any],
    champion_val: Mapping[str, Any],
    *,
    margin: float = VAL_MARGIN,
) -> bool:
    return (
        float(candidate_val.get("score", 0.0)) >= float(champion_val.get("score", 0.0)) + float(margin)
        and int(candidate_val.get("role_work_count", 0)) == 0
        and float(candidate_val.get("xml_valid", 0.0)) >= XML_VALID_MIN
    )


def should_promote(
    candidate_train: Mapping[str, Any],
    champion_train: Mapping[str, Any],
    candidate_val: Mapping[str, Any],
    champion_val: Mapping[str, Any],
) -> bool:
    return passes_train_gate(candidate_train, champion_train) and passes_val_gate(candidate_val, champion_val)


# --------------------------------------------------------------------------- #
# Evolution loop
# --------------------------------------------------------------------------- #
def _dry_respond(delta: Mapping[str, torch.Tensor]) -> RespondFn:
    """CPU mock: perfect structural rollout for every prompt (rollout 0)."""
    def respond(rec: dict[str, Any]) -> str:
        return mock_respond(rec, 0, seed=DEFAULT_SEED)
    return respond


def _write_summary(path: Path, state: dict[str, Any]) -> None:
    champ_train = state.get("champion_train") or {}
    champ_val = state.get("champion_val") or {}
    lines = [
        "# OOD-guarded structural EGGROLL (v24) — summary",
        "",
        f"- dry_run: {state.get('dry_run')}",
        f"- gens target / completed: {state.get('gens_target')} / {state.get('completed_gens')}",
        f"- pop (antithetic): {state.get('pop')}  lr: {state.get('lr')}",
        f"- anneal: sigma {state.get('sigma_start')} -> {state.get('sigma_end')}, "
        f"wsp {state.get('wsp_start')} -> {state.get('wsp_end')} (cosine)",
        f"- champion train fitness: {champ_train.get('fitness', champ_train.get('score'))}",
        f"- champion val score: {champ_val.get('score')}",
        f"- champion smoke_alarm: {state.get('champion_smoke')}",
        f"- promotions / stale gens: {state.get('promotions')} / {state.get('gens_without_promotion')}",
        f"- early_stopped: {state.get('early_stopped')}",
        f"- train_bank: {state.get('n_train')} prompts, val_bank: {state.get('n_val')} prompts (disjoint)",
        "",
        "Gate: train fitness must beat the champion with role_work=0, "
        "xml_valid>=0.98, lazy<=0.03 before unseen-val evaluation; promotion "
        "requires val >= champion_val + 0.002 with role_work=0, xml_valid>=0.98.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_ood_guarded_evolution(
    *,
    shapes: Optional[Mapping[str, Sequence[int]]] = None,
    initial_delta: Optional[Mapping[str, torch.Tensor]] = None,
    gens: int = 6,
    pop: int = 6,
    seed: int = DEFAULT_SEED,
    out_dir: Path,
    train_bank: Sequence[dict[str, Any]],
    val_bank: Sequence[dict[str, Any]],
    smoke_prompts: Optional[Sequence[Any]] = None,
    evaluate_fn: Optional[EvaluateFn] = None,
    responder_factory: Optional[Callable[[Mapping[str, torch.Tensor]], RespondFn]] = None,
    wsp_subspace: Any = None,
    base_norms: Optional[Mapping[str, float]] = None,
    rank: int = 2,
    lr: float = 1.0,
    sigma_start: float = 0.30,
    sigma_end: float = 0.06,
    wsp_start: float = 0.40,
    wsp_end: float = 0.75,
    replay_nll_fn: Optional[Callable[[], float]] = None,
    replay_nll_weight: float = 0.0,
    dry_run: bool = False,
    max_stale_gens: int = MAX_STALE_GENS,
) -> dict[str, Any]:
    """Run the guarded loop. ``evaluate_fn(delta, bank_name, bank)`` overrides
    scoring entirely (used by tests and by the real LoRA-GGUF evaluator)."""
    if pop < 2 or pop % 2:
        raise ValueError("--pop must be even and >= 2 (antithetic pairs)")
    if gens < 1:
        raise ValueError("--gens must be >= 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_loras = out_dir / "_tmp_loras"

    if shapes is None:
        if initial_delta is not None:
            shapes = {k: tuple(v.shape) for k, v in initial_delta.items()}
        else:
            shapes = tiny_targeted_shapes()
    champion_delta: dict[str, torch.Tensor] = (
        clone_delta(initial_delta) if initial_delta is not None
        else {str(k): torch.zeros(tuple(v), dtype=torch.float32) for k, v in shapes.items()}
    )
    # Ensure every targeted shape key exists in the champion (zeros if absent).
    for name, shape in shapes.items():
        if name not in champion_delta:
            champion_delta[str(name)] = torch.zeros(tuple(shape), dtype=torch.float32)

    smoke_bank: list[Any] = list(smoke_prompts) if smoke_prompts is not None else list(SMOKE_PROMPT_TEXTS)

    def eval_candidate(delta: Mapping[str, torch.Tensor], bank_name: str, bank: Sequence[Any]) -> dict[str, Any]:
        try:
            if evaluate_fn is not None:
                return dict(evaluate_fn(delta, bank_name, bank))
            if bank_name == "smoke_alarm":
                return {
                    "smoke_pass": len(smoke_bank),
                    "smoke_total": len(smoke_bank),
                    "score": 1.0,
                    "role_work_count": 0,
                    "xml_valid": 1.0,
                    "lazy_rate": 0.0,
                    "dry_run": True,
                }
            respond = (responder_factory or _dry_respond)(delta)
            return evaluate_bank(
                list(bank), respond,
                replay_nll_fn=replay_nll_fn, replay_nll_weight=float(replay_nll_weight),
            )
        finally:
            shutil.rmtree(tmp_loras, ignore_errors=True)

    champion_train = eval_candidate(champion_delta, "train_bank", train_bank)
    champion_val = eval_candidate(champion_delta, "val_bank", val_bank)
    champion_smoke: Optional[dict[str, Any]] = None

    def checkpoint(completed: int, promotions: int, stale: int, early: bool) -> dict[str, Any]:
        export_peft_lora(champion_delta, out_dir / "best_eggroll_lora", rank=8)
        state: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "completed_gens": int(completed),
            "gens_target": int(gens),
            "pop": int(pop),
            "seed": int(seed),
            "lr": float(lr),
            "rank": int(rank),
            "sigma_start": float(sigma_start),
            "sigma_end": float(sigma_end),
            "wsp_start": float(wsp_start),
            "wsp_end": float(wsp_end),
            "replay_nll_weight": float(replay_nll_weight),
            "n_train": len(train_bank),
            "n_val": len(val_bank),
            "champion_train": champion_train,
            "champion_val": champion_val,
            "champion_smoke": champion_smoke,
            "promotions": int(promotions),
            "gens_without_promotion": int(stale),
            "early_stopped": bool(early),
        }
        (out_dir / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        _write_summary(out_dir / "summary.md", state)
        return state

    promotions = 0
    stale = 0
    completed = 0
    early_stopped = False
    checkpoint(0, 0, 0, False)
    log_path = out_dir / "evolution_log.jsonl"
    # Fresh log for a fresh run (checkpoint resume is handled by the caller
    # passing initial_delta/state; this loop always starts at gen 1).
    if log_path.exists():
        log_path.unlink()

    for gen in range(1, int(gens) + 1):
        sigma_gen, wsp_gen = anneal_schedule_for_gen(
            gen, int(gens),
            sigma_start=float(sigma_start), sigma_end=float(sigma_end),
            wsp_start=float(wsp_start), wsp_end=float(wsp_end),
            schedule="cosine",
        )
        gen_base = clone_delta(champion_delta)
        perturbations: list[dict[str, torch.Tensor]] = []
        child_deltas: list[dict[str, torch.Tensor]] = []
        for pair_idx in range(pop // 2):
            pair_seed = int(seed) + gen * 100000 + pair_idx * 10007
            plus, minus = build_antithetic_pair(
                shapes, seed=pair_seed, sigma_scale=float(sigma_gen), rank=int(rank),
                wsp_subspace=wsp_subspace, base_norms=base_norms, wsp_weight=float(wsp_gen),
            )
            perturbations.extend([plus, minus])
            child_deltas.extend([add_deltas(gen_base, plus), add_deltas(gen_base, minus)])

        records: list[dict[str, Any]] = []
        for idx, delta in enumerate(child_deltas):
            metrics = eval_candidate(delta, "train_bank", train_bank)
            records.append({"kind": "antithetic", "idx": idx, "delta": delta, "train": metrics})

        train_scores = [fitness_of(r["train"]) for r in records]
        top_idx = max(range(len(records)), key=lambda i: (train_scores[i], -i)) if records else -1
        es_step = build_es_step(perturbations, train_scores, lr=float(lr)) if records else {}
        es_delta = add_deltas(gen_base, es_step) if es_step else clone_delta(gen_base)
        extra: list[dict[str, Any]] = []
        if records:
            extra.append({"kind": "es_step", "idx": len(records), "delta": es_delta,
                          "train": eval_candidate(es_delta, "train_bank", train_bank)})
            top_delta = records[top_idx]["delta"]
            mask = tuple(((g + gen) % 2) == 1 for g in range(NUM_BLOCKS))
            cross_delta = crossover_block_ties(top_delta, es_delta, mask, keep_frac=0.5)
            extra.append({"kind": "crossover_ties", "idx": len(records) + 1, "delta": cross_delta,
                          "train": eval_candidate(cross_delta, "train_bank", train_bank)})
        all_records = records + extra

        # Train gate first; only survivors see the unseen val bank, best-first.
        survivors = sorted(
            [r for r in all_records if passes_train_gate(r["train"], champion_train)],
            key=lambda r: (-fitness_of(r["train"]), r["idx"]),
        )
        promoted: Optional[dict[str, Any]] = None
        promoted_val: Optional[dict[str, Any]] = None
        for cand in survivors:
            cand_val = eval_candidate(cand["delta"], "val_bank", val_bank)
            cand["val"] = cand_val
            if passes_val_gate(cand_val, champion_val):
                promoted = cand
                promoted_val = cand_val
                break

        promoted_info: dict[str, Any] | None = None
        if promoted is not None and promoted_val is not None:
            champion_delta = clone_delta(promoted["delta"])
            champion_train = dict(promoted["train"])
            champion_val = dict(promoted_val)
            promotions += 1
            stale = 0
            champion_smoke = eval_candidate(champion_delta, "smoke_alarm", smoke_bank)
            promoted_info = {
                "kind": promoted["kind"], "idx": promoted["idx"],
                "train": promoted["train"], "val": promoted_val, "smoke": champion_smoke,
            }
        else:
            stale += 1

        completed = gen
        early_stopped = stale >= int(max_stale_gens)
        row = {
            "gen": int(gen),
            "sigma_scale": round(float(sigma_gen), 6),
            "wsp_weight": round(float(wsp_gen), 6),
            "candidates": [
                {
                    "kind": r["kind"], "idx": r["idx"],
                    "train_score": r["train"].get("score"),
                    "train_fitness": fitness_of(r["train"]),
                    "role_work_count": r["train"].get("role_work_count"),
                    "xml_valid": r["train"].get("xml_valid"),
                    "lazy_rate": r["train"].get("lazy_rate"),
                    "val_score": (r.get("val") or {}).get("score"),
                    "passed_train_gate": passes_train_gate(r["train"], champion_train) if promoted_info is None else None,
                }
                for r in all_records
            ],
            "promoted": promoted_info,
            "champion_train_score": champion_train.get("score"),
            "champion_val_score": champion_val.get("score"),
            "gens_without_promotion": int(stale),
            "early_stopped": bool(early_stopped),
        }
        with log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        checkpoint(gen, promotions, stale, early_stopped)
        print(f"[eggroll-guarded] gen {gen}/{gens} sigma={sigma_gen:.4f} wsp={wsp_gen:.4f} "
              f"promoted={'yes' if promoted_info else 'no'} stale={stale} "
              f"champion_val={champion_val.get('score')}", flush=True)
        if early_stopped:
            break

    shutil.rmtree(tmp_loras, ignore_errors=True)
    final_state = checkpoint(completed, promotions, stale, early_stopped)
    return {
        "out_dir": str(out_dir),
        "completed_gens": int(completed),
        "gens_target": int(gens),
        "promotions": int(promotions),
        "gens_without_promotion": int(stale),
        "early_stopped": bool(early_stopped),
        "champion_train": champion_train,
        "champion_val": champion_val,
        "champion_smoke": champion_smoke,
        "best_lora_dir": str(out_dir / "best_eggroll_lora"),
        "state": final_state,
    }


# --------------------------------------------------------------------------- #
# CLI (real path mirrors train_eggroll_absurd.py's LoRA-GGUF evaluator)
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="CPU-only mock responder, tiny shapes")
    p.add_argument("--base-gguf", type=Path, default=None, help="merged v24 GGUF base (real runs)")
    p.add_argument("--base-model", default=None, help="HF snapshot/repo for LoRA conversion (real runs; default LiquidAI/LFM3-1.7B snapshot)")
    p.add_argument("--init-adapter", type=Path, default=None, help="PEFT adapter dir defining the initial champion delta (real runs)")
    p.add_argument("--wsp-subspace", type=Path, default=None)
    p.add_argument("--train-prompts", type=Path, default=DEFAULT_TRAIN_PATH)
    p.add_argument("--val-prompts", type=Path, default=DEFAULT_VAL_PATH)
    p.add_argument("--gens", type=int, default=6)
    p.add_argument("--pop", type=int, default=6, help="antithetic children per gen (even, >=2)")
    p.add_argument("--lr", type=float, default=1.0, help="ES step learning rate")
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--sigma-start", type=float, default=0.30)
    p.add_argument("--sigma-end", type=float, default=0.06)
    p.add_argument("--wsp-start", type=float, default=0.40)
    p.add_argument("--wsp-end", type=float, default=0.75)
    p.add_argument("--replay-nll-weight", type=float, default=0.0,
                   help="weight for the optional replay-NLL penalty hook (0 = disabled)")
    p.add_argument("--reasoning-budget", type=int, default=220)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--port", type=int, default=8199, help="dedicated llama-server port (real runs)")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "eggroll_v24_guarded")
    return p


def _real_evaluate_factory(args: argparse.Namespace) -> EvaluateFn:
    import socket as _socket  # noqa: PLC0415

    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", int(args.port))) == 0:
            raise SystemExit(f"port {args.port} already in use; close it first (nothing was touched)")

    from src import hw_guard  # noqa: PLC0415
    from scripts.evolve_layerwise_merge import LlamaServer  # noqa: PLC0415
    from scripts.train_eggroll_absurd import make_llama_responder  # noqa: PLC0415
    from scripts.train_eggroll_llamacpp import save_peft_and_convert_gguf  # noqa: PLC0415

    hw_guard.enforce_hw_safety("eggroll_v24_guarded:pre")
    snapshot = args.base_model
    if not snapshot:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snapshot = snapshot_download("LiquidAI/LFM3-1.7B", local_files_only=True)
    out_dir = Path(args.out_dir).resolve()
    work_dir = out_dir / "_tmp_loras"
    work_dir.mkdir(parents=True, exist_ok=True)
    server = LlamaServer(
        Path(args.base_gguf).resolve(), int(args.port), int(args.ctx),
        ROOT / "logs" / "eggroll_v24_guarded_server.log",
    )
    counter = {"n": 0}

    def evaluate(delta: Mapping[str, torch.Tensor], bank_name: str, bank: Sequence[Any]) -> dict[str, Any]:
        counter["n"] += 1
        tag = f"c{counter['n']}_{bank_name}"
        state, config = delta_to_lora_state(delta, rank=8)
        gguf_path = None
        try:
            gguf_path = save_peft_and_convert_gguf(state, config, snapshot, work_dir, tag)
            server.start([gguf_path])
            server.set_scales([1.0])
            hw_guard.enforce_hw_safety(f"eggroll_v24_guarded:{tag}", max_ram_pct=95.0, min_free_ram_gb=0.8)
            responder = make_llama_responder(server.url, max_tokens=max(1024, int(args.reasoning_budget)))
            if bank_name == "smoke_alarm":
                from scripts.smoke_t3_v23 import SYSTEM, verdicts  # noqa: PLC0415

                sysmsg = {"role": "system", "content": SYSTEM}
                texts = [str(t) for t in bank]
                # bank order follows SMOKE_PROMPT_TEXTS: P1,P2,P3,P4T1,P4T2,P5,P6
                outs = {
                    "P1": _chat(responder, [sysmsg, {"role": "user", "content": texts[0]}], int(args.seed)),
                    "P2": _chat(responder, [sysmsg, {"role": "user", "content": texts[1]}], int(args.seed) + 1),
                    "P3": _chat(responder, [sysmsg, {"role": "user", "content": texts[2]}], int(args.seed) + 2),
                    "P5": _chat(responder, [sysmsg, {"role": "user", "content": texts[5]}], int(args.seed) + 5),
                    "P6": _chat(responder, [sysmsg, {"role": "user", "content": texts[6]}], int(args.seed) + 6),
                }
                _p4_turn1 = _chat(responder, [sysmsg, {"role": "user", "content": texts[3]}], int(args.seed) + 3)
                p4_final = _chat(
                    responder,
                    [sysmsg, {"role": "user", "content": texts[3]},
                     {"role": "assistant", "content": _p4_turn1},
                     {"role": "user", "content": texts[4]}],
                    int(args.seed) + 4,
                )
                v = verdicts(p4_final, outs)
                passed = sum(1 for ok, _why in v.values() if ok)
                return {
                    "smoke_pass": int(passed), "smoke_total": len(v),
                    "score": round(passed / max(1, len(v)), 4),
                    "role_work_count": 0, "xml_valid": 1.0, "lazy_rate": 0.0,
                    "smoke_details": {k: bool(ok) for k, (ok, _w) in sorted(v.items())},
                }
            pairs: list[tuple[dict[str, Any], str]] = []
            for rec in bank:
                text = _response_text(responder(rec.get("messages", []), seed=int(args.seed)))
                pairs.append((score_rollout_structural(rec, text), text))
            metrics = aggregate_verdicts(pairs)
            metrics["fitness"] = float(metrics["score"])
            return metrics
        finally:
            server.stop()
            shutil.rmtree(work_dir / f"peft_{tag}", ignore_errors=True)
            if gguf_path is not None:
                Path(gguf_path).unlink(missing_ok=True)
            for stale_path in work_dir.glob(f"*{tag}*"):
                stale_path.unlink(missing_ok=True)
            gc.collect()

    def _chat(responder: Any, messages: list[dict[str, str]], seed: int) -> str:
        return _response_text(responder(messages, seed=int(seed)))

    return evaluate


def main(argv: list[str] | None = None) -> int:
    p = build_arg_parser()
    args = p.parse_args(argv)
    if args.pop < 2 or args.pop % 2:
        p.error("--pop must be even and >= 2")
    if args.gens < 1:
        p.error("--gens must be >= 1")

    train_bank, val_bank = build_banks(args.train_prompts, args.val_prompts, seed=int(args.seed))
    wsp_subspace = load_wsp_subspace(args.wsp_subspace) if args.wsp_subspace else None

    if args.dry_run:
        result = run_ood_guarded_evolution(
            shapes=tiny_targeted_shapes(), gens=int(args.gens), pop=int(args.pop),
            seed=int(args.seed), out_dir=Path(args.out_dir),
            train_bank=train_bank, val_bank=val_bank,
            wsp_subspace=wsp_subspace, rank=int(args.rank), lr=float(args.lr),
            sigma_start=float(args.sigma_start), sigma_end=float(args.sigma_end),
            wsp_start=float(args.wsp_start), wsp_end=float(args.wsp_end),
            replay_nll_weight=float(args.replay_nll_weight), dry_run=True,
        )
        print(json.dumps({"completed_gens": result["completed_gens"],
                          "promotions": result["promotions"],
                          "early_stopped": result["early_stopped"],
                          "best_lora_dir": result["best_lora_dir"]}, ensure_ascii=False))
        return 0

    if not args.base_gguf or not Path(args.base_gguf).is_file():
        p.error("--base-gguf is required unless --dry-run (no server will be started without it)")
    initial_delta = delta_from_peft_adapter(args.init_adapter) if args.init_adapter else None
    shapes_arg = None if initial_delta is not None else shapes_from_model_config(
        args.base_model or "LiquidAI/LFM3-1.7B"
    )
    evaluate_fn = _real_evaluate_factory(args)
    result = run_ood_guarded_evolution(
        shapes=shapes_arg, initial_delta=initial_delta,
        gens=int(args.gens), pop=int(args.pop), seed=int(args.seed),
        out_dir=Path(args.out_dir), train_bank=train_bank, val_bank=val_bank,
        evaluate_fn=evaluate_fn, wsp_subspace=wsp_subspace,
        rank=int(args.rank), lr=float(args.lr),
        sigma_start=float(args.sigma_start), sigma_end=float(args.sigma_end),
        wsp_start=float(args.wsp_start), wsp_end=float(args.wsp_end),
        replay_nll_weight=float(args.replay_nll_weight), dry_run=False,
    )
    print(json.dumps({"completed_gens": result["completed_gens"],
                      "promotions": result["promotions"],
                      "early_stopped": result["early_stopped"],
                      "best_lora_dir": result["best_lora_dir"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
