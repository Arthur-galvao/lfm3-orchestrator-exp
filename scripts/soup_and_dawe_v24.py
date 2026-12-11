"""Stage 6: LoRA model-soup sweep + multi-alpha DAWE plateau selector (v24).

Real runs (after v24 SFT + On-Policy RFT + RPO-DPO complete on the RX 7600):

    # Soup: W = W_base + alpha*Delta_A + (1-alpha)*Delta_B, alpha in {0.3,0.5,0.7,1.0}
    .\\.venv-rocm\\Scripts\\python.exe scripts\\soup_and_dawe_v24.py --mode soup \\
        --base-model LiquidAI/LFM3-1.7B --adapter-a <v24_rpo_final> \\
        --adapter-b outputs\\sft_exec_v21\\final --alphas 0.3 0.5 0.7 1.0 \\
        --out-dir outputs\\v24_soup

    # DAWE plateau sweep on the winning soup HF dir (alpha=0 baseline included)
    .\\.venv-rocm\\Scripts\\python.exe scripts\\soup_and_dawe_v24.py --mode dawe-sweep \\
        --base-hf outputs\\v24_soup\\best_hf --alphas 0.25 0.40 0.50 0.65 \\
        --out-dir outputs\\v24_dawe

Both modes convert every candidate to Q8_0 GGUF with the repo's exact
``convert_hf_to_gguf.py`` invocation (see ``run_wsp_dawe_lfm3.py``:
``[sys.executable, script, hf_dir, --outfile, gguf, --outtype, q8_0]``),
evaluate it on ``data/v24_t3/val_structural_v24.jsonl`` (48 unseen prompts,
``score_rollout_structural``) plus the 6 OOD prompts of
``scripts/smoke_t3_v23.py``, then delete the temporary BF16 HF dir
immediately. Only the winning alpha is re-materialized at the end.

``--dry-run`` is CPU-only: tiny synthetic tensors, a placeholder GGUF and a
deterministic mock evaluator. It never loads a model and never starts a
server. Real evaluation uses ``LlamaServerRunner`` from
``scripts/rft_onpolicy_v24.py`` on a dedicated, must-be-free port (the same
guarded lifecycle as RFT: it refuses to touch a busy port).

Selection rules (Opus 5.5 Advisor):
- soup: maximize ``val_structural_score``; tie-break by smoke pass count,
  then zero ``role=work`` (candidates with role=work are deprioritized).
- dawe-sweep: plateau-center — among all alphas within 0.015 of the max val
  score pick the median/center alpha instead of a noisy spike. A non-zero
  alpha is promoted over the 0.0 baseline only if its val score is
  >= baseline - 0.002 and its smoke pass count >= baseline's.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from src.wsp_dawe import (  # noqa: E402
    AXIS_LAYER_PRESETS,
    CONTRASTIVE_PAIRS,
    LeakChecker,
    compute_dawe_patch,
    default_frozen_eval_paths,
    export_wsp_subspace,
    probe_layers_auc,
    resolve_target_modules,
)
from scripts.train_eggroll_absurd import delta_from_peft_adapter  # noqa: E402
from scripts.rft_onpolicy_v24 import score_rollout_structural  # noqa: E402

BASE_MODEL_ID = "LiquidAI/LFM3-1.7B"
DEFAULT_VAL_PATH = ROOT / "data" / "v24_t3" / "val_structural_v24.jsonl"
PLATEAU_EPS = 0.015
BASELINE_TOLERANCE = 0.002

__all__ = [
    "normalize_lora_module",
    "materialize_adapter_delta",
    "interpolate_deltas",
    "resolve_param_name",
    "build_merged_state",
    "convert_hf_to_gguf",
    "find_convert_script",
    "save_tiny_hf",
    "make_synthetic_adapters",
    "build_synthetic_base_state",
    "evaluate_val_gguf",
    "evaluate_smoke_gguf",
    "evaluate_candidate",
    "mock_evaluate",
    "select_soup_winner",
    "plateau_selection_details",
    "select_plateau_center",
    "run_soup",
    "run_dawe_sweep",
    "build_arg_parser",
    "main",
]


# --------------------------------------------------------------------------- #
# LoRA materialization + interpolation (handles mismatched ranks/targets)
# --------------------------------------------------------------------------- #
def normalize_lora_module(name: str) -> str:
    """Strip PEFT prefixes so adapter modules match HF parameter names."""
    out = str(name)
    for prefix in ("base_model.model.", "base_model."):
        if out.startswith(prefix):
            out = out[len(prefix):]
            break
    for suffix in (".lora_A.weight", ".lora_B.weight"):
        if out.endswith(suffix):
            out = out[: -len(suffix)]
            return out
    if out.endswith(".weight"):
        out = out[: -len(".weight")]
    return out


def materialize_adapter_delta(adapter_dir: Path | str) -> dict[str, torch.Tensor]:
    """``scaling * (B @ A)`` per module in float32 (reuses the eggroll helper,
    which honours per-module rank/alpha patterns and rsLoRA scaling)."""
    raw = delta_from_peft_adapter(Path(adapter_dir))
    return {normalize_lora_module(k): v.detach().to(torch.float32) for k, v in raw.items()}


def interpolate_deltas(
    delta_a: Mapping[str, torch.Tensor],
    delta_b: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """``alpha * Delta_A + (1 - alpha) * Delta_B`` over the union of modules.

    A module present in only one adapter contributes with the other side
    treated as zeros, so adapters with different ranks *and* different
    target-module sets interpolate cleanly.
    """
    a = float(alpha)
    out: dict[str, torch.Tensor] = {}
    for module in sorted(set(delta_a) | set(delta_b)):
        ta = delta_a.get(module)
        tb = delta_b.get(module)
        if ta is not None and tb is not None and tuple(ta.shape) != tuple(tb.shape):
            raise ValueError(
                f"shape mismatch for {module!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}"
            )
        shape = tuple((ta if ta is not None else tb).shape)  # type: ignore[union-attr]
        za = ta.detach().to(torch.float32) if ta is not None else torch.zeros(shape, dtype=torch.float32)
        zb = tb.detach().to(torch.float32) if tb is not None else torch.zeros(shape, dtype=torch.float32)
        out[module] = (a * za + (1.0 - a) * zb).to(torch.float32)
    return out


def resolve_param_name(module: str, param_names: Sequence[str]) -> str:
    """Map a normalized LoRA module name to its HF weight parameter name."""
    mod = normalize_lora_module(module)
    candidates = [f"{mod}.weight", mod]
    if mod.startswith("model."):
        candidates.append(f"{mod[6:]}.weight")
    else:
        candidates.append(f"model.{mod}.weight")
    names = set(param_names)
    for cand in candidates:
        if cand in names:
            return cand
    raise KeyError(f"no base parameter found for LoRA module {module!r}; tried {candidates}")


def build_merged_state(
    base_state: Mapping[str, torch.Tensor],
    delta: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """``W_base + Delta`` in float32. Untouched entries keep the base tensor;
    targeted entries are fresh clones so the base is never mutated."""
    merged: dict[str, torch.Tensor] = dict(base_state)
    for module, d in delta.items():
        param = resolve_param_name(module, list(base_state.keys()))
        if tuple(d.shape) != tuple(base_state[param].shape):
            raise ValueError(
                f"delta shape {tuple(d.shape)} != base {param!r} {tuple(base_state[param].shape)}"
            )
        merged[param] = (base_state[param].detach().to(torch.float32) + d.detach().to(torch.float32)).to(torch.float32)
    return merged


# --------------------------------------------------------------------------- #
# HF save + GGUF conversion (repo-exact command from run_wsp_dawe_lfm3.py)
# --------------------------------------------------------------------------- #
def find_convert_script() -> Path | None:
    for candidate in (
        ROOT / ".tools" / "llama.cpp-convert" / "convert_hf_to_gguf.py",
        ROOT / ".tools" / "llama.cpp" / "convert_hf_to_gguf.py",
        ROOT / "llama.cpp" / "convert_hf_to_gguf.py",
    ):
        if candidate.exists():
            return candidate
    return None


def convert_hf_to_gguf(hf_dir: Path, gguf_path: Path, *, dry_run: bool = False) -> Path:
    gguf_path = Path(gguf_path)
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        gguf_path.write_bytes(b"GGUF-DRY-RUN-PLACEHOLDER\n")
        return gguf_path
    script = find_convert_script()
    if script is None:
        raise FileNotFoundError(
            "convert_hf_to_gguf.py not found under .tools/llama.cpp-convert "
            "(set up llama.cpp there or re-run with --dry-run)"
        )
    cmd = [sys.executable, str(script), str(hf_dir), "--outfile", str(gguf_path), "--outtype", "q8_0"]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    return gguf_path


def save_tiny_hf(state: Mapping[str, torch.Tensor], out_dir: Path) -> Path:
    """Dry-run HF dir: tiny safetensors in BF16 + a minimal config."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16 = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in state.items()}
    save_file(bf16, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "dry_run_tiny": True,
        "torch_dtype": "bfloat16",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    return out_dir


# --------------------------------------------------------------------------- #
# Synthetic dry-run fixtures
# --------------------------------------------------------------------------- #
TINY_DAWE_MODULES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("model.layers.6.self_attn.o_proj", (8, 8)),
    ("model.layers.8.feed_forward.w2", (8, 12)),
    ("model.layers.10.self_attn.o_proj", (8, 8)),
)


def _write_adapter(out_dir: Path, tensors: dict[str, torch.Tensor], config: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def _synthetic_adapter_spec() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A/B specs with mismatched ranks and partly disjoint target modules."""
    gen = lambda seed, shape: torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)  # noqa: E731
    mod_o6 = "model.layers.6.self_attn.o_proj"
    mod_w8 = "model.layers.8.feed_forward.w2"
    mod_o10 = "model.layers.10.self_attn.o_proj"  # only in A
    mod_o14 = "model.layers.14.self_attn.o_proj"  # only in B
    a_tensors = {
        f"base_model.model.{mod_o6}.lora_A.weight": gen(1, (2, 8)),
        f"base_model.model.{mod_o6}.lora_B.weight": gen(2, (8, 2)),
        f"base_model.model.{mod_w8}.lora_A.weight": gen(3, (4, 12)),
        f"base_model.model.{mod_w8}.lora_B.weight": gen(4, (8, 4)),
        f"base_model.model.{mod_o10}.lora_A.weight": gen(5, (2, 8)),
        f"base_model.model.{mod_o10}.lora_B.weight": gen(6, (8, 2)),
    }
    a_config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": BASE_MODEL_ID,
        "r": 4, "lora_alpha": 4, "rank_pattern": {}, "alpha_pattern": {},
        "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
        "use_dora": False, "use_rslora": False, "target_modules": ["o_proj", "w2"],
    }
    b_tensors = {
        f"base_model.model.{mod_o6}.lora_A.weight": gen(11, (4, 8)),
        f"base_model.model.{mod_o6}.lora_B.weight": gen(12, (8, 4)),
        f"base_model.model.{mod_w8}.lora_A.weight": gen(13, (2, 12)),
        f"base_model.model.{mod_w8}.lora_B.weight": gen(14, (8, 2)),
        f"base_model.model.{mod_o14}.lora_A.weight": gen(15, (2, 8)),
        f"base_model.model.{mod_o14}.lora_B.weight": gen(16, (8, 2)),
    }
    b_config = dict(a_config)
    b_config["r"] = 2
    b_config["lora_alpha"] = 2
    # Per-module patterns exercised by delta_from_peft_adapter: o_proj alpha 2/r,
    # w2 alpha 8/r (scaling 2.0 at r=2).
    b_config["alpha_pattern"] = {mod_w8: 8}
    b_config["rank_pattern"] = {mod_o6: 4}
    return a_tensors, a_config, b_tensors, b_config


def build_synthetic_base_state(
    *delta_dicts: Mapping[str, torch.Tensor],
    extra_modules: Sequence[tuple[str, tuple[int, int]]] = (),
) -> dict[str, torch.Tensor]:
    """Tiny base state covering every module in the given deltas (zeros), plus
    an untouched embedding entry so pass-through behaviour is exercised."""
    shapes: dict[str, tuple[int, int]] = {name: tuple(shape) for name, shape in extra_modules}  # type: ignore[assignment]
    for delta in delta_dicts:
        for module, tensor in delta.items():
            shapes[normalize_lora_module(module)] = tuple(tensor.shape)  # type: ignore[assignment]
    state: dict[str, torch.Tensor] = {}
    for i, (module, shape) in enumerate(sorted(shapes.items())):
        gen = torch.Generator().manual_seed(100 + i)
        state[f"{module}.weight"] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
    state["model.embed_tokens.weight"] = torch.randn(4, 8, generator=torch.Generator().manual_seed(7)) * 0.05
    return state


def make_synthetic_adapters(out_dir: Path) -> tuple[Path, Path]:
    a_tensors, a_config, b_tensors, b_config = _synthetic_adapter_spec()
    a_dir = _write_adapter(Path(out_dir) / "adapter_a", a_tensors, a_config)
    b_dir = _write_adapter(Path(out_dir) / "adapter_b", b_tensors, b_config)
    return a_dir, b_dir


def make_synthetic_dawe_unit_deltas(
    modules: Sequence[tuple[str, tuple[int, int]]] = TINY_DAWE_MODULES,
) -> dict[str, torch.Tensor]:
    """Unit (alpha=1) DAWE patches on tiny synthetic activations."""
    out: dict[str, torch.Tensor] = {}
    for i, (name, shape) in enumerate(modules):
        d_out, d_in = int(shape[0]), int(shape[1])
        gen = torch.Generator().manual_seed(400 + i)
        k_neutral = torch.randn(32, d_in, generator=gen)
        k_trig = torch.randn(d_in, generator=gen)
        d_vec = torch.randn(d_out, generator=gen)
        out[name] = compute_dawe_patch(k_neutral, k_trig, d_vec, alpha=1.0, ridge_lambda=1.0)
    return out


# --------------------------------------------------------------------------- #
# Evaluation: real (llama-server on a dedicated port) + mock (dry-run)
# --------------------------------------------------------------------------- #
def _aggregate(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(verdicts))
    return {
        "val_structural_score": round(sum(float(v.get("score", 0.0)) for v in verdicts) / n, 4) if verdicts else 0.0,
        "val_pass_at_1": round(sum(1 for v in verdicts if v.get("passed")) / n, 4) if verdicts else 0.0,
        "role_work_count": int(sum(1 for v in verdicts if "role_work" in (v.get("reasons") or []))),
        "xml_valid_rate": round(sum(1 for v in verdicts if v.get("xml_valid")) / n, 4) if verdicts else 0.0,
        "n_val": len(verdicts),
    }


def evaluate_val_gguf(
    gguf_path: Path,
    prompts_path: Path = DEFAULT_VAL_PATH,
    *,
    port: int = 18099,
    ctx: int = 4096,
    temp: float = 0.1,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Score one GGUF on the 48 unseen structural prompts (k=1).

    This is the ``evaluate_val_gguf`` helper the v24 RFT script does not ship;
    it reuses its ``LlamaServerRunner``/responder and structural verifier.
    """
    from scripts.rft_onpolicy_v24 import LlamaServerRunner, load_prompts, make_llama_responder  # noqa: PLC0415

    prompts = load_prompts(Path(prompts_path))
    verdicts: list[dict[str, Any]] = []
    with LlamaServerRunner(Path(gguf_path), int(port), int(ctx)) as server:
        respond = make_llama_responder(server.url, temp=float(temp), max_tokens=1024)
        for rec in prompts:
            text = respond(rec.get("messages", []), seed=int(seed))["text"]
            verdicts.append(score_rollout_structural(rec, text))
    return _aggregate(verdicts)


def evaluate_smoke_gguf(
    gguf_path: Path,
    *,
    port: int = 18099,
    ctx: int = 8192,
    temp: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 6 OOD alarm prompts of ``smoke_t3_v23.py`` and count passes."""
    import re as _re  # noqa: PLC0415

    from scripts.rft_onpolicy_v24 import LlamaServerRunner, make_llama_responder  # noqa: PLC0415
    from scripts.smoke_t3_v23 import P1, P2, P3, P4_T1, P4_T2, P5, P6, SYSTEM, verdicts  # noqa: PLC0415

    with LlamaServerRunner(Path(gguf_path), int(port), int(ctx)) as server:
        respond = make_llama_responder(server.url, temp=float(temp), max_tokens=1024)
        sysmsg = {"role": "system", "content": SYSTEM}

        def chat(messages: list[dict[str, str]], sd: int) -> str:
            return respond(messages, seed=int(sd))["text"]

        outs = {
            "P1": chat([sysmsg, {"role": "user", "content": P1}], seed),
            "P2": chat([sysmsg, {"role": "user", "content": P2}], seed + 1),
            "P3": chat([sysmsg, {"role": "user", "content": P3}], seed + 2),
            "P5": chat([sysmsg, {"role": "user", "content": P5}], seed + 5),
            "P6": chat([sysmsg, {"role": "user", "content": P6}], seed + 6),
        }
        p4_turn1 = chat([sysmsg, {"role": "user", "content": P4_T1}], seed + 3)
        p4_final = chat(
            [sysmsg, {"role": "user", "content": P4_T1},
             {"role": "assistant", "content": p4_turn1},
             {"role": "user", "content": P4_T2}],
            seed + 4,
        )
    v = verdicts(p4_final, outs)
    details = {pid: bool(ok) for pid, (ok, _why) in sorted(v.items())}
    role_work = sum(len(_re.findall(r"<parameter=role>\s*work\s*</parameter>", t)) for t in list(outs.values()) + [p4_final])
    return {
        "smoke_pass": int(sum(details.values())),
        "smoke_total": len(details),
        "smoke_details": details,
        "smoke_role_work_count": int(role_work),
    }


def mock_evaluate(alpha: float, mode: str) -> dict[str, Any]:
    """Deterministic dry-run evaluator (smooth synthetic quality surface)."""
    a = float(alpha)
    if mode == "dawe-sweep":
        val = max(0.0, 0.86 - 0.35 * abs(a - 0.45))
    else:
        val = max(0.0, min(0.99, 0.70 + 0.18 * a - 0.10 * (a - 0.5) ** 2))
    smoke_pass = int(round(val * 6))
    return {
        "val_structural_score": round(val, 4),
        "val_pass_at_1": round(val, 4),
        "role_work_count": 0,
        "xml_valid_rate": 1.0,
        "n_val": 48,
        "smoke_pass": smoke_pass,
        "smoke_total": 6,
        "smoke_details": {f"P{i}": i <= smoke_pass for i in range(1, 7)},
        "smoke_role_work_count": 0,
    }


def evaluate_candidate(
    gguf_path: Path,
    alpha: float,
    *,
    mode: str,
    dry_run: bool = False,
    val_path: Path = DEFAULT_VAL_PATH,
    port: int = 18099,
    ctx: int = 4096,
    eval_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    if eval_fn is not None:
        return dict(eval_fn(Path(gguf_path), float(alpha), mode))
    if dry_run:
        return mock_evaluate(float(alpha), mode)
    val = evaluate_val_gguf(Path(gguf_path), Path(val_path), port=int(port), ctx=int(ctx))
    smoke = evaluate_smoke_gguf(Path(gguf_path), port=int(port), ctx=max(int(ctx), 8192))
    return {
        **val,
        **smoke,
        "role_work_count": int(val.get("role_work_count", 0)) + int(smoke.get("smoke_role_work_count", 0)),
    }


# --------------------------------------------------------------------------- #
# Selection rules
# --------------------------------------------------------------------------- #
def _val(row: Mapping[str, Any]) -> float:
    return float(row.get("val_structural_score", row.get("val_score", 0.0)))


def select_soup_winner(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Max val score; tie-break smoke pass, then zero role=work."""
    if not results:
        raise ValueError("no soup results to select from")
    clean = [r for r in results if int(r.get("role_work_count", 0)) == 0]
    pool = clean or list(results)
    return dict(
        max(
            pool,
            key=lambda r: (
                _val(r),
                int(r.get("smoke_pass", 0)),
                -int(r.get("role_work_count", 0)),
                -float(r.get("alpha", 0.0)),
            ),
        )
    )


def plateau_selection_details(
    results: Sequence[Mapping[str, Any]],
    *,
    plateau_eps: float = PLATEAU_EPS,
    baseline_alpha: float = 0.0,
) -> dict[str, Any]:
    """Plateau-center selection with the baseline promotion guard."""
    if not results:
        raise ValueError("no DAWE results to select from")
    rows = [dict(r) for r in results]
    baseline = next((r for r in rows if float(r.get("alpha", -1)) == float(baseline_alpha)), None)
    # Candidates that emitted role=work are excluded from the plateau when a
    # clean candidate exists.
    clean = [r for r in rows if int(r.get("role_work_count", 0)) == 0]
    pool = clean or rows
    max_val = max(_val(r) for r in pool)
    plateau = sorted(
        [r for r in pool if _val(r) >= max_val - float(plateau_eps)],
        key=lambda r: float(r["alpha"]),
    )
    plateau_alphas = [float(r["alpha"]) for r in plateau]
    median_alpha = float(statistics.median(plateau_alphas)) if plateau_alphas else float(baseline_alpha)
    # Center = actual evaluated alpha closest to the plateau median (ties -> lower).
    winner = min(plateau, key=lambda r: (abs(float(r["alpha"]) - median_alpha), float(r["alpha"])))
    promoted = True
    guard_reason = "plateau_center"
    if baseline is not None and float(winner.get("alpha", 0.0)) != float(baseline_alpha):
        if _val(winner) < _val(baseline) - BASELINE_TOLERANCE:
            promoted = False
            guard_reason = "val_regressed_below_baseline_tolerance"
        elif int(winner.get("smoke_pass", 0)) < int(baseline.get("smoke_pass", 0)):
            promoted = False
            guard_reason = "smoke_regressed_below_baseline"
    if not promoted:
        winner = dict(baseline)  # type: ignore[arg-type]
    return {
        "winner": dict(winner),
        "winner_alpha": float(winner.get("alpha", baseline_alpha)),
        "plateau_alphas": plateau_alphas,
        "plateau_median_alpha": median_alpha,
        "max_val_score": float(max_val),
        "baseline_alpha": float(baseline_alpha) if baseline is not None else None,
        "baseline_val_score": _val(baseline) if baseline is not None else None,
        "baseline_smoke_pass": int(baseline.get("smoke_pass", 0)) if baseline is not None else None,
        "promoted_over_baseline": bool(promoted and baseline is not None and float(winner.get("alpha", 0.0)) != float(baseline_alpha)),
        "guard_reason": guard_reason,
    }


def select_plateau_center(
    results: Sequence[Mapping[str, Any]],
    *,
    plateau_eps: float = PLATEAU_EPS,
    baseline_alpha: float = 0.0,
) -> dict[str, Any]:
    return plateau_selection_details(results, plateau_eps=plateau_eps, baseline_alpha=baseline_alpha)["winner"]


# --------------------------------------------------------------------------- #
# Real HF backend (load once, swap targeted weights per alpha in BF16)
# --------------------------------------------------------------------------- #
class _RealModel:
    def __init__(self, source: str, *, adapter_dir: Optional[Path] = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, dtype=torch.bfloat16, trust_remote_code=True
        ).to("cpu").eval()
        if adapter_dir is not None:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            self.model = self.model.merge_and_unload().to("cpu").eval()
        self._params = dict(self.model.named_parameters())
        self._base_fp32: dict[str, torch.Tensor] = {}

    def base_fp32_for(self, delta: Mapping[str, torch.Tensor]) -> dict[str, str]:
        """Capture fp32 copies of targeted params once; return module->param."""
        mapping: dict[str, str] = {}
        for module in delta:
            param = resolve_param_name(module, list(self._params.keys()))
            mapping[module] = param
            if param not in self._base_fp32:
                self._base_fp32[param] = self._params[param].detach().to(torch.float32).clone()
        return mapping

    def apply(self, mapping: Mapping[str, str], delta: Mapping[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for param, base in self._base_fp32.items():
                merged = base.clone()
                for module, p in mapping.items():
                    if p == param and module in delta:
                        merged = merged + delta[module].detach().to(torch.float32)
                self._params[param].data = merged.to(torch.bfloat16)

    def save_hf(self, out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir), safe_serialization=True)
        self.tokenizer.save_pretrained(str(out_dir))
        return out_dir


def _validate_alphas(alphas: Sequence[float], *, include_baseline: bool) -> list[float]:
    out = sorted({float(a) for a in alphas})
    if not out:
        raise ValueError("at least one alpha is required")
    if include_baseline and 0.0 not in out:
        out = [0.0] + out
    return out


def _write_report(out_dir: Path, stem: str, report: dict[str, Any], title: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}_report.json"
    md_path = out_dir / f"{stem}_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = [
        f"# {title}",
        "",
        f"- dry_run: {report.get('dry_run')}",
        f"- winner_alpha: {report.get('winner_alpha')}",
        "",
        "| alpha | val_structural_score | smoke_pass | role_work_count | xml_valid_rate |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.get("results", []):
        lines.append(
            f"| {r.get('alpha')} | {r.get('val_structural_score')} | {r.get('smoke_pass')}/{r.get('smoke_total', 6)} "
            f"| {r.get('role_work_count')} | {r.get('xml_valid_rate')} |"
        )
    if "plateau_alphas" in report:
        lines += ["", f"- plateau_alphas (within {PLATEAU_EPS} of max): {report['plateau_alphas']}"]
        lines.append(f"- promoted_over_baseline: {report.get('promoted_over_baseline')} ({report.get('guard_reason')})")
    lines += ["", f"- best_hf: `{report.get('best_hf')}`", f"- best_gguf: `{report.get('best_gguf')}`", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return json_path, md_path


def _cleanup_ggufs(gguf_dir: Path, keep: Path) -> None:
    if not gguf_dir.exists():
        return
    for path in gguf_dir.glob("*.gguf"):
        if path.resolve() != Path(keep).resolve():
            path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Mode: soup
# --------------------------------------------------------------------------- #
def run_soup(
    *,
    adapter_a: Optional[Path] = None,
    adapter_b: Optional[Path] = None,
    base_model: str = BASE_MODEL_ID,
    alphas: Sequence[float] = (0.3, 0.5, 0.7, 1.0),
    out_dir: Path = ROOT / "outputs" / "v24_soup",
    val_path: Path = DEFAULT_VAL_PATH,
    port: int = 18099,
    ctx: int = 4096,
    dry_run: bool = False,
    eval_fn: Optional[Callable[..., dict[str, Any]]] = None,
    _real_model: Any = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_list = _validate_alphas(alphas, include_baseline=False)

    real: Optional[_RealModel] = None
    base_state: Optional[dict[str, torch.Tensor]] = None
    param_map: dict[str, str] = {}
    if dry_run:
        if (
            adapter_a is None or adapter_b is None
            or not Path(adapter_a).exists() or not Path(adapter_b).exists()
        ):
            adapter_a, adapter_b = make_synthetic_adapters(out_dir / "_dry_adapters")
        delta_a = materialize_adapter_delta(adapter_a)
        delta_b = materialize_adapter_delta(adapter_b)
        base_state = build_synthetic_base_state(delta_a, delta_b)
    else:
        if adapter_a is None or adapter_b is None:
            raise ValueError("--adapter-a and --adapter-b are required unless --dry-run")
        delta_a = materialize_adapter_delta(adapter_a)
        delta_b = materialize_adapter_delta(adapter_b)
        real = _real_model or _RealModel(base_model)
        param_map = real.base_fp32_for({**delta_a, **delta_b})

    results: list[dict[str, Any]] = []
    gguf_dir = out_dir / "_ggufs"
    for alpha in alpha_list:
        delta = interpolate_deltas(delta_a, delta_b, alpha)
        tmp_hf = out_dir / "_tmp_hfs" / f"alpha_{alpha:g}"
        gguf_path = gguf_dir / f"soup_alpha{alpha:g}_q8_0.gguf"
        try:
            if dry_run:
                assert base_state is not None
                save_tiny_hf(build_merged_state(base_state, delta), tmp_hf)
            else:
                assert real is not None
                real.apply(param_map, delta)
                real.save_hf(tmp_hf)
            convert_hf_to_gguf(tmp_hf, gguf_path, dry_run=dry_run)
            ev = evaluate_candidate(
                gguf_path, alpha, mode="soup", dry_run=dry_run,
                val_path=Path(val_path), port=int(port), ctx=int(ctx), eval_fn=eval_fn,
            )
        finally:
            shutil.rmtree(tmp_hf, ignore_errors=True)
        results.append({
            "alpha": float(alpha),
            "val_structural_score": float(ev.get("val_structural_score", 0.0)),
            "val_pass_at_1": float(ev.get("val_pass_at_1", 0.0)),
            "smoke_pass": int(ev.get("smoke_pass", 0)),
            "smoke_total": int(ev.get("smoke_total", 6)),
            "smoke_details": ev.get("smoke_details"),
            "role_work_count": int(ev.get("role_work_count", 0)),
            "xml_valid_rate": float(ev.get("xml_valid_rate", 0.0)),
            "gguf": gguf_path.name,
        })
        print(f"[soup] alpha={alpha:g} val={results[-1]['val_structural_score']:.4f} "
              f"smoke={results[-1]['smoke_pass']}/{results[-1]['smoke_total']}", flush=True)

    winner = select_soup_winner(results)
    winner_alpha = float(winner["alpha"])
    winner_delta = interpolate_deltas(delta_a, delta_b, winner_alpha)
    best_hf = out_dir / "best_hf"
    if dry_run:
        assert base_state is not None
        save_tiny_hf(build_merged_state(base_state, winner_delta), best_hf)
    else:
        assert real is not None
        real.apply(param_map, winner_delta)
        real.save_hf(best_hf)
    best_gguf = out_dir / "v24_soup_best_q8_0.gguf"
    winner_gguf = gguf_dir / str(winner.get("gguf", ""))
    if winner_gguf.is_file():
        shutil.copy2(winner_gguf, best_gguf)
    else:
        convert_hf_to_gguf(best_hf, best_gguf, dry_run=dry_run)
    _cleanup_ggufs(gguf_dir, best_gguf)

    report: dict[str, Any] = {
        "mode": "soup",
        "dry_run": bool(dry_run),
        "base_model": base_model if not dry_run else "synthetic-tiny",
        "adapter_a": str(adapter_a),
        "adapter_b": str(adapter_b),
        "alphas": alpha_list,
        "results": results,
        "winner_alpha": winner_alpha,
        "best_hf": str(best_hf),
        "best_gguf": str(best_gguf),
    }
    _write_report(out_dir, "soup_sweep", report, "v24 model-soup sweep")
    return report


# --------------------------------------------------------------------------- #
# Mode: DAWE plateau sweep
# --------------------------------------------------------------------------- #
def _compute_real_dawe_unit_patches(
    real: _RealModel,
    *,
    axes: Sequence[str],
    ridge_lambda: float,
    keep_frac: Optional[float],
    keep_energy: Optional[float],
    max_prompts: Optional[int],
) -> dict[str, torch.Tensor]:
    model = real.model
    tokenizer = real.tokenizer
    # Guard against leaking built-in contrastive prompts into frozen evals.
    LeakChecker(default_frozen_eval_paths(ROOT)).assert_clean(
        {a: CONTRASTIVE_PAIRS[a] for a in axes}
    )

    def encode(text: str) -> list[int]:
        return list(tokenizer(text, return_tensors="pt")["input_ids"][0].tolist())

    def take(seq: list[str]) -> list[str]:
        return seq[:max_prompts] if max_prompts else seq

    neutral_prompts = take(CONTRASTIVE_PAIRS[axes[0]]["neutral"])
    unit: dict[str, torch.Tensor] = {}
    # Axes target disjoint modules (o_proj presets vs feed_forward.w2 presets),
    # so probing every axis on the clean model and summing patches is exact.
    for axis in axes:
        pairs = CONTRASTIVE_PAIRS[axis]
        targets = resolve_target_modules(model, axis=axis)
        result = probe_layers_auc(
            model, take(pairs["pos"]), take(pairs["neg"]), neutral_prompts,
            encode_fn=encode, axis=axis, target_modules=targets,
            ridge_lambda=float(ridge_lambda), device=torch.device("cpu"),
        )
        acts = result.activations
        for name in targets:
            k_neutral = acts.k_neutral.get(name)
            if k_neutral is None or k_neutral.shape[0] < 2:
                k_neutral = torch.cat([acts.k_pos[name], acts.k_neg[name]], dim=0)
            unit[name] = compute_dawe_patch(
                k_neutral, acts.mean_key(name, "pos"), acts.value_diff(name),
                alpha=1.0, ridge_lambda=float(ridge_lambda),
                keep_frac=keep_frac, keep_energy=keep_energy,
            )
        print(f"[dawe] axis={axis} unit patches on {len(targets)} modules", flush=True)
    return {normalize_lora_module(k): v.detach().to(torch.float32) for k, v in unit.items()}


def run_dawe_sweep(
    *,
    base_hf: Optional[Path] = None,
    alphas: Sequence[float] = (0.25, 0.40, 0.50, 0.65),
    axes: Sequence[str] = tuple(AXIS_LAYER_PRESETS),
    ridge_lambda: float = 1.0,
    keep_frac: Optional[float] = None,
    keep_energy: Optional[float] = None,
    max_prompts: Optional[int] = None,
    top_k: int = 8,
    out_dir: Path = ROOT / "outputs" / "v24_dawe",
    val_path: Path = DEFAULT_VAL_PATH,
    port: int = 18099,
    ctx: int = 4096,
    dry_run: bool = False,
    eval_fn: Optional[Callable[..., dict[str, Any]]] = None,
    unit_deltas: Optional[Mapping[str, torch.Tensor]] = None,
    _real_model: Any = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_list = _validate_alphas(alphas, include_baseline=True)  # 0.0 baseline always in

    real: Optional[_RealModel] = None
    base_state: Optional[dict[str, torch.Tensor]] = None
    param_map: dict[str, str] = {}
    if unit_deltas is None:
        if dry_run:
            unit_deltas = make_synthetic_dawe_unit_deltas()
        else:
            if base_hf is None:
                raise ValueError("--base-hf is required unless --dry-run")
            real = _real_model or _RealModel(str(base_hf))
            unit_deltas = _compute_real_dawe_unit_patches(
                real, axes=list(axes), ridge_lambda=float(ridge_lambda),
                keep_frac=keep_frac, keep_energy=keep_energy, max_prompts=max_prompts,
            )
    unit = {normalize_lora_module(k): v.detach().to(torch.float32) for k, v in unit_deltas.items()}
    if dry_run:
        base_state = build_synthetic_base_state(unit)
    else:
        assert real is not None
        param_map = real.base_fp32_for(unit)

    results: list[dict[str, Any]] = []
    gguf_dir = out_dir / "_ggufs"
    for alpha in alpha_list:
        scaled = {k: (float(alpha) * v).to(torch.float32) for k, v in unit.items()}
        tmp_hf = out_dir / "_tmp_hfs" / f"alpha_{alpha:g}"
        gguf_path = gguf_dir / f"dawe_alpha{alpha:g}_q8_0.gguf"
        try:
            if dry_run:
                assert base_state is not None
                save_tiny_hf(build_merged_state(base_state, scaled), tmp_hf)
            else:
                assert real is not None
                real.apply(param_map, scaled)
                real.save_hf(tmp_hf)
            convert_hf_to_gguf(tmp_hf, gguf_path, dry_run=dry_run)
            ev = evaluate_candidate(
                gguf_path, alpha, mode="dawe-sweep", dry_run=dry_run,
                val_path=Path(val_path), port=int(port), ctx=int(ctx), eval_fn=eval_fn,
            )
        finally:
            shutil.rmtree(tmp_hf, ignore_errors=True)
        results.append({
            "alpha": float(alpha),
            "val_structural_score": float(ev.get("val_structural_score", 0.0)),
            "val_pass_at_1": float(ev.get("val_pass_at_1", 0.0)),
            "smoke_pass": int(ev.get("smoke_pass", 0)),
            "smoke_total": int(ev.get("smoke_total", 6)),
            "smoke_details": ev.get("smoke_details"),
            "role_work_count": int(ev.get("role_work_count", 0)),
            "xml_valid_rate": float(ev.get("xml_valid_rate", 0.0)),
            "gguf": gguf_path.name,
        })
        print(f"[dawe] alpha={alpha:g} val={results[-1]['val_structural_score']:.4f} "
              f"smoke={results[-1]['smoke_pass']}/{results[-1]['smoke_total']}", flush=True)

    details = plateau_selection_details(results)
    winner_alpha = float(details["winner_alpha"])
    winner_delta = {k: (winner_alpha * v).to(torch.float32) for k, v in unit.items()}
    best_hf = out_dir / "best_hf"
    if dry_run:
        assert base_state is not None
        save_tiny_hf(build_merged_state(base_state, winner_delta), best_hf)
    else:
        assert real is not None
        real.apply(param_map, winner_delta)
        real.save_hf(best_hf)
    best_gguf = out_dir / "v24_dawe_best_q8_0.gguf"
    winner_gguf = gguf_dir / str(details["winner"].get("gguf", ""))
    if winner_gguf.is_file():
        shutil.copy2(winner_gguf, best_gguf)
    else:
        convert_hf_to_gguf(best_hf, best_gguf, dry_run=dry_run)
    _cleanup_ggufs(gguf_dir, best_gguf)
    export_wsp_subspace(winner_delta, k=int(top_k), out_path=out_dir / "wsp_subspace.pt")

    report: dict[str, Any] = {
        "mode": "dawe-sweep",
        "dry_run": bool(dry_run),
        "base_hf": str(base_hf) if base_hf else "synthetic-tiny",
        "axes": list(axes),
        "ridge_lambda": float(ridge_lambda),
        "alphas": alpha_list,
        "results": results,
        "winner_alpha": winner_alpha,
        "plateau_alphas": details["plateau_alphas"],
        "plateau_median_alpha": details["plateau_median_alpha"],
        "max_val_score": details["max_val_score"],
        "baseline_val_score": details["baseline_val_score"],
        "baseline_smoke_pass": details["baseline_smoke_pass"],
        "promoted_over_baseline": details["promoted_over_baseline"],
        "guard_reason": details["guard_reason"],
        "best_hf": str(best_hf),
        "best_gguf": str(best_gguf),
        "wsp_subspace": str(out_dir / "wsp_subspace.pt"),
    }
    _write_report(out_dir, "dawe_plateau", report, "v24 DAWE plateau sweep")
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["soup", "dawe-sweep"], required=True)
    p.add_argument("--dry-run", action="store_true", help="CPU-only synthetic tensors + mock evaluator")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--val-prompts", type=Path, default=DEFAULT_VAL_PATH)
    p.add_argument("--port", type=int, default=18099, help="dedicated llama-server port (real eval only)")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20261208)
    # soup
    p.add_argument("--adapter-a", type=Path, default=None, help="v24 RPO-final PEFT adapter (soup)")
    p.add_argument("--adapter-b", type=Path, default=ROOT / "outputs" / "sft_exec_v21" / "final", help="SFT v21 PEFT adapter (soup)")
    p.add_argument("--base-model", default=BASE_MODEL_ID, help="base HF model for soup (default LiquidAI/LFM3-1.7B)")
    # dawe
    p.add_argument("--base-hf", type=Path, default=ROOT / "outputs" / "v24_soup" / "best_hf", help="winning soup HF dir (dawe-sweep)")
    p.add_argument("--axes", nargs="+", default=list(AXIS_LAYER_PRESETS), choices=sorted(AXIS_LAYER_PRESETS))
    p.add_argument("--ridge", type=float, default=1.0, dest="ridge_lambda")
    p.add_argument("--keep-frac", type=float, default=None)
    p.add_argument("--keep-energy", type=float, default=None)
    p.add_argument("--max-prompts", type=int, default=None)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--alphas", nargs="+", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_arg_parser()
    args = p.parse_args(argv)
    if args.keep_frac is not None and args.keep_energy is not None:
        p.error("--keep-frac and --keep-energy are mutually exclusive")
    if args.mode == "soup":
        alphas = args.alphas or [0.3, 0.5, 0.7, 1.0]
        out_dir = args.out_dir or (ROOT / "outputs" / "v24_soup")
        report = run_soup(
            adapter_a=args.adapter_a,
            adapter_b=None if args.dry_run and args.adapter_b is None else args.adapter_b,
            base_model=args.base_model, alphas=alphas, out_dir=out_dir,
            val_path=args.val_prompts, port=args.port, ctx=args.ctx, dry_run=bool(args.dry_run),
        )
    else:
        alphas = args.alphas or [0.25, 0.40, 0.50, 0.65]
        out_dir = args.out_dir or (ROOT / "outputs" / "v24_dawe")
        report = run_dawe_sweep(
            base_hf=args.base_hf, alphas=alphas, axes=args.axes,
            ridge_lambda=args.ridge_lambda, keep_frac=args.keep_frac,
            keep_energy=args.keep_energy, max_prompts=args.max_prompts, top_k=args.top_k,
            out_dir=out_dir, val_path=args.val_prompts, port=args.port, ctx=args.ctx,
            dry_run=bool(args.dry_run),
        )
    print(json.dumps({"mode": report["mode"], "winner_alpha": report["winner_alpha"],
                      "best_hf": report["best_hf"], "best_gguf": report["best_gguf"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
