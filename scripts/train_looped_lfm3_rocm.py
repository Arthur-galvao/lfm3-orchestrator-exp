#!/usr/bin/env python3
"""Matched-Budget 32-Layer Unrolled Looped LFM3-1.7B trainer (Windows ROCm).

Scientifically matched A/B against the 24-layer Exec-v22 trainer
(`scripts/train_exec_v22_rocm.py`): same v22 SFT/DPO data, same epochs, same
grad_accum, same seed, same cosine LR schedule and the same assistant-only
token-weighted loss. The only differences are the architecture (layers 10..17
run twice, the second pass gated) and the LoRA budget:

  * Exec-v22 baseline: 24 layers x LoRA r=16  -> 24*16 = 384 rank-layers.
  * This trainer:       32 layers x LoRA r=12  -> 32*12 = 384 rank-layers.

Equal trainable LoRA parameter count (up to the per-layer shape mix), so any
quality difference is attributable to the loop, not to extra capacity.

  --stage sft   Fresh LoRA r=12 alpha=24, init_gate=1e-3, lr 8e-5 cosine,
                1.5 epochs, checkpoint + validation + loop-gate snapshot
                every 0.5 epoch, best-val copy.
  --stage dpo   Continues the SFT adapter (--init-adapter, plus its
                loop_gates.json) with DPO + RPO (beta 0.1, rpo_alpha 0.5,
                lr 1.5e-5, 1 epoch), as in Exec-v22.
  --export-gguf <out_dir>  After training, fold gates + merge LoRA out of
                place (`fold_and_save_unrolled_hf`, never `merge_and_unload`
                with tied pass-2 weights), convert to Q8_0 GGUF, verify the
                output exists and remove the temporary HF directory.
  --dry-run     Tokenizer only: encode, report lengths, schedule and the
                matched-budget check. No model, no GPU.

Importing this module never touches torch or the GPU (looped-model and peft
imports are deferred into the functions that need them), as in Exec-v22.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dpo_rpo_rocm import chunked_response_logps, load_jsonl  # noqa: E402
from scripts.train_exec_v22_rocm import (  # noqa: E402
    build_batch_plan,
    checkpoint_milestones,
    dpo_rpo_terms,
    encode_dpo_pairs,
    encode_sft_rows,
    load_dpo_pairs,
    total_opt_steps,
)
from scripts.train_sft_v20_rocm import (  # noqa: E402
    HW_KWARGS,
    LORA_TARGET_MODULES,
    chunked_token_ce,
    cosine_lr_with_warmup,
    evaluate_val,
    register_neftune_hook,
    save_ckpt,
    verify_no_llama_servers,
)
from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import enforce_hw_safety  # noqa: E402

DATA_DIR = ROOT / "data" / "v22"
BASELINE_LAYERS = 24
BASELINE_RANK = 16
LOOPED_LAYERS = 32
DEFAULT_INIT_GATE = 1e-3
CONVERT_DIR = ROOT / ".tools" / "llama.cpp-convert"
GGUF_NAME = "lfm3_looped32_q8_0.gguf"

STAGE_DEFAULTS: dict[str, dict[str, Any]] = {
    "sft": {
        "data": DATA_DIR / "train_exec_v22_sft.jsonl",
        "output_dir": ROOT / "outputs" / "sft_looped32_v22match",
        "init_adapter": None,
        "lr": 8e-5,
        "epochs": 1.5,
        "grad_accum": 8,  # matched with Exec-v22 SFT
        "weight_decay": 0.05,
        "warmup_ratio": 0.08,
    },
    "dpo": {
        "data": DATA_DIR / "train_exec_v22_dpo.jsonl",
        "output_dir": ROOT / "outputs" / "dpo_looped32_v22match",
        "init_adapter": ROOT / "outputs" / "sft_looped32_v22match" / "best",
        "lr": 1.5e-5,
        "epochs": 1.0,
        "grad_accum": 4,  # matched with Exec-v22 DPO
        "weight_decay": 0.01,
        "warmup_ratio": 0.08,
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_DEFAULTS))
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--val-data", type=Path, default=DATA_DIR / "val_exec_v22_sft.jsonl")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--init-adapter", type=Path, default=None, help="DPO: SFT adapter to continue")
    parser.add_argument(
        "--init-gates",
        type=Path,
        default=None,
        help="Loop-gate file for --init-adapter (default: <init-adapter>/loop_gates.json)",
    )
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--lora-rank",
        "--lora-r",
        dest="lora_rank",
        type=int,
        default=12,
        help="Matched-budget default r=12 (32*12 == 24*16); override for ablations",
    )
    parser.add_argument("--lora-alpha", type=int, default=24)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--init-gate", type=float, default=DEFAULT_INIT_GATE, help="Effective tanh(loop_gate) at init")
    parser.add_argument("--neftune-alpha", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.5)
    parser.add_argument("--max-len", type=int, default=2560)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke run: stop after N optimizer steps")
    parser.add_argument("--allow-no-replay", action="store_true", help="SFT without any base_replay rows")
    parser.add_argument(
        "--export-gguf",
        type=Path,
        default=None,
        metavar="OUT_DIR",
        help="After training: fold+merge to HF in OUT_DIR, convert to Q8_0 GGUF, clean up",
    )
    parser.add_argument("--convert-dir", type=Path, default=None, help="llama.cpp convert dir (default: .tools/llama.cpp-convert)")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    for key, value in STAGE_DEFAULTS[args.stage].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.epochs <= 0:
        raise SystemExit("--epochs must be > 0")
    if args.lora_rank <= 0:
        raise SystemExit("--lora-rank must be > 0")
    if not -1.0 < args.init_gate < 1.0:
        raise SystemExit("--init-gate must be inside (-1, 1)")
    return args


def lora_config_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "r": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(LORA_TARGET_MODULES),
    }


def matched_budget_report(lora_rank: int) -> dict[str, Any]:
    """Rank-layer accounting: 32*r_looped vs the 24-layer r=16 Exec-v22 baseline."""
    looped = LOOPED_LAYERS * lora_rank
    baseline = BASELINE_LAYERS * BASELINE_RANK
    return {
        "looped_layers": LOOPED_LAYERS,
        "looped_rank": lora_rank,
        "looped_rank_layers": looped,
        "baseline_layers": BASELINE_LAYERS,
        "baseline_rank": BASELINE_RANK,
        "baseline_rank_layers": baseline,
        "matched": looped == baseline,
    }


def trainable_lora_param_count(model: Any, *, include_gates: bool = False) -> int:
    """Trainable LoRA params (loop gates excluded unless requested)."""
    total = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "loop_gate" in name:
            if include_gates:
                total += int(param.numel())
        elif "lora_" in name:
            total += int(param.numel())
    return total


# ---------------------------------------------------------------------------
# Loop gates: snapshot / checkpoint / metrics (torch imported lazily)
# ---------------------------------------------------------------------------
def effective_gate_values(model: Any) -> dict[str, float]:
    """Per-layer tanh(loop_gate): what folding would actually multiply by."""
    from src.looped_lfm3 import loop_gates

    return {str(i): math.tanh(float(g.detach().cpu().item())) for i, g in loop_gates(model).items()}


def save_checkpoint(model: Any, tokenizer: Any, out_dir: Path) -> dict[str, float]:
    """PEFT adapter + tokenizer (as Exec-v22) plus loop_gates.json alongside."""
    from src.looped_lfm3 import save_loop_gates

    save_ckpt(model, tokenizer, out_dir)
    save_loop_gates(model, out_dir / "loop_gates.json")
    return effective_gate_values(model)


def record_loop_metrics(
    entries: list[dict[str, Any]],
    model: Any,
    output_dir: Path,
    *,
    name: str,
    epoch_fraction: float,
    step: int,
) -> dict[str, float]:
    gates = effective_gate_values(model)
    values = list(gates.values())
    entries.append(
        {
            "name": name,
            "epoch_fraction": epoch_fraction,
            "step": step,
            "gates": gates,
            "mean_abs_gate": round(sum(abs(v) for v in values) / max(1, len(values)), 6),
            "max_abs_gate": round(max((abs(v) for v in values), default=0.0), 6),
        }
    )
    (output_dir / "loop_metrics.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return gates


def resolve_gates_path(args: argparse.Namespace) -> Path | None:
    if args.init_adapter is None:
        return None
    return args.init_gates if args.init_gates is not None else args.init_adapter / "loop_gates.json"


# ---------------------------------------------------------------------------
# Model setup (GPU training / warm start)
# ---------------------------------------------------------------------------
def build_train_model(args: argparse.Namespace, device: Any) -> tuple[Any, str]:
    """32-layer unrolled model + LoRA, or warm-start from adapter + loop gates."""
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM

    from src.looped_lfm3 import (
        build_unrolled_looped_model,
        enable_loop_gates,
        get_peft_loop_model,
        load_loop_gates,
    )

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    base.config.use_cache = False
    unrolled = build_unrolled_looped_model(base, init_gate=args.init_gate, share_with_base=True)

    if args.init_adapter is not None:
        gates_path = resolve_gates_path(args)
        if gates_path is None or not gates_path.is_file():
            raise FileNotFoundError(
                f"loop gates not found: {gates_path} (adapter checkpoints do not contain them; "
                "refusing to silently reset gates to --init-gate)"
            )
        print(f"Warm-starting from trainable PEFT adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(unrolled, str(args.init_adapter), is_trainable=True)
        enable_loop_gates(model)  # PeftModel.from_pretrained freezes non-LoRA params, gates included
        load_loop_gates(model, gates_path)
        print(f"Restored loop gates from {gates_path}", flush=True)
    else:
        print(
            f"Initializing FRESH looped LoRA r={args.lora_rank} alpha={args.lora_alpha} "
            f"dropout={args.lora_dropout} init_gate={args.init_gate} on {args.model_id}",
            flush=True,
        )
        model = get_peft_loop_model(unrolled, LoraConfig(**lora_config_kwargs(args)))

    model = model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, args.model_id


# ---------------------------------------------------------------------------
# GGUF export: fold out of place, convert Q8_0, verify, clean up
# ---------------------------------------------------------------------------
def export_gguf(model: Any, tokenizer: Any, out_dir: Path, convert_dir: Path | None = None) -> Path:
    from src.looped_lfm3 import fold_and_save_unrolled_hf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_dir = Path(convert_dir) if convert_dir is not None else CONVERT_DIR
    script = conv_dir / "convert_hf_to_gguf.py"
    if not script.is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found: {script}")

    tmp_hf = out_dir / "_tmp_merged_hf"
    if tmp_hf.exists():
        shutil.rmtree(tmp_hf)
    tmp_hf.mkdir(parents=True)
    gguf_path = out_dir / GGUF_NAME
    try:
        # Never merge_and_unload(): pass-2 base weights are tied to pass 1.
        fold_and_save_unrolled_hf(model, tmp_hf)
        tokenizer.save_pretrained(str(tmp_hf))
        env = os.environ.copy()
        gguf_py = str(conv_dir / "gguf-py")
        env["PYTHONPATH"] = gguf_py + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, str(script), str(tmp_hf), "--outtype", "q8_0", "--outfile", str(gguf_path)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode:
            raise RuntimeError(f"convert_hf_to_gguf failed:\n{proc.stderr[-4000:]}")
        if not gguf_path.is_file() or gguf_path.stat().st_size == 0:
            raise RuntimeError(f"convert_hf_to_gguf produced no output at {gguf_path}")
    finally:
        shutil.rmtree(tmp_hf, ignore_errors=True)
    print(f"Exported {gguf_path} ({gguf_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return gguf_path


# ---------------------------------------------------------------------------
# Training (GPU) -- mirrors train_exec_v22_rocm.py, plus loop-gate bookkeeping
# ---------------------------------------------------------------------------
def _load_tokenizer(model_id: str, local_only: bool = False) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=local_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _require_gpu() -> Any:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU not available; refusing to train on CPU")
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)
    return torch.device("cuda")


def _check_replay(rows: list[dict[str, Any]], allow: bool) -> dict[str, int]:
    buckets = dict(collections.Counter(r.get("bucket", "") for r in rows))
    if not buckets.get("base_replay") and not allow:
        raise RuntimeError(
            "Training file has no base_replay rows (built with --allow-no-base-samples?). "
            "Run sample-base and rebuild, or pass --allow-no-replay on purpose."
        )
    return buckets


def train_sft(args: argparse.Namespace) -> None:
    raw_rows = load_jsonl(args.data)
    buckets = _check_replay(raw_rows, args.allow_no_replay)
    verify_no_llama_servers()
    enforce_hw_safety("sft_looped32_init", **HW_KWARGS)

    import torch

    torch.manual_seed(args.seed)
    device = _require_gpu()
    tokenizer = _load_tokenizer(args.model_id)
    encoded, stats = encode_sft_rows(tokenizer, raw_rows, args.max_len)
    val_encoded, val_stats = encode_sft_rows(tokenizer, load_jsonl(args.val_data), args.max_len)
    print(f"train={stats} val={val_stats} buckets={buckets}", flush=True)

    args.init_adapter = None  # SFT always starts from a fresh matched adapter
    args.init_gates = None
    model, _ = build_train_model(args, device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    neftune = register_neftune_hook(model, args.neftune_alpha)

    steps_per_epoch, total = total_opt_steps(len(encoded), args.grad_accum, args.epochs)
    plan = build_batch_plan(len(encoded), args.grad_accum, args.epochs, args.seed)
    milestones = checkpoint_milestones(args.epochs, steps_per_epoch, total)
    if args.max_steps:
        plan = plan[: args.max_steps]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    val_before = evaluate_val(model, val_encoded, device, args.chunk_size)
    print(f"[step 0] val_nll={val_before['val_nll']:.4f} (untrained adapter = Base)", flush=True)
    best_nll, best_name = float("inf"), None
    checkpoints: list[dict[str, Any]] = []
    loop_metrics: list[dict[str, Any]] = []
    record_loop_metrics(loop_metrics, model, args.output_dir, name="step0", epoch_fraction=0.0, step=0)
    steps: list[dict[str, Any]] = []
    seen = 0
    started = time.perf_counter()
    model.train()
    torch.cuda.reset_peak_memory_stats()

    for step, batch in enumerate(plan, start=1):
        denom = max(1, sum(int(encoded[i]["valid_tokens"]) for i in batch))
        optimizer.zero_grad(set_to_none=True)
        batch_ce = 0.0
        for index in batch:
            example = encoded[index]
            ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
            ce, _ = chunked_token_ce(model, ids, example["labels"], chunk_size=args.chunk_size)
            (ce / denom).backward()
            batch_ce += float(ce.detach().item())
            del ids, ce
            seen += 1
            if seen % 16 == 0:
                torch.cuda.empty_cache()
                enforce_hw_safety(f"sft_looped32_s{step}", **HW_KWARGS)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        lr = cosine_lr_with_warmup(step - 1, total, args.lr, args.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 1e9
        steps.append({"step": step, "loss": batch_ce / denom, "grad_norm": grad_norm, "lr": lr, "peak_vram_gb": peak})
        print(
            f"[step {step}/{total}] loss={batch_ce / denom:.4f} grad_norm={grad_norm:.3f} "
            f"lr={lr:.2e} peak_VRAM={peak:.2f}GB ({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

        if step in milestones:
            name, fraction = milestones[step]
            enforce_hw_safety(f"sft_looped32_{name}", **HW_KWARGS)
            gates = save_checkpoint(model, tokenizer, args.output_dir / name)
            record_loop_metrics(loop_metrics, model, args.output_dir, name=name, epoch_fraction=fraction, step=step)
            torch.cuda.empty_cache()
            result = evaluate_val(model, val_encoded, device, args.chunk_size)
            torch.cuda.empty_cache()
            checkpoints.append({"name": name, "epoch_fraction": fraction, "step": step, "loop_gates": gates, **result})
            if result["val_nll"] < best_nll:
                best_nll, best_name = result["val_nll"], name
                save_checkpoint(model, tokenizer, args.output_dir / "best")
            print(
                f"[CKPT {name}] val_nll={result['val_nll']:.4f} best={best_name} "
                f"mean|tanh(gate)|={loop_metrics[-1]['mean_abs_gate']:.4f}",
                flush=True,
            )

    save_checkpoint(model, tokenizer, args.output_dir / "final")
    record_loop_metrics(
        loop_metrics, model, args.output_dir, name="final", epoch_fraction=args.epochs, step=len(plan)
    )
    if neftune is not None:
        neftune.remove()
    metrics = {
        "stage": "sft",
        "data": str(args.data),
        "buckets": buckets,
        "encoding": stats,
        "val_encoding": val_stats,
        "looped": {"num_layers": LOOPED_LAYERS, "init_gate": args.init_gate, "budget": matched_budget_report(args.lora_rank)},
        "lora": lora_config_kwargs(args),
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "opt_steps": len(plan),
        "val_before": val_before,
        "checkpoints": checkpoints,
        "best_val_ckpt": best_name,
        "loop_metrics": loop_metrics,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (args.output_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE SFT looped32: best={best_name} -> {args.output_dir}", flush=True)

    if args.export_gguf is not None:
        export_gguf(model, tokenizer, args.export_gguf, convert_dir=args.convert_dir)


def train_dpo(args: argparse.Namespace) -> None:
    pairs = load_dpo_pairs(args.data)
    if not (args.init_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"--init-adapter is not a PEFT adapter: {args.init_adapter}")
    verify_no_llama_servers()
    enforce_hw_safety("dpo_looped32_init", **HW_KWARGS)

    import torch

    torch.manual_seed(args.seed)
    device = _require_gpu()
    tokenizer = _load_tokenizer(args.model_id)
    encoded, dropped = encode_dpo_pairs(tokenizer, pairs, args.max_len)
    if not encoded or dropped > 0.1 * len(pairs):
        raise RuntimeError(f"DPO overflow: {dropped}/{len(pairs)} pairs exceed --max-len {args.max_len}")
    val_encoded: list[dict[str, Any]] = []
    if args.val_data.is_file():
        val_encoded, _ = encode_sft_rows(tokenizer, load_jsonl(args.val_data), args.max_len)

    model, _ = build_train_model(args, device)  # loads --init-adapter + loop gates, trainable
    val_before = evaluate_val(model, val_encoded, device, args.chunk_size) if val_encoded else None

    # Reference = the SFT adapter exactly as loaded, dropout off.
    model.eval()
    with torch.inference_mode():
        for example in encoded:
            for side in ("c", "r"):
                ids = torch.tensor([example[f"{side}_ids"]], dtype=torch.long, device=device)
                logp, n_tok = chunked_response_logps(model, ids, example[f"{side}_plen"], args.chunk_size)
                example[f"ref_{side}"] = float(logp.item())
                example[f"{side}_n"] = n_tok
    torch.cuda.empty_cache()

    # train() keeps gradient checkpointing active; dropout stays off so pi and ref match.
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    _, total = total_opt_steps(len(encoded), args.grad_accum, args.epochs)
    plan = build_batch_plan(len(encoded), args.grad_accum, args.epochs, args.seed)
    if args.max_steps:
        plan = plan[: args.max_steps]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loop_metrics: list[dict[str, Any]] = []
    record_loop_metrics(loop_metrics, model, args.output_dir, name="step0", epoch_fraction=0.0, step=0)
    steps: list[dict[str, Any]] = []
    started = time.perf_counter()

    for step, batch in enumerate(plan, start=1):
        optimizer.zero_grad(set_to_none=True)
        terms_list: list[dict[str, float]] = []
        for index in batch:
            example = encoded[index]
            c_ids = torch.tensor([example["c_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([example["r_ids"]], dtype=torch.long, device=device)
            pi_c, c_n = chunked_response_logps(model, c_ids, example["c_plen"], args.chunk_size)
            with torch.no_grad():
                probe, _ = chunked_response_logps(model, r_ids, example["r_plen"], args.chunk_size)
            terms = dpo_rpo_terms(
                float(pi_c.detach().item()), float(probe.item()), example["ref_c"], example["ref_r"],
                c_n, args.beta, args.rpo_alpha,
            )
            (pi_c * (terms["w_c"] / len(batch))).backward()
            del pi_c, c_ids
            pi_r, _ = chunked_response_logps(model, r_ids, example["r_plen"], args.chunk_size)
            (pi_r * (terms["w_r"] / len(batch))).backward()
            del pi_r, r_ids
            terms_list.append(terms)
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        lr = cosine_lr_with_warmup(step - 1, total, args.lr, args.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        mean = {k: sum(t[k] for t in terms_list) / len(terms_list) for k in ("loss", "dpo", "rpo", "delta")}
        accuracy = sum(t["delta"] > 0 for t in terms_list) / len(terms_list)
        steps.append({"step": step, "lr": lr, "acc": accuracy, **mean})
        if step == 1 or step % 5 == 0 or step == len(plan):
            print(
                f"[step {step}/{total}] loss={mean['loss']:.4f} dpo={mean['dpo']:.4f} rpo={mean['rpo']:.4f} "
                f"acc={accuracy:.2f} lr={lr:.2e} ({time.perf_counter() - started:.0f}s)",
                flush=True,
            )
        if step % 8 == 0:
            torch.cuda.empty_cache()
            enforce_hw_safety(f"dpo_looped32_s{step}", **HW_KWARGS)

    save_checkpoint(model, tokenizer, args.output_dir / "final")
    record_loop_metrics(loop_metrics, model, args.output_dir, name="final", epoch_fraction=args.epochs, step=len(plan))
    val_after = None
    if val_encoded:
        torch.cuda.empty_cache()
        val_after = evaluate_val(model, val_encoded, device, args.chunk_size)
    metrics = {
        "stage": "dpo",
        "data": str(args.data),
        "init_adapter": str(args.init_adapter),
        "init_gates": str(resolve_gates_path(args)),
        "looped": {"num_layers": LOOPED_LAYERS, "init_gate": args.init_gate, "budget": matched_budget_report(args.lora_rank)},
        "lora": lora_config_kwargs(args),
        "pairs": len(encoded),
        "dropped_overflow": dropped,
        "lr": args.lr,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "epochs": args.epochs,
        "val_before": val_before,
        "val_after": val_after,
        "loop_metrics": loop_metrics,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (args.output_dir / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE DPO looped32 -> {args.output_dir / 'final'} | val {val_before} -> {val_after}", flush=True)

    if args.export_gguf is not None:
        export_gguf(model, tokenizer, args.export_gguf, convert_dir=args.convert_dir)


def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Tokenize and plan on CPU only; also verifies the matched LoRA budget."""
    tokenizer = _load_tokenizer(args.model_id, local_only=True)
    report: dict[str, Any] = {"stage": args.stage, "data": str(args.data), "max_len": args.max_len}
    if args.stage == "sft":
        rows = load_jsonl(args.data)
        encoded, stats = encode_sft_rows(tokenizer, rows, args.max_len)
        report["encoding"] = stats
        if args.val_data.is_file():
            report["val_encoding"] = encode_sft_rows(tokenizer, load_jsonl(args.val_data), args.max_len)[1]
        lengths = sorted(len(e["input_ids"]) for e in encoded)
        report["buckets"] = dict(collections.Counter(r.get("bucket", "") for r in rows))
        report["supervised_tokens"] = sum(e["valid_tokens"] for e in encoded)
        n_examples = len(encoded)
    else:
        pairs = load_dpo_pairs(args.data)
        encoded, dropped = encode_dpo_pairs(tokenizer, pairs, args.max_len)
        report["pairs"] = len(encoded)
        report["dropped_overflow"] = dropped
        lengths = sorted(max(len(e["c_ids"]), len(e["r_ids"])) for e in encoded)
        n_examples = len(encoded)
    steps_per_epoch, total = total_opt_steps(n_examples, args.grad_accum, args.epochs)
    report.update(
        tokens_p50=lengths[len(lengths) // 2],
        tokens_max=lengths[-1],
        steps_per_epoch=steps_per_epoch,
        opt_steps=total,
        lora=lora_config_kwargs(args),
        matched_budget=matched_budget_report(args.lora_rank),
        looped_layers=LOOPED_LAYERS,
        init_gate=args.init_gate,
        lr=args.lr,
        epochs=args.epochs,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.data.is_file():
        raise FileNotFoundError(f"--data not found: {args.data}")
    if args.dry_run:
        print(json.dumps(dry_run(args), indent=2))
    elif args.stage == "sft":
        train_sft(args)
    else:
        train_dpo(args)


if __name__ == "__main__":
    main()
