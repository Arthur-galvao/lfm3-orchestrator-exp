#!/usr/bin/env python3
"""Exec-v22 anti-lobotomy trainer for LFM3-1.7B on RX 7600 8 GB (Windows ROCm).

  --stage sft   Fresh LoRA r=16 alpha=32, lr 8e-5 cosine, 1.5 epochs, assistant-only
                token-weighted CE, checkpoint + validation every 0.5 epoch, best-val copy.
  --stage dpo   Continues the SFT adapter (--init-adapter) with DPO + RPO
                (beta 0.1, rpo_alpha 0.5, lr 1.5e-5, 1 epoch). Reference log-probs are
                those of the SFT adapter before any update, so the output is still ONE
                r=16 adapter on the Base model.
  --dry-run     Tokenizer only: encode, report lengths and the schedule. No model, no GPU.

Importing this module never touches torch or the GPU. The ROCm idioms (use_kernels=False,
BF16, gradient checkpointing, chunked lm_head, hw_guard) come from the v20 / DPO trainers.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dpo_rpo_rocm import chunked_response_logps, encode_pair, load_jsonl  # noqa: E402
from scripts.train_sft_v20_rocm import (  # noqa: E402
    HW_KWARGS,
    LORA_TARGET_MODULES,
    build_train_model,
    chunked_token_ce,
    cosine_lr_with_warmup,
    encode_sft_dataset,
    evaluate_val,
    milestone_step,
    register_neftune_hook,
    save_ckpt,
    verify_no_llama_servers,
)
from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import enforce_hw_safety  # noqa: E402

DATA_DIR = ROOT / "data" / "v22"
STAGE_DEFAULTS: dict[str, dict[str, Any]] = {
    "sft": {
        "data": DATA_DIR / "train_exec_v22_sft.jsonl",
        "output_dir": ROOT / "outputs" / "sft_exec_v22",
        "init_adapter": None,
        "lr": 8e-5,
        "epochs": 1.5,
        "grad_accum": 8,  # ~600 rows: 16 would leave only ~60 optimizer steps
        "weight_decay": 0.05,
        "warmup_ratio": 0.08,
    },
    "dpo": {
        "data": DATA_DIR / "train_exec_v22_dpo.jsonl",
        "output_dir": ROOT / "outputs" / "dpo_exec_v22",
        "init_adapter": ROOT / "outputs" / "sft_exec_v22" / "best",
        "lr": 1.5e-5,
        "epochs": 1.0,
        "grad_accum": 4,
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
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--neftune-alpha", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.5)
    parser.add_argument("--max-len", type=int, default=2560)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke run: stop after N optimizer steps")
    parser.add_argument("--allow-no-replay", action="store_true", help="SFT without any base_replay rows")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    for key, value in STAGE_DEFAULTS[args.stage].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.epochs <= 0:
        raise SystemExit("--epochs must be > 0")
    return args


def lora_config_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(LORA_TARGET_MODULES),
    }


# ---------------------------------------------------------------------------
# Schedule (fractional epochs)
# ---------------------------------------------------------------------------
def total_opt_steps(n_rows: int, grad_accum: int, epochs: float) -> tuple[int, int]:
    """(steps_per_epoch, total_steps) for a possibly fractional number of epochs."""
    steps_per_epoch = max(1, math.ceil(n_rows / grad_accum))
    return steps_per_epoch, max(1, math.ceil(epochs * steps_per_epoch - 1e-9))


def build_batch_plan(n_rows: int, grad_accum: int, epochs: float, seed: int) -> list[list[int]]:
    """Optimizer-step batches: a freshly shuffled pass per epoch, cut at the fractional end."""
    _, total = total_opt_steps(n_rows, grad_accum, epochs)
    rng = random.Random(seed)
    plan: list[list[int]] = []
    while len(plan) < total:
        order = list(range(n_rows))
        rng.shuffle(order)
        plan.extend(order[i : i + grad_accum] for i in range(0, n_rows, grad_accum))
    return plan[:total]


def checkpoint_milestones(epochs: float, steps_per_epoch: int, total: int) -> dict[int, tuple[str, float]]:
    """{opt_step: (name, epoch_fraction)} every 0.5 epoch, always including the last step."""
    fractions = [i / 2 for i in range(1, int(epochs * 2 + 1e-9) + 1)]
    if not fractions or abs(fractions[-1] - epochs) > 1e-9:
        fractions.append(epochs)
    milestones: dict[int, tuple[str, float]] = {}
    for fraction in fractions:
        step = min(total, milestone_step(fraction, steps_per_epoch))
        milestones[step] = (f"ckpt_ep{fraction:g}" if fraction % 0.5 else f"ckpt_ep{fraction:.1f}", fraction)
    return milestones


# ---------------------------------------------------------------------------
# Data (pure CPU)
# ---------------------------------------------------------------------------
def encode_sft_rows(tokenizer: Any, rows: list[dict[str, Any]], max_len: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assistant-only labels on every assistant turn; over-length rows are dropped, not cut."""
    return encode_sft_dataset(tokenizer, rows, max_len, supervise_all_assistant_turns=True)


def load_dpo_pairs(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    for row in rows:
        missing = [k for k in ("id", "messages", "chosen", "rejected") if not row.get(k)]
        if missing:
            raise ValueError(f"DPO row {row.get('id')!r} is missing {missing}")
        if row["chosen"] == row["rejected"]:
            raise ValueError(f"DPO row {row['id']!r} has identical chosen and rejected")
        if row["messages"][-1]["role"] != "user":
            raise ValueError(f"DPO row {row['id']!r} prompt must end with a user message")
    return rows


def encode_dpo_pairs(tokenizer: Any, rows: list[dict[str, Any]], max_len: int) -> tuple[list[dict[str, Any]], int]:
    encoded: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        chosen = encode_pair(tokenizer, row["messages"], row["chosen"], max_len)
        rejected = encode_pair(tokenizer, row["messages"], row["rejected"], max_len)
        if chosen is None or rejected is None:
            dropped += 1
            continue
        encoded.append(
            {
                "id": row["id"],
                "bucket": row.get("bucket", ""),
                "c_ids": chosen[0],
                "c_plen": chosen[1],
                "r_ids": rejected[0],
                "r_plen": rejected[1],
            }
        )
    return encoded, dropped


def dpo_rpo_terms(
    pi_c: float,
    pi_r: float,
    ref_c: float,
    ref_r: float,
    c_n: int,
    beta: float,
    rpo_alpha: float,
) -> dict[str, float]:
    """L = -log sigmoid(beta*delta) + rpo_alpha * (-pi_c / c_n), with analytic dL/dpi.

    The derivatives let chosen and rejected be back-propagated one at a time on 8 GB.
    """
    delta = (pi_c - ref_c) - (pi_r - ref_r)
    x = beta * delta
    sig_neg = 1.0 / (1.0 + math.exp(x)) if x < 0 else math.exp(-x) / (1.0 + math.exp(-x))
    dpo = math.log1p(math.exp(-x)) if x > 0 else -x + math.log1p(math.exp(x))
    rpo = -pi_c / max(1, c_n)
    d_delta = -beta * sig_neg
    return {
        "delta": delta,
        "dpo": dpo,
        "rpo": rpo,
        "loss": dpo + rpo_alpha * rpo,
        "w_c": d_delta - rpo_alpha / max(1, c_n),
        "w_r": -d_delta,
    }


# ---------------------------------------------------------------------------
# Training (GPU)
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
    enforce_hw_safety("sft_v22_init", **HW_KWARGS)

    import torch

    torch.manual_seed(args.seed)
    device = _require_gpu()
    tokenizer = _load_tokenizer(args.model_id)
    encoded, stats = encode_sft_rows(tokenizer, raw_rows, args.max_len)
    val_encoded, val_stats = encode_sft_rows(tokenizer, load_jsonl(args.val_data), args.max_len)
    print(f"train={stats} val={val_stats} buckets={buckets}", flush=True)

    args.init_adapter = None  # SFT always starts from a fresh r=16 adapter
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
                enforce_hw_safety(f"sft_v22_s{step}", **HW_KWARGS)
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
            enforce_hw_safety(f"sft_v22_{name}", **HW_KWARGS)
            save_ckpt(model, tokenizer, args.output_dir / name)
            torch.cuda.empty_cache()
            result = evaluate_val(model, val_encoded, device, args.chunk_size)
            torch.cuda.empty_cache()
            checkpoints.append({"name": name, "epoch_fraction": fraction, "step": step, **result})
            if result["val_nll"] < best_nll:
                best_nll, best_name = result["val_nll"], name
                save_ckpt(model, tokenizer, args.output_dir / "best")
            print(f"[CKPT {name}] val_nll={result['val_nll']:.4f} best={best_name}", flush=True)

    save_ckpt(model, tokenizer, args.output_dir / "final")
    if neftune is not None:
        neftune.remove()
    metrics = {
        "stage": "sft",
        "data": str(args.data),
        "buckets": buckets,
        "encoding": stats,
        "val_encoding": val_stats,
        "lora": lora_config_kwargs(args),
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "opt_steps": len(plan),
        "val_before": val_before,
        "checkpoints": checkpoints,
        "best_val_ckpt": best_name,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (args.output_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE SFT v22: best={best_name} -> {args.output_dir}", flush=True)


def train_dpo(args: argparse.Namespace) -> None:
    pairs = load_dpo_pairs(args.data)
    if not (args.init_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"--init-adapter is not a PEFT adapter: {args.init_adapter}")
    verify_no_llama_servers()
    enforce_hw_safety("dpo_v22_init", **HW_KWARGS)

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

    model, _ = build_train_model(args, device)  # loads --init-adapter as trainable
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
            enforce_hw_safety(f"dpo_v22_s{step}", **HW_KWARGS)

    save_ckpt(model, tokenizer, args.output_dir / "final")
    val_after = None
    if val_encoded:
        torch.cuda.empty_cache()
        val_after = evaluate_val(model, val_encoded, device, args.chunk_size)
    metrics = {
        "stage": "dpo",
        "data": str(args.data),
        "init_adapter": str(args.init_adapter),
        "pairs": len(encoded),
        "dropped_overflow": dropped,
        "lr": args.lr,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "epochs": args.epochs,
        "val_before": val_before,
        "val_after": val_after,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (args.output_dir / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"DONE DPO v22 -> {args.output_dir / 'final'} | val {val_before} -> {val_after}", flush=True)


def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Tokenize and plan on CPU only."""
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
