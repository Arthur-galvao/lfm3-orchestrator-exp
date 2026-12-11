"""Pure-PyTorch chunked-CE BF16 LoRA Stage-1 Seed SFT trainer for RX 7600 8 GB (Windows ROCm).

Warm-starts directly from an existing PEFT LoRA adapter (default: `outputs/eggroll_v6_elitist/best`)
and runs low-VRAM chunked cross-entropy SFT (chunk=128 -> < 6.5 GB VRAM, zero trl/FSDP).
Prompt tokens (system + user + generation prefix) are masked from the loss; NLL is computed
strictly over the assistant `<think>` + answer + EOS tokens.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Quiet MIOpen heuristic spam and use fast conv selection on gfx1102
os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dpo_rpo_rocm import chunked_response_logps, encode_pair, load_jsonl  # noqa: E402
from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: E402


def build_sft_labels(full_ids: list[int], prompt_len: int) -> list[int]:
    """Mask prompt tokens [0:prompt_len] with -100 so loss applies strictly to response tokens."""
    if prompt_len < 0 or prompt_len >= len(full_ids):
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence len={len(full_ids)}")
    return [-100] * prompt_len + list(full_ids[prompt_len:])


def encode_sft_sample(
    tokenizer: Any,
    messages: list[dict[str, str]],
    response: str,
    max_len: int,
) -> dict[str, Any]:
    """Tokenize messages + target response and return input_ids, prompt_len, and masked labels."""
    full_ids, prompt_len = encode_pair(tokenizer, messages, response, max_len)
    labels = build_sft_labels(full_ids, prompt_len)
    return {
        "input_ids": full_ids,
        "prompt_len": prompt_len,
        "labels": labels,
    }


def cosine_lr_with_warmup(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    warmup = max(1, int(round(warmup_ratio * total_steps)))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def verify_no_llama_servers() -> dict[str, Any]:
    snap = read_hw_snapshot()
    count = int(snap.get("llama_server_count", 0))
    if count != 0:
        raise RuntimeError(
            f"Refusing to start GPU SFT while {count} llama-server process(es) are running; stop them first."
        )
    return snap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/eggroll_v6_elitist/best")
    parser.add_argument("--data", type=Path, default=ROOT / "data/train_stage1_seed.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sft_v7_stage1_seed")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=1280)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    verify_no_llama_servers()

    if not args.init_adapter.exists():
        raise FileNotFoundError(f"--init-adapter not found: {args.init_adapter}")
    if not args.data.exists():
        raise FileNotFoundError(f"--data not found: {args.data}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Device: {device} ({dev_name})", flush=True)

    tok_src = (
        str(args.init_adapter)
        if (args.init_adapter / "tokenizer.json").exists()
        else args.model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = load_jsonl(args.data)
    encoded: list[dict[str, Any]] = []
    for row in raw_rows:
        enc = encode_sft_sample(tokenizer, row["messages"], row["target"], args.max_len)
        enc["id"] = row.get("id", "")
        encoded.append(enc)

    if not encoded:
        raise RuntimeError(f"No samples encoded from {args.data}")

    max_toks = max(len(x["input_ids"]) for x in encoded)
    min_resp = min(len(x["input_ids"]) - x["prompt_len"] for x in encoded)
    print(f"Encoded {len(encoded)} samples (max_tokens={max_toks}, min_resp_tokens={min_resp})", flush=True)

    t_load = time.perf_counter()
    print(f"Loading base {args.model_id} + warm-start trainable LoRA {args.init_adapter}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model = model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    if device.type == "cuda":
        print(
            f"Loaded in {time.perf_counter() - t_load:.1f}s | VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )

    steps_per_epoch = max(1, math.ceil(len(encoded) / args.grad_accum))
    total_opt_steps = args.epochs * steps_per_epoch
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    pre_snap = enforce_hw_safety(
        "sft_e0_s0",
        max_ram_pct=88.0,
        cooldown_edge_c=82.0,
        abort_edge_c=90.0,
        max_vram_mb=7800.0,
    )

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    opt_step = 0
    total_samples_seen = 0
    t_train = time.perf_counter()
    epoch_metrics: list[dict[str, Any]] = []
    step_logs: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        order = list(range(len(encoded)))
        rng.shuffle(order)

        ep_loss_sum = 0.0
        ep_tokens = 0
        ep_grad_norms: list[float] = []
        last_lr = args.lr

        for b_start in range(0, len(order), args.grad_accum):
            batch_indices = order[b_start : b_start + args.grad_accum]
            denom = len(batch_indices)
            optimizer.zero_grad(set_to_none=True)
            batch_loss_sum = 0.0

            for idx in batch_indices:
                ex = encoded[idx]
                input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                total_logp, n_tok = chunked_response_logps(
                    model, input_ids, ex["prompt_len"], chunk_size=args.chunk_size
                )
                sample_loss = -total_logp / max(1, n_tok)
                (sample_loss / denom).backward()

                s_val = float(sample_loss.detach().item())
                ep_loss_sum += s_val
                batch_loss_sum += s_val
                ep_tokens += n_tok
                total_samples_seen += 1
                del input_ids, total_logp, sample_loss

                if total_samples_seen % 16 == 0:
                    enforce_hw_safety(
                        f"sft_e{ep}_s{opt_step}",
                        max_ram_pct=88.0,
                        cooldown_edge_c=82.0,
                        abort_edge_c=90.0,
                        max_vram_mb=7800.0,
                    )

            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            grad_norm = float(grad_norm_t.item() if hasattr(grad_norm_t, "item") else grad_norm_t)
            last_lr = cosine_lr_with_warmup(opt_step, total_opt_steps, args.lr, args.warmup_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = last_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            ep_grad_norms.append(grad_norm)
            batch_mean_loss = batch_loss_sum / denom
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            step_logs.append(
                {
                    "epoch": ep,
                    "step": opt_step,
                    "loss": round(batch_mean_loss, 5),
                    "grad_norm": round(grad_norm, 5),
                    "lr": last_lr,
                    "peak_vram_gb": round(peak_gb, 3),
                }
            )
            print(
                f"[ep {ep}/{args.epochs} | step {opt_step}/{total_opt_steps}] "
                f"loss={batch_mean_loss:.4f} grad_norm={grad_norm:.3f} lr={last_lr:.2e} "
                f"peak_VRAM={peak_gb:.2f}GB ({time.perf_counter() - t_train:.1f}s)",
                flush=True,
            )

        ep_snap = read_hw_snapshot()
        mean_ep_loss = ep_loss_sum / len(order)
        mean_gnorm = sum(ep_grad_norms) / max(1, len(ep_grad_norms))
        ep_elapsed = time.perf_counter() - ep_t0
        ep_entry = {
            "epoch": ep,
            "train_loss": round(mean_ep_loss, 5),
            "mean_grad_norm": round(mean_gnorm, 5),
            "max_grad_norm": round(max(ep_grad_norms), 5) if ep_grad_norms else 0.0,
            "lr": last_lr,
            "response_tokens": ep_tokens,
            "elapsed_s": round(ep_elapsed, 2),
            "hw": ep_snap,
        }
        epoch_metrics.append(ep_entry)
        print(
            f"[EPOCH {ep} SUMMARY] loss={mean_ep_loss:.4f} grad_norm={mean_gnorm:.3f} "
            f"lr={last_lr:.2e} RAM={ep_snap['ram_used_gb']:.2f}GB ({ep_snap['ram_pct']:.1f}%) "
            f"VRAM={ep_snap.get('vram_dedicated_mb')}MB GPU={ep_snap.get('gpu_edge_c')}C "
            f"({ep_elapsed:.1f}s)",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    src_tmpl = args.init_adapter / "chat_template.jinja"
    dst_tmpl = args.output_dir / "chat_template.jinja"
    if src_tmpl.exists() and not dst_tmpl.exists():
        shutil.copy2(src_tmpl, dst_tmpl)

    total_elapsed = time.perf_counter() - t_train
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    metrics_payload = {
        "model_id": args.model_id,
        "init_adapter": str(args.init_adapter),
        "data": str(args.data),
        "samples": len(encoded),
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "opt_steps": opt_step,
        "total_elapsed_s": round(total_elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "pre_hw": pre_snap,
        "epoch_metrics": epoch_metrics,
        "steps": step_logs,
    }
    (args.output_dir / "sft_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(
        f"DONE Stage-1 SFT in {total_elapsed:.1f}s | opt_steps={opt_step} | "
        f"peak_VRAM={peak_gb:.2f}GB | saved adapter + metrics to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
