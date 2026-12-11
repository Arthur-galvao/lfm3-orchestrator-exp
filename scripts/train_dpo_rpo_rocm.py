"""Pure-PyTorch chunked-CE DPO + RPO LoRA trainer for LFM3-1.7B on RX 7600 8 GB (Windows ROCm).

Zero trl/FSDP dependency. Key RX 7600 8 GB optimizations:
  1. Precomputes reference logprobs ONCE with LoRA disabled (zero second model copy, 2x faster).
  2. Chunked lm_head log-softmax (chunk=128 tokens) avoids materializing (1, T, 128000) fp32 logits -> peak VRAM < 6.5 GB!
  3. Starts from merged `soup_a25` + fresh LoRA r=16, DPO beta=0.1 + RPO NLL anchor on chosen (alpha=0.5).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Quiet MIOpen heuristic spam and use fast conv selection on gfx1102
os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: E402


def verify_no_llama_servers() -> dict[str, Any]:
    """Refuse to start GPU DPO+RPO if any llama-server process is still running."""
    snap = read_hw_snapshot()
    count = int(snap.get("llama_server_count", 0))
    if count != 0:
        raise RuntimeError(
            f"Refusing to start GPU DPO+RPO while {count} llama-server process(es) are running; stop them first."
        )
    return snap


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chat_template_str(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    *,
    preserve_thinking: bool = True,
) -> str:
    """Render chat messages as text, keeping or stripping `<think>` when supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            preserve_thinking=bool(preserve_thinking),
        )
    except TypeError:
        pass
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def _ends_with_eos(tokenizer: Any, token_ids: list[int]) -> bool:
    """True when `token_ids` already ends with EOS or `[EOS, '\\n']`."""
    eos = tokenizer.eos_token_id
    if eos is None or not token_ids:
        return False
    if token_ids[-1] == eos:
        return True
    if len(token_ids) >= 2 and token_ids[-2] == eos:
        nl_ids = list(tokenizer.encode("\n", add_special_tokens=False))
        if len(nl_ids) == 1 and token_ids[-1] == nl_ids[0]:
            return True
    return False


def encode_pair(
    tokenizer: Any,
    messages: list[dict[str, str]],
    response: str,
    max_len: int,
    drop_overflow: bool = True,
    preserve_thinking: bool = True,
) -> tuple[list[int], int] | None:
    prompt_str = chat_template_str(
        tokenizer, messages, True, preserve_thinking=preserve_thinking
    )
    resp = response
    if prompt_str.rstrip().endswith("<think>") and resp.lstrip().startswith("<think>"):
        idx = resp.find("<think>")
        resp = resp[idx + len("<think>") :]
    prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    resp_ids = list(tokenizer.encode(resp, add_special_tokens=False))
    eos = tokenizer.eos_token_id
    if eos is not None and not _ends_with_eos(tokenizer, resp_ids):
        resp_ids = resp_ids + [eos]
    full_ids = prompt_ids + resp_ids
    if len(full_ids) > max_len:
        if drop_overflow:
            return None
        full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids) - 1)
    return full_ids, prompt_len


def chunked_response_logps(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    chunk_size: int = 128,
) -> tuple[Any, int]:
    """Compute sum of response token log-probs WITHOUT full-vocab (1, T, V) fp32 logits."""
    import torch
    import torch.nn.functional as F

    # Run base transformer (without lm_head) to get last_hidden_state: (1, T, H)
    # Works for both PeftModel wrapping Lfm3ForCausalLM and plain Lfm3ForCausalLM.
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = base_causal.model
    lm_head = base_causal.lm_head

    # Need to go through PEFT wrappers on backbone layers -> calling backbone directly
    # preserves PEFT LoRA hooks because PEFT injects LoraLinear into backbone modules in place!
    outputs = backbone(input_ids=input_ids, use_cache=False)
    hidden = outputs.last_hidden_state  # (1, T, H)

    # Shift: position t predicts token t+1; response targets start at index prompt_len
    start = max(0, prompt_len - 1)
    seq_len = input_ids.shape[1]
    if start >= seq_len - 1:
        return hidden.sum() * 0.0, 1

    shift_hidden = hidden[0, start : seq_len - 1, :]  # (L, H)
    shift_targets = input_ids[0, start + 1 : seq_len]  # (L,)
    n_tok = int(shift_targets.shape[0])

    total_logp = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    for i in range(0, n_tok, chunk_size):
        h_chunk = shift_hidden[i : i + chunk_size]
        t_chunk = shift_targets[i : i + chunk_size]
        logits = lm_head(h_chunk).float()  # (C, V) — small chunk (~64 MB for C=128)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_logp = log_probs.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
        total_logp = total_logp + tok_logp.sum()

    return total_logp, n_tok


def discover_linear_targets(model: Any) -> list[str]:
    import torch.nn as nn

    names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf != "lm_head":
                names.add(leaf)
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/soup_a25")
    parser.add_argument("--train-pairs", type=Path, default=ROOT / "data/dpo_pairs_v4.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/dpo_rpo_v4")
    parser.add_argument("--merged-out", type=Path, default=None, help="Optional: also save merged BF16 model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps (e.g. 20 for smoke)")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=1536)
    parser.add_argument(
        "--drop-overflow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop pairs where chosen or rejected exceeds --max-len instead of silently slicing (default: True)",
    )
    parser.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep <think> blocks from history in the prompt (default: True). Use --no-preserve-thinking to match llama-server --no-reasoning-preserve byte-for-byte",
    )
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-half-epochs",
        action="store_true",
        default=False,
        help="On a 2-epoch run, also save ckpt_ep05/ckpt_ep10/ckpt_ep15 adapters and log per-half-epoch metrics (half_epochs) in dpo_metrics.json",
    )
    args = parser.parse_args()

    verify_no_llama_servers()
    enforce_hw_safety(
        "dpo_init",
        max_ram_pct=88.0,
        cooldown_edge_c=82.0,
        abort_edge_c=90.0,
        max_vram_mb=7800.0,
    )

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0 = time.perf_counter()
    print(f"Loading base {args.model_id} + merging init adapter {args.init_adapter}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    if args.init_adapter and args.init_adapter.exists():
        base = PeftModel.from_pretrained(base, str(args.init_adapter)).merge_and_unload()
    base = base.to(device)
    base.config.use_cache = False
    print(f"Loaded & merged in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    raw_pairs = load_jsonl(args.train_pairs)
    encoded: list[dict[str, Any]] = []
    dropped_overflow = 0
    for row in raw_pairs:
        c_res = encode_pair(
            tokenizer, row["messages"], row["chosen"], args.max_len,
            drop_overflow=args.drop_overflow, preserve_thinking=args.preserve_thinking,
        )
        r_res = encode_pair(
            tokenizer, row["messages"], row["rejected"], args.max_len,
            drop_overflow=args.drop_overflow, preserve_thinking=args.preserve_thinking,
        )
        if c_res is None or r_res is None:
            dropped_overflow += 1
            continue
        c_ids, c_plen = c_res
        r_ids, r_plen = r_res
        encoded.append(
            {
                "id": row["id"],
                "bucket": row.get("bucket", ""),
                "c_ids": c_ids,
                "c_plen": c_plen,
                "r_ids": r_ids,
                "r_plen": r_plen,
            }
        )
    if not encoded:
        raise RuntimeError(
            f"All {len(raw_pairs)} DPO+RPO pairs were dropped as overflow at max_len={args.max_len}"
        )
    max_t = max(max(len(x["c_ids"]), len(x["r_ids"])) for x in encoded)
    print(
        f"Encoded {len(encoded)} DPO+RPO pairs (kept={len(encoded)}, "
        f"dropped_overflow={dropped_overflow}, max_tokens={max_t})",
        flush=True,
    )

    # Phase 1: Precompute reference log-probs ONCE (zero grad, no LoRA yet -> exact soup_a25 ref!)
    print("Precomputing reference log-probs (soup_a25 baseline)...", flush=True)
    base.eval()
    t_ref = time.perf_counter()
    with torch.inference_mode():
        for i, ex in enumerate(encoded, start=1):
            c_t = torch.tensor([ex["c_ids"]], dtype=torch.long, device=device)
            r_t = torch.tensor([ex["r_ids"]], dtype=torch.long, device=device)
            ref_c, c_n = chunked_response_logps(base, c_t, ex["c_plen"], args.chunk_size)
            ref_r, r_n = chunked_response_logps(base, r_t, ex["r_plen"], args.chunk_size)
            ex["ref_c"] = float(ref_c.item())
            ex["ref_r"] = float(ref_r.item())
            ex["c_n"] = c_n
            ex["r_n"] = r_n
            if i % 80 == 0 or i == len(encoded):
                print(f"  ref logps {i}/{len(encoded)} ({time.perf_counter()-t_ref:.1f}s)", flush=True)
    torch.cuda.empty_cache()

    # Phase 2: Attach fresh LoRA r=16 + gradient checkpointing
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = discover_linear_targets(base)
    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        ),
    )
    model.print_trainable_parameters()

    total_micro = len(encoded) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    def lr_for_step(step: int) -> float:
        warmup = max(2, int(0.08 * total_opt_steps))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    print(
        f"Starting DPO+RPO training: epochs={args.epochs}, pairs={len(encoded)}, "
        f"grad_accum={args.grad_accum}, opt_steps={total_opt_steps}, lr={args.lr}, beta={args.beta}, rpo_alpha={args.rpo_alpha}",
        flush=True,
    )

    model.train()
    torch.cuda.reset_peak_memory_stats()
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    running_dpo = 0.0
    running_rpo = 0.0
    running_margin = 0.0
    running_acc = 0.0
    running_chosen_logp = 0.0
    running_rejected_logp = 0.0
    epoch_metrics: list[dict[str, Any]] = []
    half_metrics: list[dict[str, Any]] = []
    seg_size = max(1, (len(encoded) + 1) // 2)
    seg_loss = seg_dpo = seg_rpo = seg_margin = seg_acc = 0.0
    seg_chosen_logp = seg_rejected_logp = 0.0
    seg_n = 0

    def _seg_snapshot(stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "mean_loss": seg_loss / max(1, seg_n),
            "mean_dpo_loss": seg_dpo / max(1, seg_n),
            "mean_rpo_nll": seg_rpo / max(1, seg_n),
            "mean_margin": seg_margin / max(1, seg_n),
            "mean_chosen_logp": seg_chosen_logp / max(1, seg_n),
            "mean_rejected_logp": seg_rejected_logp / max(1, seg_n),
            "acc": seg_acc / max(1, seg_n),
            "n_pairs": seg_n,
        }

    def _reset_seg() -> None:
        nonlocal seg_loss, seg_dpo, seg_rpo, seg_margin, seg_acc
        nonlocal seg_chosen_logp, seg_rejected_logp, seg_n
        seg_loss = seg_dpo = seg_rpo = seg_margin = seg_acc = 0.0
        seg_chosen_logp = seg_rejected_logp = 0.0
        seg_n = 0

    def _write_metrics_file(final: bool = False) -> None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epochs": epoch_metrics,
            "preserve_thinking": args.preserve_thinking,
            "beta": args.beta,
            "rpo_alpha": args.rpo_alpha,
            "lr": args.lr,
            "n_pairs_encoded": len(encoded),
            "n_pairs_raw": len(raw_pairs),
            "dropped_overflow": dropped_overflow,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        if args.save_half_epochs:
            payload["half_epochs"] = half_metrics
        if final:
            payload["overall"] = {
                "mean_loss": running_loss / max(1, micro_step),
                "mean_dpo_loss": running_dpo / max(1, micro_step),
                "mean_rpo_nll": running_rpo / max(1, micro_step),
                "mean_margin": running_margin / max(1, micro_step),
                "mean_chosen_logp": running_chosen_logp / max(1, micro_step),
                "mean_rejected_logp": running_rejected_logp / max(1, micro_step),
                "acc": running_acc / max(1, micro_step),
                "pairs_seen": micro_step,
            }
            payload["opt_steps"] = opt_step
        (args.output_dir / "dpo_metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )

    def _save_adapter(dirname: str) -> None:
        d = args.output_dir / dirname
        print(f"Saving adapter -> {d}", flush=True)
        model.save_pretrained(str(d))
        tokenizer.save_pretrained(str(d))

    t_train = time.perf_counter()
    stop_now = False

    import random

    rng = random.Random(args.seed)
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, args.epochs + 1):
        ep_loss = ep_dpo = ep_rpo = ep_margin = ep_acc = 0.0
        ep_chosen_logp = ep_rejected_logp = 0.0
        ep_n = 0
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for idx in order:
            ex = encoded[idx]
            c_t = torch.tensor([ex["c_ids"]], dtype=torch.long, device=device)
            r_t = torch.tensor([ex["r_ids"]], dtype=torch.long, device=device)

            # Separate backward passes for chosen & rejected to halve activation VRAM on 8 GB RX 7600!
            # First get detached values to compute exact DPO scalar derivative dL/d(pi_c) and dL/d(pi_r):
            # L = -log(sigmoid(beta * delta)) + rpo_alpha * (-pi_c / c_n)
            # where delta = (pi_c - ref_c) - (pi_r - ref_r)
            # Let's run chosen forward, compute pi_c; run rejected forward, compute pi_r; wait —
            # With gradient checkpointing + chunked CE, let's compute exact analytical chain rule
            # so only ONE sequence's activations live in VRAM at a time!
            pi_c_t, c_n = chunked_response_logps(model, c_t, ex["c_plen"], args.chunk_size)
            pi_c_val = float(pi_c_t.detach().item())
            # We need pi_r_val to compute exact sigmoid weight before backward:
            # Evaluate pi_r_val in no_grad? No, even cleaner: run pi_r forward+backward with exact weight!
            with torch.no_grad():
                pi_r_probe, _ = chunked_response_logps(model, r_t, ex["r_plen"], args.chunk_size)
                pi_r_val = float(pi_r_probe.item())

            delta = (pi_c_val - ex["ref_c"]) - (pi_r_val - ex["ref_r"])
            # Exact gradients of L w.r.t. pi_c and pi_r:
            # d(dpo)/d(delta) = -beta * sigmoid(-beta * delta)
            sig_neg = float(torch.sigmoid(torch.tensor(-args.beta * delta)).item())
            d_dpo_d_delta = -args.beta * sig_neg
            w_c = (d_dpo_d_delta - (args.rpo_alpha / max(1, c_n))) / args.grad_accum
            w_r = (-d_dpo_d_delta) / args.grad_accum

            # Backward pass 1: chosen ONLY (frees chosen graph immediately!)
            (pi_c_t * w_c).backward()
            del pi_c_t, c_t

            # Backward pass 2: rejected ONLY (with grad, frees rejected graph immediately!)
            pi_r_t, _ = chunked_response_logps(model, r_t, ex["r_plen"], args.chunk_size)
            (pi_r_t * w_r).backward()
            del pi_r_t, r_t

            dpo_val = -math.log(max(1e-12, 1.0 - sig_neg))
            rpo_val = -pi_c_val / max(1, c_n)
            tot_val = dpo_val + args.rpo_alpha * rpo_val

            running_loss += tot_val
            running_dpo += dpo_val
            running_rpo += rpo_val
            running_margin += args.beta * delta
            running_acc += 1.0 if delta > 0 else 0.0
            running_chosen_logp += pi_c_val
            running_rejected_logp += pi_r_val
            ep_loss += tot_val
            ep_dpo += dpo_val
            ep_rpo += rpo_val
            ep_margin += args.beta * delta
            ep_acc += 1.0 if delta > 0 else 0.0
            ep_chosen_logp += pi_c_val
            ep_rejected_logp += pi_r_val
            ep_n += 1
            micro_step += 1
            seg_loss += tot_val
            seg_dpo += dpo_val
            seg_rpo += rpo_val
            seg_margin += args.beta * delta
            seg_acc += 1.0 if delta > 0 else 0.0
            seg_chosen_logp += pi_c_val
            seg_rejected_logp += pi_r_val
            seg_n += 1
            if args.save_half_epochs and seg_n >= seg_size and ep_n < len(encoded):
                _stage = "ep05" if ep == 1 else "ep15"
                _rec = _seg_snapshot(_stage)
                half_metrics.append(_rec)
                print(f"[half {_stage}] margin={_rec['mean_margin']:+.4f} acc={_rec['acc']:.4f} loss={_rec['mean_loss']:.4f} n={_rec['n_pairs']}", flush=True)
                _save_adapter(f"ckpt_{_stage}")
                _reset_seg()
                _write_metrics_file()

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                cur_lr = lr_for_step(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    denom = micro_step
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9
                    elapsed = time.perf_counter() - t_train
                    print(
                        f"[ep {ep} | step {opt_step}/{total_opt_steps}] "
                        f"loss={running_loss/denom:.4f} (dpo={running_dpo/denom:.4f}, rpo={running_rpo/denom:.4f}) "
                        f"margin={running_margin/denom:+.3f} acc={running_acc/denom:.3f} "
                        f"lr={cur_lr:.2e} peak_VRAM={peak_gb:.2f}GB ({elapsed:.1f}s)",
                        flush=True,
                    )

                if opt_step % 12 == 0:
                    torch.cuda.empty_cache()
                    enforce_hw_safety(
                        f"dpo_e{ep}_s{opt_step}",
                        max_ram_pct=88.0,
                        cooldown_edge_c=82.0,
                        abort_edge_c=90.0,
                        max_vram_mb=7800.0,
                    )

                if args.max_steps > 0 and opt_step >= args.max_steps:
                    stop_now = True
                    break
        if ep_n > 0:
            ep_rec = {
                "epoch": ep,
                "mean_loss": ep_loss / ep_n,
                "mean_dpo_loss": ep_dpo / ep_n,
                "mean_rpo_nll": ep_rpo / ep_n,
                "mean_margin": ep_margin / ep_n,
                "mean_chosen_logp": ep_chosen_logp / ep_n,
                "mean_rejected_logp": ep_rejected_logp / ep_n,
                "acc": ep_acc / ep_n,
                "n_pairs": ep_n,
            }
            epoch_metrics.append(ep_rec)
            print(
                f"[epoch {ep} end] mean_margin={ep_rec['mean_margin']:+.4f} "
                f"mean_chosen_logp={ep_rec['mean_chosen_logp']:.4f} "
                f"mean_rejected_logp={ep_rec['mean_rejected_logp']:.4f} "
                f"acc={ep_rec['acc']:.4f} loss={ep_rec['mean_loss']:.4f}",
                flush=True,
            )
            if args.save_half_epochs and seg_n > 0 and not stop_now:
                _stage = "ep10" if ep == 1 else "ep20"
                _rec = _seg_snapshot(_stage)
                half_metrics.append(_rec)
                print(f"[half {_stage}] margin={_rec['mean_margin']:+.4f} acc={_rec['acc']:.4f} loss={_rec['mean_loss']:.4f} n={_rec['n_pairs']}", flush=True)
                if ep == 1 and args.epochs >= 2:
                    _save_adapter("ckpt_ep10")
                _reset_seg()
            elif args.save_half_epochs:
                _reset_seg()
            _write_metrics_file()
            if ep == 1 and args.epochs >= 2 and not stop_now and not args.save_half_epochs:
                ep1_dir = args.output_dir / "ckpt_ep1"
                print(f"Saving intermediate ckpt_ep1 adapter -> {ep1_dir}", flush=True)
                model.save_pretrained(str(ep1_dir))
                tokenizer.save_pretrained(str(ep1_dir))
        if stop_now:
            break

    # Flush leftover gradients if epoch ended mid-accum
    if not stop_now and (micro_step % args.grad_accum != 0):
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    _write_metrics_file(final=True)
    print(
        f"DONE DPO+RPO in {time.perf_counter()-t_train:.1f}s | steps={opt_step} | "
        f"peak_VRAM={peak_gb:.2f} GB | saved adapter to {final_dir}",
        flush=True,
    )

    if args.merged_out is not None:
        print(f"Merging LoRA into BF16 weights -> {args.merged_out}...", flush=True)
        model.eval()
        merged = model.merge_and_unload().to("cpu")
        args.merged_out.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(args.merged_out), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merged_out))
        print(f"Saved merged BF16 model to {args.merged_out}", flush=True)


if __name__ == "__main__":
    main()
