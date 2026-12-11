"""Upgraded high-rank LoRA SFT trainer for LFM3-1.7B on RX 7600 8 GB (Windows ROCm).

Preserves the working ROCm 7.2 / PyTorch 2.12 idioms of `train_stage1_sft_rocm.py`
(`use_kernels=False`, BF16, gradient checkpointing, chunked lm_head CE with chunk=128,
hw_guard safety checks) and adds:

  1. Fresh high-rank LoRA (r=64, alpha=128) or optional warm-start via --init-adapter.
  2. Overflow FILTERING (never silent truncation) + correct assistant-only masking for
     both `target`-style rows and native multi-turn `messages` rows.
  3. Token-weighted batch loss: the summed CE of every micro-batch sample is divided by
     the PRE-COUNTED total number of supervised tokens of the whole grad_accum group.
  4. NEFTune embedding noise (train-mode only, automatically off in model.eval()).
  5. 0.5-epoch PEFT checkpoints + stratified held-out validation NLL/PPL, best-val
     tracking, resume via --init-adapter and full hardware safety enforcement.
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

# Quiet MIOpen heuristic spam and use fast conv selection on gfx1102 (as in stage1/DPO).
os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dpo_rpo_rocm import load_jsonl  # noqa: E402
from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: E402

LORA_TARGET_MODULES: list[str] = [
    "w1",
    "w2",
    "w3",
    "in_proj",
    "o_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "gate_proj",
]
HW_KWARGS: dict[str, float] = {
    "max_ram_pct": 88.0,
    "cooldown_edge_c": 82.0,
    "abort_edge_c": 90.0,
    "max_vram_mb": 7800.0,
}
MAX_OVERFLOW_RATIO = 0.10


# ---------------------------------------------------------------------------
# Hardware / resume safety
# ---------------------------------------------------------------------------
def verify_no_llama_servers() -> dict[str, Any]:
    """Refuse to start GPU SFT while any llama-server process is still running."""
    snap = read_hw_snapshot()
    count = int(snap.get("llama_server_count", 0))
    if count != 0:
        raise RuntimeError(
            f"Refusing to start GPU SFT while {count} llama-server process(es) are running; stop them first."
        )
    return snap


# ---------------------------------------------------------------------------
# Tokenization / masking helpers (pure CPU, deterministic)
# ---------------------------------------------------------------------------
def chat_template_str(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    *,
    preserve_thinking: bool = False,
) -> str:
    """Render a chat prompt as text; tokenization is always done by `tokenizer.encode`."""
    if preserve_thinking:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                preserve_thinking=True,
            )
        except TypeError:
            pass
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def encode_text(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _ends_with_eos(tokenizer: Any, token_ids: list[int]) -> bool:
    """True when `token_ids` already ends with EOS or `[EOS, '\\n']`."""
    eos = tokenizer.eos_token_id
    if eos is None or not token_ids:
        return False
    if token_ids[-1] == eos:
        return True
    if len(token_ids) >= 2 and token_ids[-2] == eos:
        nl_ids = encode_text(tokenizer, "\n")
        if len(nl_ids) == 1 and token_ids[-1] == nl_ids[0]:
            return True
    return False


def build_sft_labels(full_ids: list[int], prompt_len: int) -> list[int]:
    """Mask prompt tokens [0:prompt_len] with -100 so loss applies to response tokens only."""
    if prompt_len < 0 or prompt_len >= len(full_ids):
        raise ValueError(f"Invalid prompt_len={prompt_len} for sequence len={len(full_ids)}")
    return [-100] * prompt_len + list(full_ids[prompt_len:])


def count_supervised_tokens(labels: list[int] | Any) -> int:
    """Number of labels that contribute to the loss (token t is predicted from hidden t-1)."""
    return sum(1 for lab in list(labels)[1:] if int(lab) != -100)


def encode_sft_sample(
    tokenizer: Any,
    messages: list[dict[str, str]],
    target: str,
    max_len: int,
) -> dict[str, Any]:
    """`target`-style row: supervise ONLY the target response, mask all prompt/history."""
    prompt_str = chat_template_str(tokenizer, messages, True)
    resp = target
    if prompt_str.rstrip().endswith("<think>") and resp.lstrip().startswith("<think>"):
        idx = resp.find("<think>")
        resp = resp[idx + len("<think>") :]
    prompt_ids = encode_text(tokenizer, prompt_str)
    resp_ids = encode_text(tokenizer, resp)
    eos = tokenizer.eos_token_id
    if eos is not None and (not resp_ids or resp_ids[-1] != eos):
        resp_ids = resp_ids + [eos]
    full_ids = prompt_ids + resp_ids
    prompt_len = min(len(prompt_ids), len(full_ids) - 1)
    labels = build_sft_labels(full_ids, prompt_len)
    return {
        "input_ids": full_ids,
        "prompt_len": prompt_len,
        "labels": labels,
        "valid_tokens": count_supervised_tokens(labels),
        "supervision": "target",
    }


def encode_multiturn_sample(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_len: int,
    supervise_all: bool = True,
) -> dict[str, Any]:
    """Native multi-turn row (no `target`): mask system/user, supervise assistant replies.

    Uses `preserve_thinking=True` so intermediate assistant `<think>` blocks are kept
    consistently across `full_str` and every prefix slice `messages[:i]` / `messages[:i+1]`,
    preventing label spillover into subsequent user / `<memo_response>` turns.
    """
    full_str = chat_template_str(tokenizer, messages, False, preserve_thinking=True)
    full_ids = encode_text(tokenizer, full_str)
    eos = tokenizer.eos_token_id
    if eos is not None and not _ends_with_eos(tokenizer, full_ids):
        full_ids = full_ids + [eos]
    if len(full_ids) < 2:
        raise ValueError(f"Multi-turn sample too short: {full_ids}")

    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_indices:
        raise ValueError("Multi-turn row without `target` has no assistant messages")

    nl_ids = encode_text(tokenizer, "\n")
    single_nl = nl_ids[0] if len(nl_ids) == 1 else None

    labels = [-100] * len(full_ids)
    selected = assistant_indices if supervise_all else assistant_indices[-1:]
    for i in selected:
        prefix_ids = encode_text(
            tokenizer, chat_template_str(tokenizer, messages[:i], True, preserve_thinking=True)
        )
        through_ids = encode_text(
            tokenizer, chat_template_str(tokenizer, messages[: i + 1], False, preserve_thinking=True)
        )
        common = 0
        while common < min(len(prefix_ids), len(through_ids)) and prefix_ids[common] == through_ids[common]:
            common += 1
        end = min(len(through_ids), len(full_ids))
        # Trim trailing formatting newline after <|im_end|> so supervision ends cleanly at EOS.
        if (
            eos is not None
            and single_nl is not None
            and end - common >= 2
            and full_ids[end - 1] == single_nl
            and full_ids[end - 2] == eos
        ):
            end -= 1
        if end > common:
            labels[common:end] = full_ids[common:end]

    if messages[-1].get("role") == "assistant" and eos is not None:
        if full_ids[-1] == eos:
            labels[-1] = eos
        elif len(full_ids) >= 2 and full_ids[-2] == eos and single_nl is not None and full_ids[-1] == single_nl:
            labels[-2] = eos

    return {
        "input_ids": full_ids,
        "prompt_len": 0,  # unused: multi-turn supervision is driven by `labels`
        "labels": labels,
        "valid_tokens": count_supervised_tokens(labels),
        "supervision": "multiturn_all" if supervise_all else "multiturn_last",
    }


def encode_sft_dataset(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_len: int,
    supervise_all_assistant_turns: bool = True,
    max_overflow_ratio: float = MAX_OVERFLOW_RATIO,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Encode every row and DROP (never truncate) rows whose token count exceeds max_len.

    Aborts with ValueError when the overflow fraction exceeds `max_overflow_ratio`
    (default 10%) so data/tokenizer bugs are caught loudly instead of silently.
    """
    encoded: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        messages = row.get("messages")
        if not messages:
            raise ValueError(f"Row {row.get('id', '')!r} has no messages")
        if row.get("target") is not None:
            ex = encode_sft_sample(tokenizer, messages, row["target"], max_len)
        else:
            row_supervise_all = (
                False if row.get("supervise_last_assistant_only") else supervise_all_assistant_turns
            )
            ex = encode_multiturn_sample(
                tokenizer, messages, max_len, supervise_all=row_supervise_all
            )
        if len(ex["input_ids"]) > max_len:
            dropped += 1
            continue
        ex["id"] = row.get("id", "")
        encoded.append(ex)

    total = len(rows)
    ratio = dropped / total if total else 0.0
    stats = {
        "total_rows": total,
        "kept_rows": len(encoded),
        "dropped_overflow_rows": dropped,
        "overflow_ratio": round(ratio, 6),
        "max_len": max_len,
    }
    if ratio > max_overflow_ratio:
        raise ValueError(
            f"Overflow ratio {ratio:.3%} ({dropped}/{total} rows > {max_len} tokens) "
            f"exceeds the {max_overflow_ratio:.1%} limit; fix the dataset or raise --max-len"
        )
    return encoded, stats


# ---------------------------------------------------------------------------
# Memory-safe chunked token CE (same idiom as DPO chunked_response_logps)
# ---------------------------------------------------------------------------
def chunked_token_ce(
    model: Any,
    input_ids: Any,
    labels: list[int] | Any,
    chunk_size: int = 128,
) -> tuple[Any, int]:
    """Summed token CE over supervised positions, WITHOUT materializing (1,T,V) fp32 logits.

    Returns (sum_ce_tensor, n_tok). The caller divides by the pre-counted token total of
    the whole grad_accum group before .backward() to get exact token-weighted gradients.
    """
    import torch
    import torch.nn.functional as F

    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = base_causal.model
    lm_head = base_causal.lm_head

    outputs = backbone(input_ids=input_ids, use_cache=False)
    hidden = outputs.last_hidden_state  # (1, T, H)

    seq_len = int(input_ids.shape[1])
    positions = [t for t in range(1, seq_len) if int(labels[t]) != -100]
    n_tok = len(positions)
    if n_tok == 0:
        return hidden.sum() * 0.0, 0

    shift_hidden = hidden[0, [t - 1 for t in positions], :]  # (N, H)
    shift_targets = input_ids[0, positions]  # (N,)

    total_ce = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    for i in range(0, n_tok, chunk_size):
        h_chunk = shift_hidden[i : i + chunk_size]
        t_chunk = shift_targets[i : i + chunk_size]
        logits = lm_head(h_chunk).float()  # (C, V) -- ~64 MB for C=128
        log_probs = F.log_softmax(logits, dim=-1)
        tok_logp = log_probs.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
        total_ce = total_ce - tok_logp.sum()
    return total_ce, n_tok


# ---------------------------------------------------------------------------
# NEFTune embedding noise (train-mode only)
# ---------------------------------------------------------------------------
def register_neftune_hook(model: Any, alpha: float) -> Any:
    """Register a forward hook adding U(-1,1)*alpha/sqrt(seq_len*hidden) to embeddings.

    The hook checks `module.training`, so model.eval() validation is an exact identity.
    Returns a RemovableHandle (or None when alpha <= 0).
    """
    if alpha <= 0:
        return None
    import torch

    embeddings = model.get_input_embeddings()

    def _neftune_hook(module: Any, args: tuple[Any, ...], output: Any) -> Any:
        if not module.training:
            return output
        seq_len = int(args[0].shape[-1])
        hidden_dim = int(output.shape[-1])
        scale = alpha / math.sqrt(seq_len * hidden_dim)
        noise = torch.empty_like(output).uniform_(-1.0, 1.0) * scale
        return output + noise

    return embeddings.register_forward_hook(_neftune_hook)


# ---------------------------------------------------------------------------
# Schedule / checkpoint helpers
# ---------------------------------------------------------------------------
def cosine_lr_with_warmup(step: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    warmup = max(1, int(round(warmup_ratio * total_steps)))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def half_epoch_milestones(epochs: int) -> list[tuple[str, float]]:
    """Return [(ckpt_ep0.5, 0.5), (ckpt_ep1.0, 1.0), ...] for 2*epochs half-epochs."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    return [(f"ckpt_ep{i / 2:.1f}", i / 2.0) for i in range(1, 2 * epochs + 1)]


def milestone_step(fraction: float, steps_per_epoch: int) -> int:
    """First optimizer step (1-based) at or beyond `fraction` of an epoch."""
    return max(1, math.ceil(fraction * steps_per_epoch))


def save_ckpt(model: Any, tokenizer: Any, out_dir: Path, src_tmpl: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    if src_tmpl is not None and src_tmpl.exists():
        dst = out_dir / "chat_template.jinja"
        if not dst.exists():
            shutil.copy2(src_tmpl, dst)


def evaluate_val(
    model: Any,
    val_encoded: list[dict[str, Any]],
    device: Any,
    chunk_size: int,
) -> dict[str, Any]:
    """Exact token-weighted held-out NLL/PPL using the same chunked CE as training."""
    import torch

    model.eval()
    total_ce = 0.0
    total_tokens = 0
    with torch.no_grad():
        for ex in val_encoded:
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            ce, n_tok = chunked_token_ce(model, ids, ex["labels"], chunk_size=chunk_size)
            total_ce += float(ce.item())
            total_tokens += n_tok
    model.train()
    nll = total_ce / max(1, total_tokens)
    return {
        "val_nll": round(nll, 6),
        "val_ppl": round(math.exp(min(nll, 20.0)), 4),
        "val_tokens": total_tokens,
        "val_samples": len(val_encoded),
    }


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------
def build_train_model(args: argparse.Namespace, device: Any) -> tuple[Any, str]:
    """Fresh high-rank LoRA, or warm-start/resume from an existing PEFT adapter."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    tok_src = (
        str(args.init_adapter)
        if args.init_adapter is not None and (args.init_adapter / "tokenizer.json").exists()
        else args.model_id
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    base.config.use_cache = False

    if args.init_adapter is not None:
        print(f"Warm-starting from trainable PEFT adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    else:
        print(
            f"Initializing FRESH LoRA r={args.lora_r} alpha={args.lora_alpha} "
            f"dropout={args.lora_dropout} on {args.model_id}",
            flush=True,
        )
        model = get_peft_model(
            base,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(LORA_TARGET_MODULES),
            ),
        )

    model = model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tok_src


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Optional PEFT adapter to warm-start/resume (is_trainable=True); omit for fresh high-rank LoRA",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data/train_stage1_seed.jsonl")
    parser.add_argument("--val-data", type=Path, default=None, help="Optional held-out JSONL for NLL/PPL")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sft_v20")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--neftune-alpha", type=float, default=5.0)
    parser.add_argument("--max-len", type=int, default=2560)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--supervise-all-assistant-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For multi-turn rows without `target`: supervise every assistant turn (default) or only the last",
    )
    parser.add_argument(
        "--save-every-half-epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save a PEFT checkpoint (and run validation) at every 0.5 epoch",
    )
    args = parser.parse_args()

    verify_no_llama_servers()
    pre_snap = enforce_hw_safety("sft_v20_init", **HW_KWARGS)

    if args.init_adapter is not None and not args.init_adapter.exists():
        raise FileNotFoundError(f"--init-adapter not found: {args.init_adapter}")
    if not args.data.exists():
        raise FileNotFoundError(f"--data not found: {args.data}")
    if args.val_data is not None and not args.val_data.exists():
        raise FileNotFoundError(f"--val-data not found: {args.val_data}")

    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Device: {device} ({dev_name})", flush=True)

    model, tok_src = build_train_model(args, device)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = load_jsonl(args.data)
    encoded, enc_stats = encode_sft_dataset(
        tokenizer,
        raw_rows,
        args.max_len,
        supervise_all_assistant_turns=args.supervise_all_assistant_turns,
    )
    if not encoded:
        raise RuntimeError(f"No samples encoded from {args.data}")
    print(
        f"Encoded {enc_stats['kept_rows']}/{enc_stats['total_rows']} rows "
        f"(kept_rows={enc_stats['kept_rows']}, dropped_overflow_rows="
        f"{enc_stats['dropped_overflow_rows']}, max_len={args.max_len})",
        flush=True,
    )

    val_encoded: list[dict[str, Any]] = []
    if args.val_data is not None:
        val_encoded, val_stats = encode_sft_dataset(
            tokenizer,
            load_jsonl(args.val_data),
            args.max_len,
            supervise_all_assistant_turns=args.supervise_all_assistant_turns,
        )
        print(
            f"Validation: kept_rows={val_stats['kept_rows']}, "
            f"dropped_overflow_rows={val_stats['dropped_overflow_rows']}",
            flush=True,
        )

    steps_per_epoch = max(1, math.ceil(len(encoded) / args.grad_accum))
    total_opt_steps = args.epochs * steps_per_epoch
    milestones: dict[int, tuple[str, float]] = {}
    if args.save_every_half_epoch:
        milestones = {
            milestone_step(fraction, steps_per_epoch): (name, fraction)
            for name, fraction in half_epoch_milestones(args.epochs)
        }

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    neftune_handle = register_neftune_hook(model, args.neftune_alpha)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    src_tmpl = args.init_adapter / "chat_template.jinja" if args.init_adapter is not None else None

    print(
        f"Starting SFT v20: epochs={args.epochs}, rows={len(encoded)}, "
        f"steps_per_epoch={steps_per_epoch}, opt_steps={total_opt_steps}, grad_accum={args.grad_accum}, "
        f"lr={args.lr}, lora_r={args.lora_r}, neftune_alpha={args.neftune_alpha}",
        flush=True,
    )

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    opt_step = 0
    total_samples_seen = 0
    t_train = time.perf_counter()
    epoch_metrics: list[dict[str, Any]] = []
    step_logs: list[dict[str, Any]] = []
    checkpoint_logs: list[dict[str, Any]] = []
    best_val_nll = float("inf")
    best_val_ckpt: str | None = None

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

            # KEY FIX: pre-count supervised tokens over the WHOLE effective batch, so a
            # short `clarify` JSON is no longer weighted ~6x vs long dispatch answers.
            total_batch_tokens = sum(int(encoded[i]["valid_tokens"]) for i in batch_indices)
            denom = max(1, total_batch_tokens)

            optimizer.zero_grad(set_to_none=True)
            batch_loss_sum = 0.0

            for idx in batch_indices:
                ex = encoded[idx]
                input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                sum_ce, n_tok = chunked_token_ce(
                    model, input_ids, ex["labels"], chunk_size=args.chunk_size
                )
                sample_loss = sum_ce / denom
                sample_loss.backward()

                s_val = float(sum_ce.detach().item()) / max(1, n_tok)
                ep_loss_sum += s_val
                batch_loss_sum += float(sum_ce.detach().item())
                ep_tokens += n_tok
                total_samples_seen += 1
                del input_ids, sum_ce, sample_loss

                if total_samples_seen % 16 == 0:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    enforce_hw_safety(f"sft_v20_e{ep}_s{opt_step}", **HW_KWARGS)

            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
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
                    "batch_tokens": total_batch_tokens,
                    "peak_vram_gb": round(peak_gb, 3),
                }
            )
            print(
                f"[ep {ep}/{args.epochs} | step {opt_step}/{total_opt_steps}] "
                f"token_loss={batch_mean_loss:.4f} grad_norm={grad_norm:.3f} lr={last_lr:.2e} "
                f"batch_tokens={total_batch_tokens} peak_VRAM={peak_gb:.2f}GB "
                f"({time.perf_counter() - t_train:.1f}s)",
                flush=True,
            )

            if opt_step in milestones:
                ckpt_name, fraction = milestones[opt_step]
                ckpt_dir = args.output_dir / ckpt_name
                enforce_hw_safety(f"sft_v20_pre_{ckpt_name}", **HW_KWARGS)
                model.train()
                save_ckpt(model, tokenizer, ckpt_dir, src_tmpl)
                val_result: dict[str, Any] = {}
                if val_encoded:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    enforce_hw_safety(f"sft_v20_preval_{ckpt_name}", **HW_KWARGS)
                    val_result = evaluate_val(model, val_encoded, device, args.chunk_size)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    enforce_hw_safety(f"sft_v20_postval_{ckpt_name}", **HW_KWARGS)
                    nll = float(val_result["val_nll"])
                    if nll < best_val_nll:
                        best_val_nll = nll
                        best_val_ckpt = ckpt_name
                model.train()
                ckpt_entry = {
                    "name": ckpt_name,
                    "epoch_fraction": fraction,
                    "step": opt_step,
                    "path": str(ckpt_dir),
                    **val_result,
                }
                checkpoint_logs.append(ckpt_entry)
                print(
                    f"[CKPT {ckpt_name}] step={opt_step} "
                    + (
                        f"val_nll={val_result['val_nll']:.4f} val_ppl={val_result['val_ppl']:.2f}"
                        if val_result
                        else "no --val-data"
                    ),
                    flush=True,
                )

        ep_snap = read_hw_snapshot()
        mean_ep_loss = ep_loss_sum / len(order)
        mean_gnorm = sum(ep_grad_norms) / max(1, len(ep_grad_norms))
        ep_elapsed = time.perf_counter() - ep_t0
        epoch_metrics.append(
            {
                "epoch": ep,
                "train_loss": round(mean_ep_loss, 5),
                "mean_grad_norm": round(mean_gnorm, 5),
                "max_grad_norm": round(max(ep_grad_norms), 5) if ep_grad_norms else 0.0,
                "lr": last_lr,
                "response_tokens": ep_tokens,
                "elapsed_s": round(ep_elapsed, 2),
                "hw": ep_snap,
            }
        )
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

    final_dir = args.output_dir / "final"
    save_ckpt(model, tokenizer, final_dir, src_tmpl)
    if neftune_handle is not None:
        neftune_handle.remove()

    total_elapsed = time.perf_counter() - t_train
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    metrics_payload = {
        "model_id": args.model_id,
        "init_adapter": str(args.init_adapter) if args.init_adapter is not None else None,
        "data": str(args.data),
        "val_data": str(args.val_data) if args.val_data is not None else None,
        "encoding": enc_stats,
        "samples": len(encoded),
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "neftune_alpha": args.neftune_alpha,
        "max_len": args.max_len,
        "chunk_size": args.chunk_size,
        "supervise_all_assistant_turns": args.supervise_all_assistant_turns,
        "save_every_half_epoch": args.save_every_half_epoch,
        "seed": args.seed,
        "opt_steps": opt_step,
        "total_elapsed_s": round(total_elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "pre_hw": pre_snap,
        "epoch_metrics": epoch_metrics,
        "steps": step_logs,
        "checkpoints": checkpoint_logs,
        "best_val_nll": round(best_val_nll, 6) if best_val_ckpt is not None else None,
        "best_val_ckpt": best_val_ckpt,
        "best_val_ckpt_path": str(args.output_dir / best_val_ckpt) if best_val_ckpt is not None else None,
        "final_ckpt": str(final_dir),
    }
    (args.output_dir / "sft_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print(
        f"DONE SFT v20 in {total_elapsed:.1f}s | opt_steps={opt_step} | "
        f"peak_VRAM={peak_gb:.2f}GB | final adapter={final_dir} | "
        f"best_val_ckpt={best_val_ckpt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
