"""BF16 pure LoRA SFT trainer for LiquidAI/LFM3-1.7B (~6 GB VRAM, disk-safe for Qualia 10 GB)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID  # noqa: E402


def discover_linear_targets(model: Any) -> list[str]:
    """Auto-discover nn.Linear leaf module names (excluding lm_head) for hybrid LFM3 layers."""
    import torch.nn as nn

    names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf != "lm_head":
                names.add(leaf)
    targets = sorted(names)
    print(f"Auto-discovered LoRA target_modules: {targets}")
    return targets


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_tokenized_dataset(rows: list[dict[str, Any]], tokenizer: Any, max_len: int) -> list[dict[str, Any]]:
    """Mask system+user prompt tokens with -100 so loss applies ONLY to assistant target tokens."""
    samples: list[dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id
    for row in rows:
        prompt_str = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True
        )
        full_msgs = row["messages"] + [{"role": "assistant", "content": row["target"]}]
        full_str = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
            full_ids = full_ids + [eos_id]

        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if all(x == -100 for x in labels):
            continue
        samples.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    return samples


class PadDataCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            batch_mask.append(f["attention_mask"] + [0] * pad)
            batch_labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "train_seed.jsonl")
    parser.add_argument("--val-file", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sft_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="Limit optimizer steps for a smoke test")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--run-name", default=None, help="Unique label for the live metric stream")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from src.live_training import LiveMetricsCallback

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    target_modules = discover_linear_targets(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    if args.max_train_samples:
        train_rows = train_rows[:args.max_train_samples]
    if args.max_val_samples:
        val_rows = val_rows[:args.max_val_samples]
    train_ds = Dataset.from_list(build_tokenized_dataset(train_rows, tokenizer, args.max_len))
    val_ds = Dataset.from_list(build_tokenized_dataset(val_rows, tokenizer, args.max_len))
    print(f"Tokenized SFT splits: train={len(train_ds)}, val={len(val_ds)}")
    steps_per_epoch = max(1, math.ceil(math.ceil(len(train_ds) / args.batch_size) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = math.ceil(total_steps * 0.08)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        logging_steps=1,
        logging_nan_inf_filter=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadDataCollator(tokenizer.pad_token_id),
        callbacks=[LiveMetricsCallback(args.run_name or args.output_dir.name)],
    )
    trainer.train()

    final_dir = args.output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved SFT LoRA adapter to {final_dir}")


if __name__ == "__main__":
    main()
