"""GRPO RL trainer starting from SFT LoRA adapter using immutable verifiable rewards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID, ROSTER_ID, ROSTER_OOD  # noqa: E402
from src.generation_text import restore_prefilled_think  # noqa: E402
from src.rewards import grpo_reward_value  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_reward_fn():
    def reward_func(
        prompts: list[str],
        completions: list[Any],
        gold: list[dict[str, Any]],
        roster_name: list[str],
        **kwargs: Any,
    ) -> list[float]:
        if not (len(prompts) == len(completions) == len(gold) == len(roster_name)):
            raise ValueError("GRPO prompts, completions and labels must have equal lengths")
        rewards: list[float] = []
        for prompt, comp, g, rname in zip(prompts, completions, gold, roster_name):
            if not isinstance(prompt, str):
                raise TypeError("GRPO reward requires a preformatted string prompt")
            if isinstance(comp, list) and comp and isinstance(comp[0], dict):
                text = str(comp[0].get("content", ""))
            else:
                text = str(comp)
            text = restore_prefilled_think(prompt, text)
            roster = ROSTER_OOD if rname == "ood" else ROSTER_ID
            rewards.append(float(grpo_reward_value(text, g, roster=roster)))
        return rewards

    return reward_func


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "train_grpo.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "grpo_lora")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--max-completion-length", type=int, default=640)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None, help="Unique run name for live metrics")
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.max_completion_length < 1 or args.save_steps < 1:
        parser.error("--max-steps, --max-completion-length and --save-steps must be positive")
    if args.num_generations < 2 or 4 % args.num_generations:
        parser.error("--num-generations must be 2 or 4 for the fixed effective batch size of 4")
    return args


def build_config_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "output_dir": str(args.output_dir), "max_steps": args.max_steps,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4,
        "num_generations": args.num_generations, "max_completion_length": args.max_completion_length,
        "learning_rate": args.lr, "lr_scheduler_type": "cosine", "warmup_steps": int(0.1 * args.max_steps),
        "beta": args.beta, "temperature": 0.7, "top_k": 50,
        "generation_kwargs": {"use_cache": False}, "bf16": True, "gradient_checkpointing": True,
        "logging_steps": 1, "logging_nan_inf_filter": False, "save_steps": args.save_steps, "save_total_limit": 2,
        "seed": args.seed, "report_to": "none",
    }


def validate_sft_reference(model: Any) -> None:
    """Ensure GRPO's frozen PEFT reference starts as the supplied SFT adapter."""
    import torch

    if "ref" not in model.peft_config:
        raise RuntimeError("GRPO did not create the frozen SFT reference adapter")
    named = dict(model.named_parameters())
    default_params = {name: param for name, param in named.items() if ".default." in name}
    if not default_params or not any(param.requires_grad for param in default_params.values()):
        raise RuntimeError("No trainable default adapter parameters found")
    for name, param in default_params.items():
        ref_name = name.replace(".default.", ".ref.")
        ref = named.get(ref_name)
        if ref is None or ref.requires_grad or not torch.equal(param.detach(), ref.detach()):
            raise RuntimeError(f"Frozen reference adapter mismatch for {name}")
    print(f"Verified {len(default_params)} frozen SFT reference tensors", flush=True)


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from src.live_training import LiveMetricsCallback

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), is_trainable=True)
    model.print_trainable_parameters()

    rows = load_jsonl(args.train_file)
    grpo_rows = []
    for r in rows:
        prompt_str = tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True
        )
        grpo_rows.append(
            {
                "prompt": prompt_str,
                "gold": r["gold"],
                "roster_name": r.get("roster_name", "id"),
            }
        )
    train_ds = Dataset.from_list(grpo_rows)
    print(f"Loaded GRPO dataset: {len(train_ds)} prompts")

    grpo_cfg = GRPOConfig(**build_config_options(args))

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_reward_fn()],
        args=grpo_cfg,
        train_dataset=train_ds,
        callbacks=[LiveMetricsCallback(
            args.run_name or args.output_dir.name,
            table_name="lfm3-grpo-training-20261202", title="GRPO training metrics",
            metric_names=("loss", "grad_norm", "learning_rate", "epoch", "reward", "reward_std",
                          "frac_reward_zero_std", "kl", "entropy", "completions/mean_length",
                          "completions/clipped_ratio", "clip_ratio/region_mean", "step_time"),
            required_finite=("loss", "grad_norm", "learning_rate", "reward", "kl"),
            max_degenerate_steps=10,
        )],
    )
    if args.beta != 0.0:
        validate_sft_reference(model)
    trainer.train()

    final_dir = args.output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved GRPO LoRA adapter to {final_dir}")


if __name__ == "__main__":
    main()
