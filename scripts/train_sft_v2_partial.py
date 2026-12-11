"""Train SFT on a frozen dataset, with transient Trainer checkpoints and durable LoRA saves."""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_sft import PadDataCollator, build_tokenized_dataset, discover_linear_targets, load_jsonl
from src.live_training import LiveMetricsCallback


class SaveAdapter(TrainerCallback):
    def __init__(self, destination, tokenizer, every_steps):
        self.destination = destination
        self.tokenizer = tokenizer
        self.every_steps = every_steps
        self.previous = None

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.every_steps == 0:
            control.should_save = True
        return control

    def on_save(self, args, state, control, model=None, **kwargs):
        path = self.destination / f'checkpoint-{state.global_step}'
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))
        if self.previous is not None and self.previous != path:
            shutil.rmtree(self.previous)
        self.previous = path
        print(f'Durable adapter checkpoint: {path}', flush=True)
        return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--train-file', type=Path, required=True)
    parser.add_argument('--val-file', type=Path, default=ROOT / 'data/val.jsonl')
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--max-val-samples', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--max-len', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trace-input-dir', type=Path)
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error('--save-every must be positive')
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
                        target_modules=discover_linear_targets(model))
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    if args.trace_input_dir is not None:
        args.trace_input_dir.mkdir(parents=True, exist_ok=True)
        counter = [0]
        def trace_batch(module, inputs, kwargs):
            counter[0] += 1
            tensors = {key: value.detach().cpu() for key, value in kwargs.items() if isinstance(value, torch.Tensor)}
            torch.save(tensors, args.trace_input_dir / f'forward-{counter[0]:03d}.pt')
            print(f'TRACE forward={counter[0]} input_shape={tuple(tensors["input_ids"].shape)}', flush=True)
        model.register_forward_pre_hook(trace_batch, with_kwargs=True)
    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    if args.max_val_samples:
        val_rows = val_rows[:args.max_val_samples]
    train_items = build_tokenized_dataset(train_rows, tokenizer, args.max_len)
    val_items = build_tokenized_dataset(val_rows, tokenizer, args.max_len)
    if len(train_items) != len(train_rows) or len(val_items) != len(val_rows):
        raise RuntimeError('Tokenizer dropped rows; aborting')
    train_data, val_data = Dataset.from_list(train_items), Dataset.from_list(val_items)
    steps_per_epoch = max(1, math.ceil(math.ceil(len(train_data) / args.batch_size) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    options = TrainingArguments(output_dir=str(args.checkpoint_dir), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type='cosine',
        warmup_steps=math.ceil(total_steps * 0.08), bf16=True, logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model='eval_loss', seed=args.seed, report_to='none', remove_unused_columns=False)
    trainer = Trainer(model=model, args=options, train_dataset=train_data, eval_dataset=val_data,
        data_collator=PadDataCollator(tokenizer.pad_token_id),
        callbacks=[LiveMetricsCallback(args.run_name), SaveAdapter(args.adapter_dir, tokenizer, args.save_every)])
    print(f'SFT starting: train={len(train_data)}, val={len(val_data)}, total_steps={total_steps}, effective_batch={args.batch_size * args.grad_accum}', flush=True)
    trainer.train()
    final_dir = args.adapter_dir / 'final'
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f'SFT completed: step={trainer.state.global_step}, best_metric={trainer.state.best_metric}, final={final_dir}', flush=True)


if __name__ == '__main__':
    main()
