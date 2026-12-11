"""GRPO from SFT with per-example rosters and explicit checkpoint safeguards."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_eggroll_a100 import safe_positions
from scripts.train_grpo import build_config_options, load_jsonl, validate_sft_reference
from src.contract import ROSTER_ID, ROSTER_OOD
from src.generation_text import restore_prefilled_think
from src.live_training import LiveMetricsCallback
from src.rewards import grpo_reward_value


def build_grpo_rows(rows, tokenizer):
    processed = []
    for row in rows:
        roster_name = row.get('roster_name', 'id')
        if 'roster' in row:
            roster = row['roster']
        elif roster_name == 'id':
            roster = ROSTER_ID
        elif roster_name == 'ood':
            roster = ROSTER_OOD
        else:
            raise ValueError(f'Unknown roster without explicit mapping: {roster_name}')
        if not isinstance(roster, dict) or not roster:
            raise ValueError('Missing or empty roster')
        if any(role not in roster for role in row['gold'].get('expected_roles', [])):
            raise ValueError(f'Gold role absent from roster for {row["id"]}')
        processed.append({'prompt': tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True),
                          'gold_json': json.dumps(row['gold'], ensure_ascii=False),
                          'roster_json': json.dumps(roster, ensure_ascii=False)})
    return processed


def roster_reward(prompts, completions, gold_json, roster_json, **kwargs):
    if not (len(prompts) == len(completions) == len(gold_json) == len(roster_json)):
        raise ValueError('GRPO prompts, completions and metadata lengths differ')
    values = []
    for prompt, completion, gold, roster in zip(prompts, completions, gold_json, roster_json):
        if not isinstance(prompt, str):
            raise TypeError('Reward requires preformatted prompt strings')
        text = str(completion[0].get('content', '')) if isinstance(completion, list) and completion and isinstance(completion[0], dict) else str(completion)
        values.append(float(grpo_reward_value(restore_prefilled_think(prompt, text), json.loads(gold), roster=json.loads(roster))))
    return values


class SaveGRPOAdapter(TrainerCallback):
    def __init__(self, path, tokenizer):
        self.path, self.tokenizer, self.previous = path, tokenizer, None

    def on_save(self, args, state, control, model=None, **kwargs):
        destination = self.path / f'checkpoint-{state.global_step}'
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(destination), selected_adapters=['default'])
        self.tokenizer.save_pretrained(str(destination))
        if self.previous is not None and self.previous != destination:
            shutil.rmtree(self.previous)
        self.previous = destination
        print(f'Durable GRPO adapter: {destination}', flush=True)
        return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--sft-adapter', type=Path, required=True)
    parser.add_argument('--train-file', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--adapter-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--max-steps', type=int, default=300)
    parser.add_argument('--num-generations', type=int, default=4)
    parser.add_argument('--max-completion-length', type=int, default=640)
    parser.add_argument('--save-steps', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=0.04)
    args = parser.parse_args()
    if args.max_steps < 1 or args.num_generations not in (2, 4) or args.max_completion_length < 1 or args.save_steps < 1:
        parser.error('Invalid step, generation, completion or checkpoint configuration')
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)
    model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
    rows = load_jsonl(args.train_file)
    train = Dataset.from_list(build_grpo_rows(rows, tokenizer))
    options = argparse.Namespace(output_dir=args.checkpoint_dir, max_steps=args.max_steps, num_generations=args.num_generations,
        max_completion_length=args.max_completion_length, lr=args.lr, beta=args.beta, save_steps=args.save_steps, seed=args.seed)
    config = GRPOConfig(**build_config_options(options))
    metrics = LiveMetricsCallback(args.run_name, table_name='lfm3-grpo-training-20261202', title='GRPO training metrics',
        metric_names=('loss', 'grad_norm', 'learning_rate', 'epoch', 'reward', 'reward_std', 'frac_reward_zero_std',
                      'kl', 'entropy', 'completions/mean_length', 'completions/clipped_ratio', 'clip_ratio/region_mean', 'step_time'),
        required_finite=('loss', 'grad_norm', 'learning_rate', 'reward', 'kl'), max_degenerate_steps=10)
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[roster_reward], args=config,
                          train_dataset=train, callbacks=[metrics, SaveGRPOAdapter(args.adapter_dir, tokenizer)])
    if args.beta != 0:
        validate_sft_reference(model)
    print(f'GRPO starting with {len(train)} real prompts and per-example rosters', flush=True)
    trainer.train()
    final = args.adapter_dir / 'final'
    final.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final), selected_adapters=['default'])
    tokenizer.save_pretrained(str(final))
    print(f'GRPO completed step={trainer.state.global_step}; adapter={final}', flush=True)


if __name__ == '__main__':
    main()
