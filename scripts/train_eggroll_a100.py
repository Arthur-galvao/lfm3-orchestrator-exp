"""EGGROLL pilot with strict X/Y/Z judge, paired seeds and uncached generation."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import qualia
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_eggroll import apply_antithetic_perturbation, eggroll_step_on_params
from src.contract import OFFICIAL_SAMPLING, ROSTER_ID, ROSTER_OOD, build_system_prompt, parse_model_output
from src.generation_text import restore_prefilled_think
from src.rewards import grpo_reward_value
from src.teacher_judge import LlamaServerClient, extract_json_object, judge_xyz


class StrictJudgeClient(LlamaServerClient):
    def _request(self, payload):
        request = urllib.request.Request(f'{self.base_url}/chat/completions', data=json.dumps(payload).encode('utf-8'),
                                         headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode('utf-8'))

    def chat(self, messages, temperature=0.7, max_tokens=512, top_p=0.95):
        # The immutable response schema calls the decision `mode`, not `action`.
        revised = [{**message, 'content': message['content'].replace('action==', 'mode==')} for message in messages]
        data = self._request({'model': self.model, 'messages': revised, 'temperature': temperature, 'top_p': top_p,
                              'max_tokens': max(768, max_tokens), 'reasoning_effort': 'none'})
        choice = data['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError(f"Judge response incomplete: {choice.get('finish_reason')}")
        text = choice['message']['content']
        parsed = extract_json_object(text)
        if parsed is None or not {'x', 'y', 'z'} <= parsed.keys():
            raise ValueError('Judge did not return all three X/Y/Z scores')
        for key in ('x', 'y', 'z'):
            value = parsed[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 10:
                raise ValueError(f'Invalid judge score {key}')
        return text


def safe_positions(module, inputs, kwargs):
    positions = kwargs.get('position_ids')
    if positions is None:
        return inputs, kwargs
    expected = torch.arange(positions.shape[-1], device=positions.device).expand_as(positions)
    mask = kwargs.get('attention_mask')
    if not torch.equal(positions, expected) or (mask is not None and
            (not isinstance(mask, torch.Tensor) or not bool(mask.bool().all()))):
        raise RuntimeError('Refusing position workaround for padding or noncontiguous positions')
    kwargs = dict(kwargs)
    kwargs.pop('position_ids')
    return inputs, kwargs


def row_roster(row):
    name = row.get('roster_name', 'id')
    if 'roster' in row:
        roster = row['roster']
    elif name == 'id':
        roster = ROSTER_ID
    elif name == 'ood':
        roster = ROSTER_OOD
    else:
        raise ValueError(f'Unknown roster without explicit mapping: {name}')
    if not isinstance(roster, dict) or not roster or any(role not in roster for role in row['gold'].get('expected_roles', [])):
        raise ValueError('Invalid roster or gold roles')
    return roster


def generate_one(model, tokenizer, row, roster, max_tokens):
    messages = [{'role': 'system', 'content': build_system_prompt(roster=roster, few_shot=False)}]
    messages.extend(message for message in row['messages'] if message['role'] != 'system')
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors='pt').to(model.device)
    if encoded['input_ids'].shape[1] > 2048:
        raise ValueError('Prompt exceeds 2048 tokens; refusing truncation')
    with torch.inference_mode():
        generated = model.generate(**encoded, max_new_tokens=max_tokens, use_cache=False,
                                   pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **OFFICIAL_SAMPLING)
    text = tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:], skip_special_tokens=True)
    return restore_prefilled_think(prompt, text)


def score_one(model, tokenizer, row, client, max_tokens):
    roster = row_roster(row)
    raw = generate_one(model, tokenizer, row, roster, max_tokens)
    det = max(0.0, min(1.0, (grpo_reward_value(raw, row['gold'], roster=roster) + 1.0) / 2.0))
    if client is None:
        return {'total': det, 'det': det}
    parsed = parse_model_output(raw, roster=roster)
    mode_ok = parsed.schema_valid and parsed.parsed_json is not None and parsed.parsed_json.get('mode') == row['gold'].get('expected_mode')
    if not mode_ok:
        return {'total': 0.55 * det, 'det': det, 'x': 0.0, 'y': 0.0, 'z': 0.0, 'judge_used': 0}
    judge = judge_xyz(client, row['messages'], parsed.parsed_json, row['gold'])
    if judge['judge_ok'] != 1.0:
        raise RuntimeError('Judge request or X/Y/Z parse failed; refusing neutral fallback')
    return {'total': 0.55 * det + 0.45 * judge['judge_mean'], 'det': det,
            'x': judge['x'], 'y': judge['y'], 'z': judge['z'], 'judge_used': 1}


def evaluate_rows(model, tokenizer, rows, client, max_tokens, description):
    scores = [score_one(model, tokenizer, row, client, max_tokens) for row in tqdm(rows, desc=description, leave=False)]
    return {key: sum(item[key] for item in scores) / len(scores) for key in scores[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--init-adapter', type=Path, required=True)
    parser.add_argument('--train-file', type=Path, default=ROOT / 'data/train_grpo.jsonl')
    parser.add_argument('--val-file', type=Path, default=ROOT / 'data/val.jsonl')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--judge-url', default='http://127.0.0.1:8081/v1')
    parser.add_argument('--fitness-mode', choices=('deterministic', 'judge'), required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--generations', type=int, default=60)
    parser.add_argument('--pop-size', type=int, default=16)
    parser.add_argument('--batch-prompts', type=int, default=4)
    parser.add_argument('--val-count', type=int, default=16)
    parser.add_argument('--val-every', type=int, default=15)
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--sigma', type=float, default=0.015)
    parser.add_argument('--lr', type=float, default=0.04)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.pop_size < 2 or args.pop_size % 2 or min(args.generations, args.batch_prompts, args.val_count, args.val_every) < 1:
        parser.error('Population must be positive and even; counts must be positive')
    client = StrictJudgeClient(base_url=args.judge_url, model='inkling-2-mini', timeout=120) if args.fitness_mode == 'judge' else None
    if client is not None and not client.healthcheck():
        raise RuntimeError('Judge unavailable; refusing unannounced fallback')
    print(f'EGGROLL fitness_mode={args.fitness_mode}; judge={"enabled" if client else "not used"}', flush=True)
    train = [json.loads(line) for line in args.train_file.read_text().splitlines() if line.strip()]
    validation = [json.loads(line) for line in args.val_file.read_text().splitlines() if line.strip()][:args.val_count]
    if not train or not validation:
        raise ValueError('Training and validation sets must be nonempty')
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model.eval()
    model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
    params = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not params:
        raise RuntimeError('No trainable LoRA parameters')
    initial = {name: value.data.detach().clone() for name, value in params}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    table_name = 'lfm3-eggroll-deterministic-training-20261202' if client is None else 'lfm3-eggroll-judge-training-20261202'
    table = qualia.table(table_name, title='EGGROLL training metrics')
    torch.manual_seed(args.seed)
    val = evaluate_rows(model, tokenizer, validation, client, args.max_new_tokens, 'Initial validation')
    best = val['total']
    if client is not None and val['judge_used'] == 0:
        raise RuntimeError('No valid validation responses reached the judge; refusing long evolution')
    degenerate_generations = 0
    best_path = args.output_dir / 'best_gen_000'
    model.save_pretrained(best_path)
    tokenizer.save_pretrained(best_path)
    print(f'Initial validation fitness={best:.4f}, fitness_mode={args.fitness_mode}', flush=True)
    history_path = args.output_dir / 'eggroll_history.jsonl'
    for generation in range(1, args.generations + 1):
        start = time.monotonic()
        rows = rng.sample(train, k=min(args.batch_prompts, len(train)))
        seeds = [args.seed * 100000 + generation * 1000 + k for k in range(args.pop_size // 2)]
        positive, negative, observations = [], [], []
        for pair_seed in tqdm(seeds, desc=f'Generation {generation} pairs', leave=False):
            for sign, collector in ((1.0, positive), (-1.0, negative)):
                apply_antithetic_perturbation(params, initial, pair_seed, sign, args.rank, args.sigma)
                torch.manual_seed(pair_seed)
                result = evaluate_rows(model, tokenizer, rows, client, args.max_new_tokens, f'Pair {pair_seed} {sign:+.0f}')
                collector.append(result['total'])
                observations.append(result)
        stats = eggroll_step_on_params(params, initial, seeds, positive, negative, args.rank, args.sigma, args.lr)
        metrics = {'run': args.run_name, 'fitness_mode': args.fitness_mode, 'generation': generation,
                   'fitness_mean': float(stats['mean_f']), 'fitness_std': float(stats['std_f']),
                   'det_mean': float(sum(x['det'] for x in observations) / len(observations)),
                   'update_norm': float(stats['update_norm']), 'seconds': float(time.monotonic() - start)}
        if client is not None:
            for key in ('x', 'y', 'z'):
                metrics[f'{key}_mean'] = float(sum(item[key] for item in observations) / len(observations))
            metrics['judge_usage'] = float(sum(item['judge_used'] for item in observations) / len(observations))
        if not all(math.isfinite(value) for value in metrics.values() if isinstance(value, float)):
            raise RuntimeError('Non-finite evolution metrics')
        if generation % args.val_every == 0 or generation == args.generations:
            torch.manual_seed(args.seed)
            val = evaluate_rows(model, tokenizer, validation, client, args.max_new_tokens, 'Validation')
            metrics['val_fitness'] = float(val['total'])
            if val['total'] > best:
                candidate = args.output_dir / f'best_gen_{generation:03d}'
                model.save_pretrained(candidate)
                tokenizer.save_pretrained(candidate)
                shutil.rmtree(best_path)
                best_path = candidate
                best = val['total']
        with history_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(metrics) + '\n')
        live = {key: value for key, value in metrics.items() if key != 'val_fitness'}
        receipt = asyncio.run(table.write([live], row_ids=[f'{args.run_name}:{generation}']))
        model.save_pretrained(args.checkpoint_dir / 'latest')
        print(f"Generation {generation}: fitness={metrics['fitness_mean']:.4f}, std={metrics['fitness_std']:.4f}, elapsed={metrics['seconds']:.1f}s, table={receipt['table_id']}", flush=True)
        degenerate = metrics['fitness_std'] < 1e-6 or (client is not None and metrics['judge_usage'] == 0)
        degenerate_generations = degenerate_generations + 1 if degenerate else 0
        if degenerate_generations >= 3:
            raise RuntimeError('No reward variation or no valid judge calls for three generations')
    model.save_pretrained(args.output_dir / 'final')
    tokenizer.save_pretrained(args.output_dir / 'final')
    shutil.copytree(best_path, args.output_dir / 'best')
    print(f'Completed {args.generations} generations; best validation fitness={best:.4f}', flush=True)


if __name__ == '__main__':
    main()
