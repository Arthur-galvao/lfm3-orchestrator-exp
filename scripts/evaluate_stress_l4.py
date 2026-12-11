"""Evaluate a model on the frozen L4 stress set using each item's own roster."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_stress_l4 import score_rows
from src.contract import MODEL_ID, OFFICIAL_SAMPLING


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--model-id', default=MODEL_ID)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.max_new_tokens < 1 or '/' in args.run_id or not args.run_id:
        parser.error('Invalid run ID or token limit')
    data_path = ROOT / 'data/eval_stress_perturb.jsonl'
    rows = load_jsonl(data_path)
    output = ROOT / 'outputs' / f'stress_{args.run_id}.jsonl'
    meta_path = output.with_suffix('.meta.json')
    scores_path = output.with_suffix('.scores.jsonl')
    manifest = {'run_id': args.run_id, 'model_id': args.model_id, 'data_sha256': sha(data_path),
                'adapter': str(args.adapter) if args.adapter else None,
                'adapter_sha256': sha(args.adapter / 'adapter_model.safetensors') if args.adapter else None,
                'rewards_sha256': sha(ROOT / 'src/rewards.py'), 'contract_sha256': sha(ROOT / 'src/contract.py'),
                'generator_sha256': sha(Path(__file__)), 'seed': args.seed,
                'max_new_tokens': args.max_new_tokens, 'use_cache': False, 'n': len(rows)}
    if args.resume:
        if not output.exists() or not meta_path.exists() or json.loads(meta_path.read_text()) != manifest:
            raise ValueError('Cannot resume missing or mismatched stress output')
        previous = load_jsonl(output)
        if len(previous) > len(rows) or any(a['id'] != b['id'] for a, b in zip(previous, rows)):
            raise ValueError('Existing prediction IDs do not match stress dataset order')
    else:
        if output.exists() or meta_path.exists() or scores_path.exists():
            raise FileExistsError('Run artifacts already exist; use a new run ID or resume')
        output.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        previous = []
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    with output.open('a' if args.resume else 'w', encoding='utf-8') as handle:
        for index in tqdm(range(len(previous), len(rows)), initial=len(previous), total=len(rows), desc=f'Stress {args.run_id}'):
            row = rows[index]
            torch.manual_seed(args.seed + index)
            prompt = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, use_cache=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **OFFICIAL_SAMPLING)
            text = tokenizer.decode(ids[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
            if prompt.rstrip().endswith('<think>') and not text.lstrip().startswith('<think>'):
                text = '<think>' + text
            handle.write(json.dumps({'id': row['id'], 'raw_text': text, 'generation_seconds': time.perf_counter() - started}, ensure_ascii=False) + '\n')
            handle.flush()
    predictions = load_jsonl(output)
    scores = score_rows(rows, predictions)
    if scores_path.exists():
        raise FileExistsError('Score output already exists; refusing to overwrite')
    with scores_path.open('x', encoding='utf-8') as handle:
        for score in scores:
            handle.write(json.dumps(score, ensure_ascii=False) + '\n')
    records = []
    for subgroup in ('all', *sorted({row['archetype'] for row in rows})):
        selected = [score for score in scores if subgroup == 'all' or score['archetype'] == subgroup]
        dispatch = sum(score['expected_mode'] == 'dispatch' for score in selected)
        clarify = sum(score['expected_mode'] == 'clarify' for score in selected)
        records.append({'run': args.run_id, 'subgroup': subgroup, 'n': len(selected),
                        'composite': sum(score['composite'] for score in selected) / len(selected),
                        'format_valid': sum(score['format_valid'] for score in selected) / len(selected),
                        'mode_acc': sum(score['mode_correct'] for score in selected) / len(selected),
                        'over_asking_rate': sum(score['over_asking'] for score in selected) / dispatch if dispatch else 0.0,
                        'premature_dispatch_rate': sum(score['premature_dispatch'] for score in selected) / clarify if clarify else 0.0,
                        'n_dispatch': dispatch, 'n_clarify': clarify, 'seed': args.seed,
                        'max_new_tokens': args.max_new_tokens, 'use_cache': False})
    receipt = asyncio.run(qualia.table('lfm3-stress-eval-20261202', title='Stress evaluation').write(
        records, row_ids=[f"{args.run_id}:{record['subgroup']}" for record in records]))
    print('Stress evaluation table:', receipt['table_id'], flush=True)
    print('Predictions:', output, 'scores:', scores_path, flush=True)


if __name__ == '__main__':
    main()
