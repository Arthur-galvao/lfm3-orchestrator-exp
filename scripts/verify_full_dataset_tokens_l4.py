"""Verify SFT prompt-prefix alignment and full-target fit for published data."""
import asyncio
import hashlib
import json
from pathlib import Path

import qualia
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = '/tmp/hf_cache/hub/models--LiquidAI--LFM3-1.7B/snapshots/1da06bec6a819da10b54c67e5c90972b46d81871'


def main():
    path = ROOT / 'data/train_expanded_v2.jsonl'
    with path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    groups = {'original': [], 'generated': []}
    for row in tqdm(rows, desc='Verify SFT tokenization'):
        prompt = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(row['messages'] + [{'role': 'assistant', 'content': row['target']}], tokenize=False)
        p = tokenizer(prompt, add_special_tokens=False)['input_ids']
        f = tokenizer(full, add_special_tokens=False)['input_ids']
        total = len(f) + int(tokenizer.eos_token_id is not None and (not f or f[-1] != tokenizer.eos_token_id))
        groups['generated' if 'source_id' in row else 'original'].append((p == f[:len(p)], total, len(p)))
    records = []
    for group, values in groups.items():
        records.append({'group': group, 'n': len(values), 'prefix_aligned': sum(v[0] for v in values),
                        'fits_2048': sum(v[1] <= 2048 for v in values), 'max_tokens': max(v[1] for v in values),
                        'target_visible': sum(v[1] > v[2] for v in values), 'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    receipt = asyncio.run(qualia.table('lfm3-full-sft-tokenization-20261202', title='Full dataset tokenization checks').write(
        records, row_ids=[row['group'] for row in records]))
    print('Tokenization checks', records, 'table', receipt['table_id'], flush=True)
    if any(row['prefix_aligned'] != row['n'] or row['fits_2048'] != row['n'] or row['target_visible'] != row['n'] for row in records):
        raise SystemExit('Dataset has incompatible or truncated training examples')


if __name__ == '__main__':
    main()
