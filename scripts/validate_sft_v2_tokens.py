"""Verify SFT prompt/target tokenization without truncation or masking drift."""
import asyncio
import json
import sys
from pathlib import Path

import qualia
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = sys.argv[1]
MAX_LEN = 2048


async def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    table = qualia.table('lfm3-sft-v2-token-validation-20261202', title='SFT tokenization validation')
    records = []
    for split, path in [('partial_train', ROOT / 'data/train_v2_partial_snapshot.jsonl'), ('validation', ROOT / 'data/val.jsonl')]:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        max_tokens = truncated = bad_prefix = missing_target = 0
        for row in tqdm(rows, desc=f'Tokenize {split}'):
            prompt = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(row['messages'] + [{'role': 'assistant', 'content': row['target']}], tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
            full_ids = tokenizer(full, add_special_tokens=False)['input_ids']
            if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
                full_ids.append(tokenizer.eos_token_id)
            max_tokens = max(max_tokens, len(full_ids))
            truncated += len(full_ids) > MAX_LEN
            bad_prefix += full_ids[:len(prompt_ids)] != prompt_ids
            missing_target += len(prompt_ids) >= min(len(full_ids), MAX_LEN)
        record = {'split': split, 'n': len(rows), 'max_tokens': max_tokens, 'over_limit': truncated,
                  'prefix_mismatch': bad_prefix, 'no_target': missing_target, 'limit': MAX_LEN}
        records.append(record)
    receipt = await table.write(records, row_ids=[record['split'] for record in records])
    print(f'Tokenization table={receipt["table_id"]}; records={records}', flush=True)
    if any(row['over_limit'] or row['prefix_mismatch'] or row['no_target'] for row in records):
        raise RuntimeError('Tokenization preflight failed; refusing silent truncation or incorrect masking')


if __name__ == '__main__':
    asyncio.run(main())
