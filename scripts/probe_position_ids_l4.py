"""Compare implicit and explicit position_ids on real training prompts on L4."""
import asyncio
import json
from pathlib import Path

import qualia
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = '/tmp/hf_cache/hub/models--LiquidAI--LFM3-1.7B/snapshots/1da06bec6a819da10b54c67e5c90972b46d81871'


def main():
    rows = [json.loads(line) for line in (ROOT / 'data/train_grpo.jsonl').open() if line.strip()][:50]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tokenizer.padding_side = 'left'
    tokenizer.pad_token = tokenizer.eos_token
    candidates = [tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True) for row in rows]
    lengths = [len(tokenizer(text)['input_ids']) for text in candidates]
    texts = [candidates[lengths.index(min(lengths))], candidates[lengths.index(max(lengths))]]
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True).eval()
    records = []
    for name, prompts in [('unpadded_short', texts[:1]), ('left_padded_wide', texts)]:
        batch = tokenizer(prompts, padding=True, return_tensors='pt').to(model.device)
        positions = torch.arange(batch['input_ids'].shape[1], device=model.device).expand(batch['input_ids'].shape[0], -1)
        with torch.inference_mode():
            implicit = model(**batch, use_cache=False).logits
            explicit = model(**batch, position_ids=positions, use_cache=False).logits
        difference = (implicit.float() - explicit.float()).abs()
        active = batch['attention_mask'].bool()
        values = difference[active]
        records.append({'case': name, 'batch_size': int(batch['input_ids'].shape[0]),
                        'seq_len': int(batch['input_ids'].shape[1]),
                        'pad_tokens': int((~active).sum()), 'max_abs_diff': float(values.max()),
                        'mean_abs_diff': float(values.mean()), 'exact_equal': bool(torch.equal(implicit[active], explicit[active]))})
        print(name, records[-1], flush=True)
        del implicit, explicit, difference, values
    receipt = asyncio.run(qualia.table('lfm3-position-probe-20261202', title='Position ID equivalence on L4').write(
        records, row_ids=[record['case'] for record in records]))
    print('Position table:', receipt['table_id'], flush=True)


if __name__ == '__main__':
    main()
