"""Compare selected SFT adapters using token-weighted NLL on the same validation set."""
import asyncio
import math
import sys
from pathlib import Path

import qualia
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_sft import build_tokenized_dataset, load_jsonl


async def main():
    model_id = sys.argv[1]
    adapters = [('sft_seed', ROOT / 'outputs/sft_seed_20261202/final'),
                ('sft_v2_partial', ROOT / 'outputs/sft_v2_partial/final')]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    rows = load_jsonl(ROOT / 'data/val.jsonl')
    samples = build_tokenized_dataset(rows, tokenizer, 2048)
    if len(samples) != len(rows):
        raise RuntimeError('Validation preprocessing dropped examples')
    table = qualia.table('lfm3-sft-partial-validation-nll-20261202', title='SFT validation token NLL')
    for label, adapter in adapters:
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, str(adapter))
        model.eval()
        weighted_sum, total_tokens = 0.0, 0
        for sample in tqdm(samples, desc=f'Validation NLL {label}'):
            batch = {key: torch.tensor([value], device=model.device) for key, value in sample.items()}
            token_count = int((batch['labels'][:, 1:] != -100).sum().item())
            with torch.inference_mode():
                loss = float(model(**batch, use_cache=False).loss.item())
            if not math.isfinite(loss) or token_count == 0:
                raise RuntimeError('Nonfinite loss or no target tokens')
            weighted_sum += loss * token_count
            total_tokens += token_count
        record = {'model': label, 'population': 'full validation', 'n': len(samples), 'target_tokens': total_tokens,
                  'token_nll': float(weighted_sum / total_tokens), 'batch_size': 1, 'use_cache': False}
        receipt = await table.write([record], row_ids=[label])
        print(f'Validation NLL: {record}, table={receipt["table_id"]}', flush=True)
        del model, base
        torch.cuda.empty_cache()
    print(await table.read(), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
