"""Evaluate a selected adapter with uncached A100 generation and auditable manifests."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from pathlib import Path

import qualia
import torch
import transformers
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import evaluate_split, load_jsonl
from scripts.train_eggroll_a100 import safe_positions


class ProgressRows(list):
    def __init__(self, rows, split):
        super().__init__(rows)
        self.split = split

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return tqdm(value, desc=f'Evaluate {self.split}', unit='example') if isinstance(key, slice) else value


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--splits', nargs='+', choices=('val', 'id', 'ood'), required=True)
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
    files = {'val': ROOT / 'data/val.jsonl', 'id': ROOT / 'data/eval_immutable_id.jsonl', 'ood': ROOT / 'data/eval_immutable_ood.jsonl'}
    table = qualia.table('lfm3-orchestrator-eval-20261202', title='Orchestrator evaluation')
    for split in args.splits:
        results_path = ROOT / 'results.tsv'
        if results_path.exists():
            with results_path.open(encoding='utf-8', newline='') as handle:
                existing = list(csv.DictReader(handle, delimiter='\t'))
            if any(row['run_id'] == args.run_id and row['split'] == split for row in existing):
                raise ValueError(f'Completed result already recorded for {args.run_id}/{split}; reconcile before rerunning')
        all_rows = load_jsonl(files[split])
        selected = all_rows[:args.max_samples] if args.max_samples else all_rows
        rows = ProgressRows(selected, split)
        output = ROOT / 'outputs' / f'eval_{args.run_id}_{split}.jsonl'
        metadata = output.with_suffix('.meta.json')
        manifest = {'model_id': args.model_id, 'adapter': str(args.adapter), 'adapter_sha256': sha256(args.adapter / 'adapter_model.safetensors'),
                    'input_sha256': sha256(files[split]), 'n': len(rows), 'run_id': args.run_id, 'split': split,
                    'seed': args.seed, 'max_new_tokens': args.max_new_tokens, 'few_shot': False, 'use_cache': False,
                    'position_workaround': 'drop explicit contiguous unpadded position_ids only',
                    'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
                    'evaluator_sha256': sha256(ROOT / 'scripts/evaluate.py'), 'wrapper_sha256': sha256(__file__),
                    'contract_sha256': sha256(ROOT / 'src/contract.py'), 'rewards_sha256': sha256(ROOT / 'src/rewards.py')}
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            if not output.exists() or not metadata.exists() or json.loads(metadata.read_text()) != manifest:
                raise ValueError('Resume requires exactly matching outputs and manifest')
        else:
            if output.exists() or metadata.exists():
                raise FileExistsError(f'Run exists: {output}')
            metadata.write_text(json.dumps(manifest, indent=2) + '\n')
        summary = evaluate_split(model, tokenizer, split, rows, False, args.max_new_tokens, output,
                                 args.run_id, str(args.adapter), use_cache=False, seed=args.seed, resume=args.resume)
        record = {'run': args.run_id, 'split': split, 'n': int(summary['n']), 'composite': float(summary['composite']),
                  'format_valid': float(summary['format_valid']), 'mode_acc': float(summary['mode_acc']),
                  'over_asking_rate': float(summary['over_asking_rate']), 'seed': args.seed,
                  'max_new_tokens': args.max_new_tokens, 'few_shot': False, 'use_cache': False}
        receipt = asyncio.run(table.write([record], row_ids=[f'{args.run_id}:{split}']))
        print(f'Evaluation table: {receipt["table_id"]}', flush=True)


if __name__ == '__main__':
    main()
