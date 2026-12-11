"""Recover matched calibration statistics from completed per-example evaluations."""
import argparse
import asyncio
import json
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--splits', nargs='+', choices=('id', 'ood'), default=['id', 'ood'])
    args = parser.parse_args()
    records = []
    for run in args.runs:
        for split in args.splits:
            scored = read_jsonl(ROOT / 'outputs' / f'eval_{run}_{split}.jsonl')
            expected = read_jsonl(ROOT / 'data' / f'eval_immutable_{split}.jsonl')
            if len(scored) != len(expected) or [row['id'] for row in scored] != [row['id'] for row in expected]:
                raise ValueError(f'{run}/{split} is partial or mismatched')
            dispatch = [row for row in scored if row['expected_mode'] == 'dispatch']
            clarify = [row for row in scored if row['expected_mode'] == 'clarify']
            if not dispatch or not clarify:
                raise ValueError('Both calibration populations must be nonempty')
            records.append({'run': run, 'split': split, 'n': len(scored), 'n_dispatch': len(dispatch), 'n_clarify': len(clarify),
                'over_asking_rate': float(sum(float(row['over_asking']) for row in dispatch) / len(dispatch)),
                'premature_dispatch_rate': float(sum(float(row['premature_dispatch']) for row in clarify) / len(clarify))})
    table = qualia.table('lfm3-calibration-eval-20261202', title='Calibration on complete evaluation splits')
    receipt = await table.write(records, row_ids=[f"{row['run']}:{row['split']}" for row in records])
    print(f'Calibration table={receipt["table_id"]}; records={records}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
