"""Measure JSON parseability by gold mode for complete evaluation artifacts."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--splits', nargs='+', choices=('id', 'ood'), default=['id', 'ood'])
    args = parser.parse_args()
    records = []
    for run in args.runs:
        for split in args.splits:
            rows = read_rows(ROOT / 'outputs' / f'eval_{run}_{split}.jsonl')
            expected = read_rows(ROOT / 'data' / f'eval_immutable_{split}.jsonl')
            if len(rows) != len(expected) or [row['id'] for row in rows] != [row['id'] for row in expected]:
                raise ValueError(f'{run}/{split} is partial or mismatched')
            roster = ROSTER_ID if split == 'id' else ROSTER_OOD
            parsed = [parse_model_output(row['raw_text'], roster=roster) for row in rows]
            if any(bool(row['format_valid']) != item.schema_valid for row, item in zip(rows, parsed)):
                raise ValueError('Saved format validity does not match parser')
            dispatch = [i for i, row in enumerate(rows) if row['expected_mode'] == 'dispatch']
            clarify = [i for i, row in enumerate(rows) if row['expected_mode'] == 'clarify']
            records.append({'run': run, 'split': split, 'n': len(rows),
                'json_valid_rate': sum(item.json_valid for item in parsed) / len(rows),
                'schema_valid_rate': sum(item.schema_valid for item in parsed) / len(rows),
                'dispatch_json_valid_rate': sum(parsed[i].json_valid for i in dispatch) / len(dispatch),
                'clarify_json_valid_rate': sum(parsed[i].json_valid for i in clarify) / len(clarify)})
    table = qualia.table('lfm3-format-eval-20261202', title='Format validity on complete evaluation splits')
    receipt = await table.write(records, row_ids=[f"{row['run']}:{row['split']}" for row in records])
    print(f'Format table={receipt["table_id"]}; records={records}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
