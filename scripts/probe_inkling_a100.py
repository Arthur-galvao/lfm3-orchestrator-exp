"""Check the live judge using labeled train examples from both action classes."""
import asyncio
import json
import sys
import time
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_eggroll_a100 import StrictJudgeClient
from src.contract import parse_model_output
from src.teacher_judge import judge_xyz, resolve_roster


async def main():
    train = [json.loads(line) for line in (ROOT / 'data/train_seed.jsonl').read_text().splitlines() if line.strip()]
    modes = ('dispatch', 'clarify') if '--both' in sys.argv else ('dispatch',)
    selected = [next(row for row in train if row['gold']['expected_mode'] == mode) for mode in modes]
    client = StrictJudgeClient(base_url='http://127.0.0.1:8081/v1', model='inkling-2-mini', timeout=180, max_retries=1)
    if not client.healthcheck():
        raise RuntimeError('Judge unavailable')
    table = qualia.table('lfm3-inkling-a100-probe-20261202', title='Inkling judge smoke test')
    for row in tqdm(selected, desc='Judge train examples'):
        parsed = parse_model_output(row['target'], roster=resolve_roster(row.get('roster_name', 'id')))
        if not parsed.schema_valid or parsed.parsed_json is None:
            raise RuntimeError('Training target is not valid under the contract')
        start = time.monotonic()
        result = judge_xyz(client, row['messages'], parsed.parsed_json, row['gold'])
        record = {'example_id': row['id'], 'mode': row['gold']['expected_mode'], 'judge_ok': bool(result['judge_ok']),
                  'x': float(result['x']) if result['judge_ok'] else None,
                  'y': float(result['y']) if result['judge_ok'] else None,
                  'z': float(result['z']) if result['judge_ok'] else None,
                  'seconds': float(time.monotonic() - start)}
        receipt = await table.write([record], row_ids=[row['id']])
        print(f"Judge example={row['id']} ok={record['judge_ok']} table={receipt['table_id']}", flush=True)
        if not record['judge_ok']:
            raise RuntimeError('Judge returned invalid or incomplete X/Y/Z response')
    print(await table.read(), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
