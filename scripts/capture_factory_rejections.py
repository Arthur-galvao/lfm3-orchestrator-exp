"""Recover rejection counts from the factory smoke-test journal."""
import asyncio
import collections
import json
from pathlib import Path
import qualia


def main():
    journal = Path('lfm3-orchestrator-exp/outputs/train_factory_smoke.journal.jsonl')
    with journal.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    counts = collections.Counter(row.get('reason', 'accepted') for row in rows)
    records = [{'reason': reason, 'count': count, 'attempts': len(rows)} for reason, count in counts.items()]
    receipt = asyncio.run(qualia.table('lfm3-factory-smoke-rejections', title='Factory smoke rejection reasons').write(
        records, row_ids=[record['reason'] for record in records]))
    print('Recovered from', journal, records, 'table', receipt['table_id'])


if __name__ == '__main__':
    main()
