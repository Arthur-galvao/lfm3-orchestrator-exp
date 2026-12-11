"""Recover group and rejection counts from the interrupted production journal."""
import asyncio
import collections
import json
from pathlib import Path
import qualia


def main():
    journal = Path('lfm3-orchestrator-exp/data/train_expanded_v2.journal.jsonl')
    with journal.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    tail = rows[-50:]
    counts = collections.Counter((row['lang'], row['kind'], row.get('reason', 'accepted')) for row in tail)
    records = [{'lang': key[0], 'kind': key[1], 'reason': key[2], 'count': value, 'tail_n': len(tail),
                'accepted_total': sum(row['accepted'] for row in rows), 'attempts_total': len(rows)}
               for key, value in counts.items()]
    receipt = asyncio.run(qualia.table('lfm3-factory-stop-l4', title='Factory interruption diagnostic').write(
        records, row_ids=[f"{r['lang']}:{r['kind']}:{r['reason']}" for r in records]))
    print('Journal diagnostic', records, 'table', receipt['table_id'])


if __name__ == '__main__':
    main()
