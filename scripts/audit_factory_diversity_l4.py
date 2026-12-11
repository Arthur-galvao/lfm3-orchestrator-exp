"""Record diversity diagnostics from the current accepted factory journal."""
import asyncio
import collections
import difflib
import json
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / 'data/train_seed.jsonl').open(encoding='utf-8') as handle:
        source = {row['id']: row for row in map(json.loads, handle)}
    with (ROOT / 'data/train_expanded_v2.journal.jsonl').open(encoding='utf-8') as handle:
        records = [row for row in map(json.loads, handle) if row['accepted']]
    groups = collections.defaultdict(list)
    for record in records:
        seed = source[record['source_id']]
        original = seed['messages'][-1]['content']
        rewritten = record['row']['messages'][-1]['content']
        groups[seed['family_id']].append(difflib.SequenceMatcher(None, original.casefold(), rewritten.casefold(), autojunk=False).ratio())
    measured = [{'family_id': family, 'accepted_n': len(values), 'snapshot_n': len(records),
                 'mean_character_similarity': sum(values) / len(values)}
                for family, values in sorted(groups.items())]
    receipt = asyncio.run(qualia.table('lfm3-factory-diversity-l4', title='Factory family and text similarity').write(
        measured, row_ids=[f"{len(records)}:{row['family_id']}" for row in measured]))
    print('snapshot accepted', len(records), 'families', len(measured), 'table', receipt['table_id'])
    for row in measured:
        print(row)


if __name__ == '__main__':
    main()
