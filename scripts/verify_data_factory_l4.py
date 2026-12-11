"""Re-read and verify the finished L4 dataset and its READY marker."""
import asyncio
import collections
import hashlib
import json
import sys
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID, ROSTER_OOD, build_system_prompt, parse_model_output
from src.rewards import _normalize


def load(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    source = load(ROOT / 'data/train_seed.jsonl')
    data_path = ROOT / 'data/train_expanded_v2.jsonl'
    rows = load(data_path)
    journal = load(ROOT / 'data/train_expanded_v2.journal.jsonl')
    accepted = [item['row'] for item in journal if item['accepted']]
    ready = json.loads((ROOT / 'data/train_expanded_v2.READY').read_text())
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert digest == ready['dataset_sha256']
    assert rows == source + accepted
    assert len(accepted) == ready['new_count'] == 1000
    assert len({row['id'] for row in rows}) == len(rows)
    assert len({_normalize(row['messages'][-1]['content']) for row in accepted}) == len(accepted)
    source_ids = {row['id'] for row in source}
    languages = collections.Counter(row['lang'] for row in accepted)
    archetypes = collections.Counter(row['archetype'] for row in accepted)
    roster_names = collections.Counter(row['roster_name'] for row in accepted)
    assert languages == {'pt': 700, 'en': 300}
    assert len(roster_names) == 6
    for row in accepted:
        roster = row['roster']
        assert row['source_id'] in source_ids
        assert not (set(roster) & (set(ROSTER_ID) | set(ROSTER_OOD)))
        assert row['messages'][0]['content'] == build_system_prompt(roster=roster, few_shot=False)
        assert all(role in roster for role in row['gold'].get('expected_roles', []))
        parsed = parse_model_output(row['target'], roster=roster)
        assert parsed.schema_valid and parsed.parsed_json['mode'] == row['gold']['expected_mode']
    hard = archetypes['clear_short_hard_neg']
    assert hard == ready['new_hard']
    records = [{'dataset': 'train_expanded_v2', 'n_original': len(source), 'n_generated': len(accepted),
                'n_pt_generated': languages['pt'], 'n_en_generated': languages['en'], 'n_hard_generated': hard,
                'n_rosters': len(roster_names), 'n_source_families': len({row['family_id'] for row in accepted}),
                'n_attempts': len(journal), 'dataset_sha256': digest}]
    receipt = asyncio.run(qualia.table('lfm3-data-factory-final-20261202', title='Expanded training data verification').write(
        records, row_ids=['train_expanded_v2']))
    print('Verified dataset:', records[0], 'table:', receipt['table_id'], flush=True)


if __name__ == '__main__':
    main()
