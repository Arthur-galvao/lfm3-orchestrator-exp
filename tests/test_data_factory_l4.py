"""CPU checks for L4 data-factory bookkeeping and roster-consistent targets."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output
from src.data_factory_l4 import build_roster, factory, hard_only_targets, protected_terms, quotas, remap_row

ROOT = Path(__file__).resolve().parents[1]


class FactoryTests(unittest.TestCase):
    def test_quota_is_exact(self):
        q = quotas(1000)
        self.assertEqual(q[('pt', 'hard')] + q[('pt', 'other')], 700)
        self.assertEqual(q[('en', 'hard')] + q[('en', 'other')], 300)
        self.assertEqual(q[('pt', 'hard')] + q[('en', 'hard')], 800)

    def test_remaining_hard_targets_preserve_other_examples(self):
        existing = {('pt', 'hard'): 178, ('en', 'hard'): 77, ('pt', 'other'): 45, ('en', 'other'): 19}
        target = hard_only_targets(1000, existing)
        self.assertEqual(target[('pt', 'hard')] + target[('pt', 'other')], 700)
        self.assertEqual(target[('en', 'hard')] + target[('en', 'other')], 300)
        self.assertEqual(target[('pt', 'other')], existing[('pt', 'other')])
        self.assertEqual(target[('en', 'other')], existing[('en', 'other')])

    def test_synthetic_roles_are_disjoint_and_targets_valid(self):
        with (ROOT / 'data/train_seed.jsonl').open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        names_seen = set()
        for index in range(6):
            roster, mapping = build_roster(index)
            self.assertFalse(set(roster) & (set(ROSTER_ID) | set(ROSTER_OOD) | names_seen))
            names_seen |= set(roster)
            self.assertEqual(set(mapping), set(ROSTER_ID))
            for row in rows:
                if len(row['messages']) != 2:
                    continue
                result = remap_row(row, row['messages'][-1]['content'], index, index)
                parsed = parse_model_output(result['target'], roster=roster)
                self.assertTrue(parsed.schema_valid, (row['id'], parsed.schema_errors))
                self.assertEqual(parsed.parsed_json['mode'], row['gold']['expected_mode'])

    def test_factory_end_to_end_with_mock_teacher(self):
        source = ROOT / 'data/train_seed.jsonl'
        with source.open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        modes = {row['messages'][-1]['content']: row['gold']['expected_mode'] for row in rows}
        class FakeTable:
            async def write(self, records, row_ids):
                return {'table_id': 'mock-table'}
        def fake_chat(url, messages, seed, max_tokens, temperature):
            text = messages[-1]['content']
            if text.startswith('Terms to preserve:'):
                original = text.split('\nRequest:\n', 1)[1]
                return original + f' variant{seed}'
            original = text.split('):\n', 1)[1].split('\n\nRewrite:', 1)[0]
            return json.dumps({'equivalent': True, 'same_language': True, 'mode': modes[original]})
        with tempfile.TemporaryDirectory() as folder, patch('src.data_factory_l4.local_chat', fake_chat), patch('src.data_factory_l4.qualia.table', return_value=FakeTable()):
            output, ready = Path(folder) / 'out.jsonl', Path(folder) / 'ready'
            factory(source, output, 'http://127.0.0.1:1/v1', 10, 42, ready)
            with output.open(encoding='utf-8') as handle:
                written = [json.loads(line) for line in handle]
            meta = json.loads(ready.read_text())
            self.assertEqual(len(written), len(rows) + 10)
            self.assertEqual((meta['new_pt'], meta['new_en'], meta['new_hard'], meta['new_rosters']), (7, 3, 8, 6))

    def test_protected_terms_are_in_source(self):
        with (ROOT / 'data/train_seed.jsonl').open(encoding='utf-8') as handle:
            row = json.loads(next(handle))
        self.assertTrue(all(term in row['messages'][-1]['content'] for term in protected_terms(row)))


if __name__ == '__main__':
    unittest.main()
