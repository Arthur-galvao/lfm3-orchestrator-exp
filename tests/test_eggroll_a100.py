import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from scripts.train_eggroll_a100 import StrictJudgeClient, row_roster, safe_positions, score_one
from src.rewards import grpo_reward_value

ROOT = Path(__file__).resolve().parents[1]


class EggrollSafetyTests(unittest.TestCase):
    def test_strict_judge_requires_all_finite_scores(self):
        client = StrictJudgeClient()
        response = lambda answer, finish: {'choices': [{'message': {'content': answer}, 'finish_reason': finish}]}
        with patch.object(client, '_request', return_value=response('{"x": 8, "y": 7, "z": 9}', 'stop')):
            self.assertIn('"z"', client.chat([]))
        for answer in ('{"x": 8, "y": 7}', '{"x": 8, "y": 7, "z": 11}', '{"x": 8, "y": 7, "z": true}'):
            with self.subTest(answer=answer), patch.object(client, '_request', return_value=response(answer, 'stop')):
                with self.assertRaises(ValueError):
                    client.chat([])
        with patch.object(client, '_request', return_value=response('{"x": 8, "y": 7, "z": 9}', 'length')):
            with self.assertRaises(ValueError):
                client.chat([])

    def test_deterministic_uses_real_roster_without_judge_values(self):
        rows = [json.loads(line) for line in (ROOT / 'data/train_v2_partial_snapshot.jsonl').read_text().splitlines() if line.strip()]
        row = next(item for item in rows if 'roster' in item)
        with patch('scripts.train_eggroll_a100.generate_one', return_value=row['target']):
            result = score_one(None, None, row, None, 32)
        expected = (grpo_reward_value(row['target'], row['gold'], roster=row['roster']) + 1.0) / 2.0
        self.assertEqual(result, {'total': expected, 'det': expected})
        self.assertEqual(row_roster(row), row['roster'])
        row['roster_name'] = 'unknown'
        row.pop('roster')
        with self.assertRaises(ValueError):
            row_roster(row)

    def test_safe_positions_removes_only_unpadded_arange(self):
        positions = torch.arange(4).repeat(2, 1)
        inputs, kwargs = safe_positions(None, (), {'position_ids': positions, 'attention_mask': torch.ones_like(positions)})
        self.assertEqual(inputs, ())
        self.assertNotIn('position_ids', kwargs)
        with self.assertRaises(RuntimeError):
            safe_positions(None, (), {'position_ids': positions, 'attention_mask': torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])})
        with self.assertRaises(RuntimeError):
            safe_positions(None, (), {'position_ids': positions + 1})


if __name__ == '__main__':
    unittest.main()
