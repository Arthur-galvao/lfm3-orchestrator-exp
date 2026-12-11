import copy
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from scripts.train_grpo_v2_partial import build_grpo_rows, roster_reward
from src.rewards import grpo_reward_value

ROOT = Path(__file__).resolve().parents[1]


class DynamicRosterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [json.loads(line) for line in (ROOT / 'data/train_v2_partial_snapshot.jsonl').read_text().splitlines() if line.strip()]
        cls.seed = next(row for row in rows if 'source_id' not in row)
        cls.expanded = next(row for row in rows if 'source_id' in row)
        cls.tokenizer = Mock()
        cls.tokenizer.apply_chat_template.return_value = 'plain prompt'

    def test_real_rows_keep_rosters_and_rewards(self):
        prepared = build_grpo_rows([self.seed, self.expanded], self.tokenizer)
        self.assertNotEqual(json.loads(prepared[0]['roster_json']), json.loads(prepared[1]['roster_json']))
        actual = roster_reward([prepared[1]['prompt']], [self.expanded['target']], [prepared[1]['gold_json']], [prepared[1]['roster_json']])
        expected = grpo_reward_value(self.expanded['target'], self.expanded['gold'], roster=self.expanded['roster'])
        self.assertEqual(actual, [float(expected)])

    def test_unknown_roster_rejected(self):
        row = copy.deepcopy(self.seed)
        row['roster_name'] = 'unregistered_roster'
        row.pop('roster', None)
        with self.assertRaises(ValueError):
            build_grpo_rows([row], self.tokenizer)

    def test_gold_role_outside_roster_rejected(self):
        row = copy.deepcopy(self.expanded)
        row['gold']['expected_roles'] = ['not_an_available_role']
        with self.assertRaises(ValueError):
            build_grpo_rows([row], self.tokenizer)


if __name__ == '__main__':
    unittest.main()
