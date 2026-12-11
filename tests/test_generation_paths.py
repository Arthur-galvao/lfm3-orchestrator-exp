"""CPU regression tests for EGGROLL and GRPO prompt/completion handling."""
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_eggroll import generate_batch
from scripts.train_grpo import make_reward_fn
from src.contract import ROSTER_ID, parse_model_output
from src.generation_text import restore_prefilled_think
from src.rewards import grpo_reward_value


class Encoded(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self, continuation):
        self.padding_side = 'right'
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.continuation = continuation
        self.messages_seen = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.messages_seen.append(messages)
        return 'prompt <think>'

    def __call__(self, prompts, **kwargs):
        return Encoded(input_ids=torch.ones((len(prompts), 2), dtype=torch.long))

    def decode(self, tokens, skip_special_tokens):
        return self.continuation


class FakeModel:
    device = 'cpu'

    def generate(self, input_ids, **kwargs):
        assert kwargs['use_cache'] is False
        return torch.cat([input_ids, torch.ones((input_ids.shape[0], 1), dtype=torch.long)], dim=1)


class GenerationPathTests(unittest.TestCase):
    def setUp(self):
        with (ROOT / 'data' / 'train_grpo.jsonl').open(encoding='utf-8') as f:
            self.row = json.loads(next(f))

    def test_prefill_is_detected_only_from_prompt(self):
        self.assertEqual(restore_prefilled_think('prompt <think>\n', 'unfinished'), '<think>unfinished')
        self.assertEqual(restore_prefilled_think('prompt', 'plain answer'), 'plain answer')
        self.assertEqual(restore_prefilled_think('prompt', '<think>x</think>answer'), '<think>x</think>answer')

    def test_eggroll_single_system_and_truncated_think(self):
        tok = FakeTokenizer('unclosed thought {"mode":"clarify"}')
        result = generate_batch(FakeModel(), tok, [self.row], max_new_tokens=4)
        self.assertEqual(sum(m['role'] == 'system' for m in tok.messages_seen[0]), 1)
        self.assertEqual(tok.messages_seen[0][1:], [m for m in self.row['messages'] if m['role'] != 'system'])
        self.assertEqual(tok.padding_side, 'right')
        self.assertFalse(parse_model_output(result[0], roster=ROSTER_ID).json_valid)

    def test_eggroll_refuses_truncated_prompts(self):
        class LongTokenizer(FakeTokenizer):
            def __call__(self, prompts, **kwargs):
                self.assert_truncation = kwargs['truncation']
                return Encoded(input_ids=torch.ones((len(prompts), 2049), dtype=torch.long))

        tok = LongTokenizer('anything')
        with self.assertRaisesRegex(ValueError, 'refusing silent truncation'):
            generate_batch(FakeModel(), tok, [self.row], max_new_tokens=4)
        self.assertFalse(tok.assert_truncation)
        self.assertEqual(tok.padding_side, 'right')

    def test_grpo_rewards_completed_and_unclosed_think(self):
        raw = '{"mode":"clarify"} in thought </think> {"mode":"clarify", "draft_understanding":"An adequate description", "questions":[{"slot":"task", "question":"Which task?"}]}'
        gold = {'expected_mode': 'clarify', 'missing_slots': [{'slot': 'task', 'cues': ['task']}]}
        reward = make_reward_fn()
        actual = reward(prompts=['prompt <think>'], completions=[raw], gold=[gold], roster_name=['id'])
        self.assertEqual(actual, [grpo_reward_value('<think>' + raw, gold, roster=ROSTER_ID)])
        self.assertGreater(actual[0], 0.0)
        bad = reward(prompts=['prompt <think>'], completions=['thinking {"mode":"clarify"}'], gold=[gold], roster_name=['id'])
        self.assertEqual(bad, [-0.25])
        plain = raw.split('</think>')[-1].strip()
        result = reward(prompts=['plain prompt'], completions=[plain], gold=[gold], roster_name=['id'])
        self.assertEqual(result, [grpo_reward_value(plain, gold, roster=ROSTER_ID)])

    def test_grpo_rejects_unaligned_batch(self):
        with self.assertRaises(ValueError):
            make_reward_fn()(prompts=[], completions=['x'], gold=[], roster_name=[])


if __name__ == '__main__':
    unittest.main()
