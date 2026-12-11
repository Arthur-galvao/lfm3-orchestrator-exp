"""Test evaluation resumption without a GPU or external model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from scripts.evaluate import evaluate_split


class Inputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return 'prompt<think>'

    def __call__(self, text, return_tensors):
        return Inputs(input_ids=torch.tensor([[1, 2]]))

    def decode(self, tokens, skip_special_tokens):
        return 'reasoning</think>' + json.dumps({
            'mode': 'clarify', 'draft_understanding': 'A sufficiently long understanding',
            'questions': [{'slot': 'target', 'question': 'What is the target?'}],
        })


class FakeModel:
    device = 'cpu'
    calls = 0

    def generate(self, **kwargs):
        self.calls += 1
        return torch.tensor([[1, 2, 3]])


def test_resume_preserves_existing_rows_and_scores():
    row = {'id': 'one', 'archetype': 'test', 'lang': 'en',
           'messages': [{'role': 'user', 'content': 'A question'}],
           'gold': {'expected_mode': 'clarify', 'missing_slots': [{'slot': 'target', 'cues': ['target']}]}}
    second = dict(row, id='two')
    model, tokenizer = FakeModel(), FakeTokenizer()
    with TemporaryDirectory() as temp, patch('scripts.evaluate.append_results_tsv'):
        path = Path(temp) / 'result.jsonl'
        first = evaluate_split(model, tokenizer, 'val', [row], False, 10, path, 'smoke', 'none', False, 42, False)
        second_summary = evaluate_split(model, tokenizer, 'val', [row, second], False, 10, path, 'smoke', 'none', False, 42, True)
        records = [json.loads(line) for line in path.read_text().splitlines()]
    assert model.calls == 2
    assert [record['id'] for record in records] == ['one', 'two']
    assert first['n'] == 1 and second_summary['n'] == 2
    assert all(record['raw_text'].startswith('<think>') for record in records)
