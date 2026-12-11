"""Inspect a single audit rejection without relaxing the acceptance criteria."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_factory_l4 import generate_messages, local_chat, protected_terms, validation_messages
from src.teacher_judge import extract_json_object


def main():
    with (ROOT / 'data/train_seed.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    row = next(row for row in rows if row['id'] == 'cl_grpo_reward_missing_id_en_0')
    candidate = local_chat('http://127.0.0.1:8082/v1', generate_messages(row, protected_terms(row)), 1047, 320, 0.8)
    raw = local_chat('http://127.0.0.1:8082/v1', validation_messages(row, candidate), 1001047, 512, 0.0)
    print('SOURCE', row['messages'][-1]['content'])
    print('EXPECTED', row['gold']['expected_mode'])
    print('CANDIDATE', candidate)
    print('AUDIT', extract_json_object(raw))


if __name__ == '__main__':
    main()
