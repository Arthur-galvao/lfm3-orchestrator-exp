"""Inspect raw teacher response to one real factory generation and audit request."""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_factory_l4 import generate_messages, protected_terms, validation_messages


def request(messages, max_tokens):
    body = {'model': 'inkling-2-mini', 'messages': messages, 'temperature': 0.0,
            'max_tokens': max_tokens, 'reasoning_effort': 'none', 'reasoning_budget_tokens': 100}
    req = urllib.request.Request('http://127.0.0.1:8082/v1/chat/completions',
                                 data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def main():
    with (ROOT / 'data/train_seed.jsonl').open() as handle:
        row = json.loads(next(handle))
    generated = request(generate_messages(row, protected_terms(row)), 320)
    print('GENERATION', json.dumps(generated['choices'][0], ensure_ascii=False), flush=True)
    content = generated['choices'][0]['message'].get('content') or row['messages'][-1]['content']
    audited = request(validation_messages(row, content), 512)
    print('AUDIT', json.dumps(audited['choices'][0], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
