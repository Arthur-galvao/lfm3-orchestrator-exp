"""Paired, training-only paraphrase prompt probe; never touches test splits."""
import asyncio
import difflib
import json
import random
import sys
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_factory_l4 import generate_messages, local_chat, protected_terms, validation_messages
from src.rewards import _normalize
from src.teacher_judge import extract_json_object


def main():
    with (ROOT / 'data/train_seed.jsonl').open(encoding='utf-8') as handle:
        pool = [row for row in map(json.loads, handle) if row['archetype'] == 'clear_short_hard_neg' and len(row['messages']) == 2]
    rows = random.Random(483).sample(pool, 10)
    table = qualia.table('lfm3-paraphrase-diversity-pilot', title='Paired paraphrase prompt probe')
    output = ROOT / 'outputs/paraphrase_diversity_probe.jsonl'
    observations = []
    with output.open('w', encoding='utf-8') as handle:
        for row in tqdm(rows, desc='Paired training prompts'):
            for method in ('original', 'varied'):
                messages = generate_messages(row, protected_terms(row))
                if method == 'varied':
                    messages[0]['content'] += (' Use substantially different sentence structure and vocabulary, '
                        'while retaining the same explicit content and preserving literal terms. '
                        'Do not merely change accents, punctuation or politeness.')
                item = {'method': method, 'source_id': row['id'], 'language': row['lang'], 'completed': False,
                        'auditor_pass': False, 'terms_preserved': False, 'character_similarity': 0.0}
                try:
                    candidate = local_chat('http://127.0.0.1:8082/v1', messages, 483, 512, 0.8).strip('"\' ')
                    terms = protected_terms(row)
                    item.update({'completed': True, 'terms_preserved': all(_normalize(t) in _normalize(candidate) for t in terms),
                                 'character_similarity': difflib.SequenceMatcher(None, row['messages'][-1]['content'].casefold(), candidate.casefold(), autojunk=False).ratio()})
                    audit = extract_json_object(local_chat('http://127.0.0.1:8082/v1', validation_messages(row, candidate), 1000483, 512, 0.0))
                    item['auditor_pass'] = bool(audit and audit.get('equivalent') is True and audit.get('same_language') is True and audit.get('mode') == row['gold']['expected_mode'])
                    handle.write(json.dumps({'source_id': row['id'], 'method': method, 'candidate': candidate, 'audit': audit}, ensure_ascii=False) + '\n')
                    handle.flush()
                except Exception as error:
                    print(f"{method}/{row['id']}: {type(error).__name__}: {error}", flush=True)
                observations.append(item)
    receipt = asyncio.run(table.write(observations, row_ids=[f"{row['source_id']}:{row['method']}" for row in observations]))
    print('Pilot table', receipt['table_id'], 'rows', len(observations), flush=True)


if __name__ == '__main__':
    main()
