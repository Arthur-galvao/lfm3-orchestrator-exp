"""Freeze complete accepted factory records and validate the SFT snapshot."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID, build_system_prompt, parse_model_output
from src.data_factory_l4 import protected_terms
from src.rewards import _normalize


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


async def main():
    data = ROOT / 'data'
    seed_path = data / 'train_seed.jsonl'
    manifest = json.loads((data / 'train_expanded_v2.factory.json').read_text())
    seed_bytes = seed_path.read_bytes()
    if hashlib.sha256(seed_bytes).hexdigest() != manifest['source_sha256']:
        raise RuntimeError('Factory source hash differs from current seed data')
    journal_bytes = (data / 'train_expanded_v2.journal.jsonl').read_bytes()
    boundary = journal_bytes.rfind(b'\n')
    if boundary < 0:
        raise ValueError('Journal contains no complete lines')
    frozen_bytes = journal_bytes[:boundary + 1]
    attempts = [json.loads(line) for line in frozen_bytes.splitlines() if line.strip()]
    if len({item['attempt'] for item in attempts}) != len(attempts):
        raise ValueError('Duplicate journal attempt numbers')
    accepted = [item for item in attempts if item.get('accepted') is True]
    if not accepted:
        raise ValueError('No accepted rows in snapshot')
    seed = [json.loads(line) for line in seed_bytes.splitlines() if line.strip()]
    source_by_id = {row['id']: row for row in seed}
    if len(source_by_id) != len(seed):
        raise ValueError('Duplicate seed IDs')
    train_families = {row['family_id'] for row in seed}
    held_out = read_rows(data / 'val.jsonl') + read_rows(data / 'eval_immutable_id.jsonl') + read_rows(data / 'eval_immutable_ood.jsonl')
    if train_families & {row['family_id'] for row in held_out}:
        raise ValueError('Train and held-out family overlap')
    seen_text = {_normalize(row['messages'][-1]['content']) for row in seed}
    for item in tqdm(accepted, desc='Validate accepted rows'):
        row, audit = item['row'], item['audit']
        source = source_by_id[item['source_id']]
        if row['source_id'] != source['id'] or row['family_id'] != source['family_id'] or row['lang'] != source['lang']:
            raise ValueError(f"Source mismatch: {row['id']}")
        if audit.get('equivalent') is not True or audit.get('same_language') is not True or audit.get('mode') != source['gold']['expected_mode']:
            raise ValueError(f"Audit invalid: {row['id']}")
        rewritten = row['messages'][-1]['content']
        normalized = _normalize(rewritten)
        if not 12 <= len(rewritten) <= 800 or normalized in seen_text:
            raise ValueError(f"Duplicate or length invalid: {row['id']}")
        if any(_normalize(term) not in normalized for term in protected_terms(source)):
            raise ValueError(f"Protected term missing: {row['id']}")
        seen_text.add(normalized)
        roster = row['roster']
        if row['messages'][0]['content'] != build_system_prompt(roster=roster, few_shot=False):
            raise ValueError(f"Roster/system mismatch: {row['id']}")
        parsed = parse_model_output(row['target'], roster=roster)
        if not parsed.schema_valid or parsed.parsed_json.get('mode') != row['gold']['expected_mode']:
            raise ValueError(f"Target invalid: {row['id']}")
        if any(role not in roster for role in row['gold'].get('expected_roles', [])):
            raise ValueError(f"Gold role not in roster: {row['id']}")
    combined = seed + [item['row'] for item in accepted]
    if len({row['id'] for row in combined}) != len(combined):
        raise ValueError('Duplicate IDs in snapshot')
    output = data / 'train_v2_partial_snapshot.jsonl'
    journal_copy = data / 'train_v2_partial_journal.jsonl'
    metadata_path = data / 'train_v2_partial_snapshot.meta.json'
    content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in combined).encode('utf-8')
    for path, body in ((journal_copy, frozen_bytes), (output, content)):
        with path.open('xb') as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
    if output.read_bytes() != content or journal_copy.read_bytes() != frozen_bytes:
        raise RuntimeError('Snapshot readback mismatch')
    snapshot_sha256 = hashlib.sha256(content).hexdigest()
    metadata = {'created_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': manifest['source_sha256'],
                'journal_sha256': hashlib.sha256(frozen_bytes).hexdigest(), 'snapshot_sha256': snapshot_sha256,
                'journal_attempts': len(attempts), 'accepted_count': len(accepted), 'seed_count': len(seed),
                'total_count': len(combined), 'incomplete_tail_bytes_discarded': len(journal_bytes)-len(frozen_bytes),
                'selection': 'complete journal records with accepted=true, plus all seed rows',
                'limits': 'training-family paraphrases; same-model semantic audit; not independent human review'}
    with metadata_path.open('x', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    counters = {'split': Counter({'seed': len(seed), 'accepted': len(accepted), 'total': len(combined)}),
                'language': Counter(item['lang'] for item in accepted), 'kind': Counter(item['kind'] for item in accepted),
                'family': Counter(item['row']['family_id'] for item in accepted),
                'roster': Counter(item['row']['roster_name'] for item in accepted),
                'prompt_revision': Counter(item.get('prompt_revision', 'baseline-v1') for item in accepted)}
    records = [{'category': category, 'name': name, 'n': int(count)} for category, counter in counters.items() for name, count in counter.items()]
    table = qualia.table('lfm3-sft-v2-partial-snapshot-20261202', title='Partial SFT snapshot composition')
    receipt = await table.write(records, row_ids=[f"{row['category']}:{row['name']}" for row in records])
    hash_receipt = await qualia.add_evidence('snapshot_sha256', description='SHA-256 of the frozen seed plus accepted partial SFT snapshot')
    print(f'Snapshot: {output}, accepted={len(accepted)}, seed={len(seed)}, table={receipt["table_id"]}', flush=True)
    print(f'Snapshot SHA-256: {snapshot_sha256}, receipt={hash_receipt}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
