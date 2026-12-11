"""Resumable training-only paraphrase factory for the L4 Inkling server.

Semantic checks are model-assisted, not a substitute for independent human review.
The journal retains rejected attempts and each accepted training row for recovery.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import qualia
from tqdm import tqdm

from src.contract import ROSTER_ID, build_system_prompt, parse_model_output
from src.rewards import _normalize
from src.teacher_judge import extract_json_object

ROSTER_NAMES = (
    ('quick_reader', 'code_crafter', 'layout_artist', 'deep_planner'),
    ('source_scout', 'script_engineer', 'visual_maker', 'systems_thinker'),
    ('rapid_lookup', 'build_specialist', 'design_operator', 'architecture_analyst'),
    ('doc_searcher', 'test_implementer', 'media_designer', 'research_advisor'),
    ('light_auditor', 'software_builder', 'interface_expert', 'strategy_debugger'),
    ('index_explorer', 'code_worker', 'screen_stylist', 'reasoning_expert'),
)
CANONICAL = tuple(ROSTER_ID)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def local_chat(url: str, messages: list[dict], seed: int, max_tokens: int, temperature: float) -> str:
    payload = json.dumps({'model': 'inkling-2-mini', 'messages': messages, 'temperature': temperature,
                          'max_tokens': max_tokens, 'top_p': 0.95, 'seed': seed,
                          'reasoning_effort': 'none', 'reasoning_budget_tokens': 100}).encode('utf-8')
    request = urllib.request.Request(url.rstrip('/') + '/chat/completions', data=payload,
                                     headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=180) as response:
        choice = json.load(response)['choices'][0]
    if choice.get('finish_reason') != 'stop':
        raise ValueError(f'incomplete generation: {choice.get("finish_reason")}')
    text = choice['message'].get('content')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty final response')
    return text.strip()


def protected_terms(row: dict) -> list[str]:
    source = row['messages'][-1]['content']
    protected = list(row['gold'].get('brief_must_preserve', []))
    protected.extend(re.findall(r'`([^`]+)`', source))
    protected.extend(re.findall(r'(?<![\w.])\d+(?:\.\d+)?(?:%|[A-Za-z]+)?', source))
    return list(dict.fromkeys(term for term in protected if term and term in source))


def build_roster(index: int) -> tuple[dict, dict]:
    names = ROSTER_NAMES[index % len(ROSTER_NAMES)]
    mapping = dict(zip(CANONICAL, names))
    return {mapping[name]: copy.deepcopy(ROSTER_ID[name]) for name in CANONICAL}, mapping


def remap_row(source: dict, rewritten: str, index: int, attempt: int) -> dict:
    roster, mapping = build_roster(index)
    row = copy.deepcopy(source)
    row['id'] = f"{source['id']}_l4v2_{attempt:06d}"
    row['roster_name'] = f'synthetic_v2_{index % 6 + 1}'
    row['roster'] = roster
    row['source_id'] = source['id']
    row['messages'][0]['content'] = build_system_prompt(roster=roster, few_shot=False)
    row['messages'][-1]['content'] = rewritten
    row['target'] = re.sub(r'\b(?:' + '|'.join(map(re.escape, CANONICAL)) + r')\b',
                           lambda match: mapping[match.group(0)], row['target'])
    if 'expected_roles' in row['gold']:
        row['gold']['expected_roles'] = [mapping.get(role, role) for role in row['gold']['expected_roles']]
    parsed = parse_model_output(row['target'], roster=roster)
    if not parsed.schema_valid or not parsed.parsed_json or parsed.parsed_json['mode'] != row['gold']['expected_mode']:
        raise ValueError(f"invalid remapped training target: {row['id']} {parsed.schema_errors}")
    return row


def generate_messages(row: dict, terms: list[str]) -> list[dict]:
    lang = row['lang']
    style = ('Português brasileiro informal e curto, estilo chat, sem inventar requisitos'
             if lang == 'pt' else 'concise natural English developer chat, without inventing requirements')
    sys = (f'Rewrite the request in {style}. Keep exactly the same task, facts, critical constraints '
           'and clarity or ambiguity. Do not answer the request. Preserve every listed term literally. '
           'Return only the rewritten request, without quotation marks or comments.')
    return [{'role': 'system', 'content': sys},
            {'role': 'user', 'content': f"Terms to preserve: {json.dumps(terms, ensure_ascii=False)}\nRequest:\n{row['messages'][-1]['content']}"}]


def validation_messages(row: dict, candidate: str) -> list[dict]:
    sys = ('You audit a paraphrase for training data. Compare original and rewrite conservatively. '
           'Reject if any factual requirement, number, file, scope, ambiguity, or task changed or was added. '
           'Do not treat spelling or informal wording as a change. The result must stay in the original language. '
           'Decide whether the rewrite is sufficiently clear to dispatch as-is or requires clarification. '
           'Return exactly this JSON object, replacing values as appropriate: '
           '{"equivalent":true,"same_language":true,"mode":"dispatch"}. '
           'The two first values must be JSON booleans; mode is "dispatch" or "clarify".')
    user = f"Original ({row['lang']}):\n{row['messages'][-1]['content']}\n\nRewrite:\n{candidate}"
    return [{'role': 'system', 'content': sys}, {'role': 'user', 'content': user}]


def quotas(count: int) -> dict[tuple[str, str], int]:
    pt = round(count * 0.70)
    en = count - pt
    pt_hard, en_hard = round(pt * 0.8), round(en * 0.8)
    return {('pt', 'hard'): pt_hard, ('en', 'hard'): en_hard,
            ('pt', 'other'): pt - pt_hard, ('en', 'other'): en - en_hard}


def hard_only_targets(count: int, existing_counts: dict[tuple[str, str], int]) -> dict[tuple[str, str], int]:
    pt = round(count * 0.70)
    en = count - pt
    if existing_counts[('pt', 'other')] > pt or existing_counts[('en', 'other')] > en:
        raise ValueError('Existing examples already exceed the requested language quotas')
    return {('pt', 'hard'): pt - existing_counts[('pt', 'other')],
            ('en', 'hard'): en - existing_counts[('en', 'other')],
            ('pt', 'other'): existing_counts[('pt', 'other')],
            ('en', 'other'): existing_counts[('en', 'other')]}


def factory(input_path: Path, output_path: Path, teacher_url: str, count: int, seed: int, ready: Path | None,
            hard_only_remaining: bool = False, varied_prompt: bool = False) -> None:
    with input_path.open(encoding='utf-8') as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    pools = {(lang, kind): [] for lang, kind in quotas(count)}
    for row in source:
        if len(row['messages']) != 2 or row['messages'][-1]['role'] != 'user':
            continue
        kind = 'hard' if row['archetype'] == 'clear_short_hard_neg' and row['gold']['expected_mode'] == 'dispatch' else 'other'
        pools[(row['lang'], kind)].append(row)
    if any(not pool for pool in pools.values()):
        raise ValueError('At least one requested language/archetype pool is empty')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    journal = output_path.with_suffix('.journal.jsonl')
    manifest = output_path.with_suffix('.factory.json')
    config = {'source_sha256': digest(input_path), 'count': count, 'seed': seed, 'teacher_url': teacher_url,
              'rosters': ROSTER_NAMES, 'policy': 'training-only; paraphrase + same-model semantic audit'}
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
            raise ValueError('Existing factory manifest differs; use a new output path')
    else:
        if output_path.exists() or journal.exists():
            raise FileExistsError('Output/journal exists without a matching factory manifest')
        manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    history = []
    if journal.exists():
        with journal.open(encoding='utf-8') as handle:
            history = [json.loads(line) for line in handle if line.strip()]
    accepted = [item['row'] for item in history if item['accepted']]
    counts = {key: 0 for key in pools}
    for item in history:
        if item['accepted']:
            counts[(item['lang'], item['kind'])] += 1
    seen = {_normalize(row['messages'][-1]['content']) for row in source + accepted}
    targets_path = output_path.with_suffix('.targets.json')
    new_policy = False
    if targets_path.exists():
        policy = json.loads(targets_path.read_text(encoding='utf-8'))
        if policy['hard_only_remaining'] != hard_only_remaining or policy['varied_prompt'] != varied_prompt:
            raise ValueError('Resume flags differ from the recorded target policy')
        targets = {(lang, kind): policy['targets'][f'{lang}:{kind}'] for lang, kind in pools}
    else:
        targets = hard_only_targets(count, counts) if hard_only_remaining else quotas(count)
        policy = {'hard_only_remaining': hard_only_remaining, 'varied_prompt': varied_prompt,
                  'policy_start_attempt': len(history),
                  'targets': {f'{lang}:{kind}': value for (lang, kind), value in targets.items()}}
        targets_path.write_text(json.dumps(policy, indent=2), encoding='utf-8')
        new_policy = True
    if len(accepted) > count:
        raise ValueError('Journal contains more accepted examples than requested')
    table = qualia.table('lfm3-data-factory-l4-20261202', title='Training data factory progress')
    consecutive_errors = 0
    consecutive_rejections = 0
    if not new_policy:
        for item in reversed(history):
            if item['accepted']:
                break
            consecutive_rejections += 1
    with journal.open('a', encoding='utf-8') as handle, tqdm(total=count, initial=len(accepted), desc='Validated examples') as progress:
        while len(accepted) < count:
            remaining = [key for key in pools if counts[key] < targets[key]]
            key = max(remaining, key=lambda item: (targets[item] - counts[item]) / targets[item])
            attempt = len(history)
            rng = random.Random(seed + attempt)
            row = rng.choice(pools[key])
            terms = protected_terms(row)
            result = {'attempt': attempt, 'source_id': row['id'], 'lang': key[0], 'kind': key[1], 'accepted': False,
                      'prompt_revision': 'varied-v1' if varied_prompt else 'baseline-v1'}
            try:
                messages = generate_messages(row, terms)
                if varied_prompt:
                    messages[0]['content'] += (' Use substantially different sentence structure and vocabulary, '
                        'while retaining the same explicit content and preserving literal terms. '
                        'Do not merely change accents, punctuation or politeness.')
                candidate = local_chat(teacher_url, messages, seed + attempt, 512, 0.8).strip('"\' ')
                norm = _normalize(candidate)
                if len(candidate) < 12 or len(candidate) > 800 or norm in seen:
                    raise ValueError('invalid length or duplicate')
                if any(_normalize(term) not in norm for term in terms):
                    raise ValueError('protected term missing')
                audit_raw = local_chat(teacher_url, validation_messages(row, candidate), seed + attempt + 1000000, 512, 0.0)
                audit = extract_json_object(audit_raw)
                if not audit or audit.get('equivalent') is not True or audit.get('same_language') is not True or audit.get('mode') != row['gold']['expected_mode']:
                    raise ValueError('semantic audit failed')
                new_row = remap_row(row, candidate, len(accepted), attempt)
                result.update({'accepted': True, 'row': new_row, 'audit': audit})
                seen.add(norm)
                counts[key] += 1
                accepted.append(new_row)
                progress.update(1)
                consecutive_errors = 0
                consecutive_rejections = 0
            except Exception as error:
                consecutive_rejections += 1
                result['reason'] = f'{type(error).__name__}: {error}'
                if not isinstance(error, ValueError):
                    consecutive_errors += 1
            handle.write(json.dumps(result, ensure_ascii=False) + '\n')
            handle.flush()
            history.append(result)
            if consecutive_errors >= 5:
                raise RuntimeError('Five consecutive server errors; journal preserved')
            if consecutive_rejections >= 50:
                raise RuntimeError('Fifty consecutive rejected examples; journal preserved')
            if len(history) % 10 == 0:
                rec = {'run': output_path.stem, 'attempts': len(history), 'accepted': len(accepted),
                       'pt': sum(counts[("pt", kind)] for kind in ('hard', 'other')),
                       'en': sum(counts[("en", kind)] for kind in ('hard', 'other')),
                       'hard': sum(counts[(lang, 'hard')] for lang in ('pt', 'en'))}
                asyncio.run(table.write([rec], row_ids=[f'{output_path.stem}:{len(history)}']))
                progress.set_postfix(attempts=len(history))
    if counts != targets or len({row['id'] for row in source + accepted}) != len(source) + len(accepted):
        raise ValueError('Quota or unique ID verification failed')
    if count >= 6 and {row['roster_name'] for row in accepted} != {f'synthetic_v2_{i}' for i in range(1, 7)}:
        raise ValueError('Six synthetic rosters not represented')
    temp = output_path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        for row in source + accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(temp, output_path)
    with output_path.open(encoding='utf-8') as handle:
        disk_rows = [json.loads(line) for line in handle if line.strip()]
    if disk_rows != source + accepted:
        raise ValueError('Re-read dataset differs from the accepted journal and source')
    if len({_normalize(row['messages'][-1]['content']) for row in accepted}) != len(accepted):
        raise ValueError('Duplicate generated text detected on disk')
    for row in disk_rows[len(source):]:
        parsed = parse_model_output(row['target'], roster=row['roster'])
        if not parsed.schema_valid or parsed.parsed_json['mode'] != row['gold']['expected_mode']:
            raise ValueError(f"Invalid target after re-reading {row['id']}")
        if any(role not in row['roster'] for role in row['gold'].get('expected_roles', [])):
            raise ValueError(f"Invalid gold role after re-reading {row['id']}")
    receipt = {'dataset_sha256': digest(output_path), 'source_sha256': digest(input_path),
               'original_count': len(source), 'new_count': len(accepted), 'attempts': len(history),
               'new_pt': sum(counts[("pt", kind)] for kind in ('hard', 'other')),
               'new_en': sum(counts[("en", kind)] for kind in ('hard', 'other')),
               'new_hard': sum(counts[(lang, 'hard')] for lang in ('pt', 'en')),
               'new_rosters': 6 if count >= 6 else count,
               'policy_start_attempt': policy['policy_start_attempt'],
               'hard_only_remaining': hard_only_remaining, 'varied_prompt': varied_prompt,
               'semantic_review': 'same-model automated audit; independent human review still required',
               'diversity_limit': 'paraphrases of existing train families, not independent tasks'}
    if ready is not None:
        ready_tmp = ready.with_name(ready.name + '.tmp')
        ready_tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(ready_tmp, ready)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
