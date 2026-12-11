"""Read-only checks of saved splits and scoring edge cases; no model required."""
import asyncio
import json
import runpy
from pathlib import Path
import sys

import qualia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID
from src.rewards import score_prediction


def main():
    data = {name: [json.loads(line) for line in (ROOT / 'data' / f'{name}.jsonl').read_text().splitlines() if line.strip()]
            for name in ('train_seed', 'train_grpo', 'val', 'eval_immutable_id', 'eval_immutable_ood')}
    records = []
    for left, right in [('train_seed', 'val'), ('train_seed', 'eval_immutable_id'), ('train_seed', 'eval_immutable_ood'), ('val', 'eval_immutable_id')]:
        families = {r['family_id'] for r in data[left]} & {r['family_id'] for r in data[right]}
        conversations = lambda rows: {json.dumps([m for m in r['messages'] if m['role'] != 'system'], sort_keys=True, ensure_ascii=False) for r in rows}
        overlap = conversations(data[left]) & conversations(data[right])
        records.append({'check': f'{left} vs {right}', 'result': f'family overlap={len(families)}, exact conversation overlap={len(overlap)}'})
    id_f = {r['family_id'] for r in data['eval_immutable_id']}
    ood_f = {r['family_id'] for r in data['eval_immutable_ood']}
    records.append({'check': 'ID versus OOD families', 'result': f'shared={len(id_f & ood_f)}, ID={len(id_f)}, OOD={len(ood_f)}'})
    system_counts = sorted({sum(m['role'] == 'system' for m in r['messages']) for r in data['train_grpo']})
    records.append({'check': 'EGGROLL input system messages', 'result': f'existing system counts={system_counts}; trainer prepends another'})
    row = next(r for r in data['eval_immutable_id'] if r['gold']['expected_mode'] == 'clarify')
    obj = json.loads(row['target'].split('</think>')[-1])
    obj['questions'] = [{'slot': slot['slot'], 'question': 'Banana banana?'} for slot in row['gold']['missing_slots']]
    score = score_prediction(json.dumps(obj), row['gold'], roster=ROSTER_ID)
    records.append({'check': 'irrelevant clarification with matching slot labels', 'result': f"example={row['id']}, schema_valid={score.format_valid}, composite={score.composite}, question_score={score.question_score}"})
    row2 = next(r for r in data['eval_immutable_id'] if r['gold']['expected_mode'] == 'dispatch' and len(r['gold']['expected_roles']) > 1)
    obj2 = json.loads(row2['target'].split('</think>')[-1])
    for step in obj2['plan']:
        step['depends_on'] = [step['step_id']]
    score2 = score_prediction(json.dumps(obj2), row2['gold'], roster=ROSTER_ID)
    records.append({'check': 'self-dependent task graph', 'result': f"example={row2['id']}, schema_valid={score2.format_valid}, composite={score2.composite}, parallel_score={score2.parallel_score}"})
    obj2['plan'][0]['agent_role'] = []
    try:
        score_prediction(json.dumps(obj2), row2['gold'], roster=ROSTER_ID)
    except Exception as e:
        records.append({'check': 'invalid role type handling', 'result': f'{type(e).__name__}: {e}'})
    tests = runpy.run_path(str(ROOT / 'tests' / 'test_contract_and_rewards.py'))
    for name in ('test_truncated_think_rejected_as_empty_answer', 'test_clarify_gold_scores_high_and_penalizes_over_asking', 'test_ood_roster_routing_validation', 'test_seed_dataset_zero_leakage_and_targets_score_perfectly', 'test_teacher_judge_parsing_and_anti_reward_hacking_gate'):
        try:
            tests[name]()
            result = 'passed'
        except Exception as exc:
            result = f'{type(exc).__name__}: {exc}'
        records.append({'check': name, 'result': result})
    for rec in records:
        print(f"{rec['check']}: {rec['result']}", flush=True)
    async def capture():
        table = qualia.table('lfm3-cpu-audit-checks', title='CPU audit checks')
        receipt = await table.write(records, row_ids=[f'T-4fc6d69258b1:{i}' for i in range(len(records))])
        print('Table receipt:', receipt, flush=True)
    asyncio.run(capture())


if __name__ == '__main__':
    main()
