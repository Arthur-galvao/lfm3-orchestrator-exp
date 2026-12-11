"""Unit tests for contract parser, reward calibration, OOD routing, and split hygiene."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_seed_dataset import build_all_splits  # noqa: E402
from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output  # noqa: E402
from src.rewards import grpo_reward_value, score_prediction  # noqa: E402


def test_truncated_think_rejected_as_empty_answer() -> None:
    raw = '<think>\nThinking about {"mode": "clarify"} without closing'
    parsed = parse_model_output(raw, roster=ROSTER_ID)
    assert not parsed.json_valid
    assert not parsed.schema_valid


def test_clarify_gold_scores_high_and_penalizes_over_asking() -> None:
    gold_clarify = {
        "expected_mode": "clarify",
        "missing_slots": [
            {"slot": "hardware_vram", "cues": ["gpu", "vram", "gb"]},
            {"slot": "dataset", "cues": ["dataset", "dados", "exemplos"]},
        ],
    }
    good_raw = "<think>Need GPU and dataset.</think>\n" + json.dumps(
        {
            "mode": "clarify",
            "draft_understanding": "Voce quer fazer fine-tuning de um modelo pequeno local.",
            "questions": [
                {"slot": "hardware_vram", "question": "Qual GPU/VRAM voce vai usar?"},
                {"slot": "dataset", "question": "Voce ja tem um dataset pronto?"},
            ],
        }
    )
    sc = score_prediction(good_raw, gold_clarify, roster=ROSTER_ID)
    assert sc.format_valid == 1.0
    assert sc.mode_correct == 1.0
    assert sc.composite >= 0.95

    # Now same clarify output on a CLEAR prompt -> must trigger over_asking penalty!
    gold_dispatch = {
        "expected_mode": "dispatch",
        "expected_roles": ["fast_researcher"],
        "expect_parallel": False,
        "brief_must_preserve": ["src/"],
    }
    sc_over = score_prediction(good_raw, gold_dispatch, roster=ROSTER_ID)
    assert sc_over.over_asking == 1.0
    assert sc_over.mode_correct == 0.0
    assert grpo_reward_value(good_raw, gold_dispatch, roster=ROSTER_ID) < 0.0


def test_ood_roster_routing_validation() -> None:
    gold_ood = {
        "expected_mode": "dispatch",
        "expected_roles": ["scout_reader", "test_builder"],
        "expect_parallel": True,
        "brief_must_preserve": ["logs/"],
    }
    good_ood = "<think>Two disjoint tasks in parallel.</think>\n" + json.dumps(
        {
            "mode": "dispatch",
            "structured_brief": {
                "goal": "Read logs/ and build script in parallel.",
                "scope": "logs/ and scripts/",
                "constraints": ["Run in parallel"],
                "done_criteria": "Both complete.",
            },
            "plan": [
                {"step_id": 1, "task": "Scan logs/ for timeouts", "agent_role": "scout_reader", "parallel_group": 1, "depends_on": [], "reason": "cheap"},
                {"step_id": 2, "task": "Write export script and tests", "agent_role": "test_builder", "parallel_group": 1, "depends_on": [], "reason": "clear spec"},
            ],
        }
    )
    sc = score_prediction(good_ood, gold_ood, roster=ROSTER_OOD)
    assert sc.format_valid == 1.0
    assert sc.routing_score == 1.0
    assert sc.parallel_score == 1.0
    assert sc.composite >= 0.95

    # Using ID role name on OOD roster must fail schema validation
    wrong_roster_raw = good_ood.replace("scout_reader", "fast_researcher")
    parsed_bad = parse_model_output(wrong_roster_raw, roster=ROSTER_OOD)
    assert not parsed_bad.schema_valid


def test_invalid_role_types_are_rejected_without_crashing() -> None:
    for role in ([], {}, None, 3):
        raw = json.dumps({
            "mode": "dispatch",
            "structured_brief": {"goal": "A goal", "scope": "A scope", "done_criteria": "Complete"},
            "plan": [{"task": "Do the task", "agent_role": role, "parallel_group": 1, "depends_on": []}],
        })
        parsed = parse_model_output(raw, roster=ROSTER_ID)
        assert not parsed.schema_valid
        assert any("agent_role invalid" in error for error in parsed.schema_errors)
        gold = {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"]}
        assert score_prediction(raw, gold, roster=ROSTER_ID).format_valid == 0.0


def test_non_list_constraints_do_not_crash_scoring() -> None:
    raw = json.dumps({"mode": "dispatch", "structured_brief": {
        "goal": "A goal", "scope": "A scope", "done_criteria": "Complete", "constraints": 42,
    }, "plan": [{"task": "Do the task", "agent_role": "fast_researcher", "parallel_group": 1}]})
    gold = {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"]}
    assert score_prediction(raw, gold, roster=ROSTER_ID).format_valid == 0.0


def test_seed_dataset_zero_leakage_and_targets_score_perfectly() -> None:
    splits = build_all_splits(seed=42)
    train_fams = {r["family_id"] for r in splits["train_seed"]}
    val_fams = {r["family_id"] for r in splits["val"]}
    eval_fams = {r["family_id"] for r in splits["eval_immutable_id"]}

    assert not (train_fams & val_fams)
    assert not (train_fams & eval_fams)
    assert not (val_fams & eval_fams)

    # Every gold target in train, val, id, and ood must pass schema & score >= 0.90
    for name in ("train_seed", "val", "eval_immutable_id", "eval_immutable_ood"):
        roster = ROSTER_OOD if name == "eval_immutable_ood" else ROSTER_ID
        for row in splits[name]:
            sc = score_prediction(row["target"], row["gold"], roster=roster)
            assert sc.format_valid == 1.0, f"{name} {row['id']} invalid: {sc.parsed.schema_errors}"
            assert sc.mode_correct == 1.0, f"{name} {row['id']} wrong mode"
            assert sc.composite >= 0.90, f"{name} {row['id']} low gold score: {sc.composite}"


def test_teacher_judge_parsing_and_anti_reward_hacking_gate() -> None:
    from src.teacher_judge import extract_json_object, hybrid_fitness

    # Must strip <think> and parse Inkling-2-Mini judge JSON cleanly
    raw_judge = '<think>Checking precision and clarity...</think>\n```json\n{"x": 9, "y": 8, "z": 10}\n```'
    parsed = extract_json_object(raw_judge)
    assert parsed == {"x": 9, "y": 8, "z": 10}

    class FakeJudge:
        called = 0

        def chat(self, *args, **kwargs) -> str:
            self.called += 1
            return '<think>Looks great</think>{"x": 10, "y": 10, "z": 10}'

    gold_dispatch = {
        "expected_mode": "dispatch",
        "expected_roles": ["fast_researcher"],
        "expect_parallel": False,
        "brief_must_preserve": ["src/"],
    }
    wrong_clarify = "<think>hmm</think>" + json.dumps(
        {
            "mode": "clarify",
            "draft_understanding": "Quer algo em src/",
            "questions": [{"slot": "x", "question": "Qual arquivo?"}],
        }
    )
    fj = FakeJudge()
    # Wrong mode must gate judge to 0 and NOT even invoke LLM judge
    res_bad = hybrid_fitness(
        wrong_clarify,
        [{"role": "user", "content": "busca em src/"}],
        gold_dispatch,
        roster_name="id",
        judge_client=fj,  # type: ignore[arg-type]
    )
    assert fj.called == 0
    assert res_bad["action_ok"] == 0.0
    assert res_bad["judge_mean"] == 0.0

    good_dispatch = "<think>clear</think>" + json.dumps(
        {
            "mode": "dispatch",
            "structured_brief": {
                "goal": "Buscar todas as referencias relevantes em src/.",
                "scope": "Diretorio src/",
                "constraints": ["Nao alterar arquivos existentes"],
                "done_criteria": "Resultados retornados com caminhos.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": "Buscar referencias em src/",
                    "agent_role": "fast_researcher",
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "busca rapida",
                }
            ],
        }
    )
    res_good = hybrid_fitness(
        good_dispatch,
        [{"role": "user", "content": "busca em src/"}],
        gold_dispatch,
        roster_name="id",
        judge_client=fj,  # type: ignore[arg-type]
    )
    assert fj.called == 1
    assert res_good["action_ok"] == 1.0
    assert res_good["judge_mean"] == 1.0
    assert res_good["total"] > 0.90


def test_eggroll_low_rank_evolution_improves_objective() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from scripts.train_eggroll import apply_antithetic_perturbation, eggroll_step_on_params

    torch.manual_seed(0)
    target = torch.randn(8, 8)
    w = torch.nn.Parameter(torch.zeros(8, 8))
    named_params = [("lora_A", w)]
    base_state = {"lora_A": w.data.clone()}

    def fitness_fn(mat: torch.Tensor) -> float:
        return -float(((mat - target) ** 2).mean().item())

    init_fit = fitness_fn(w.data)
    for gen in range(1, 26):
        pair_seeds = [1000 * gen + k for k in range(6)]
        f_pos, f_neg = [], []
        for s in pair_seeds:
            apply_antithetic_perturbation(named_params, base_state, s, +1.0, rank=2, sigma=0.05)
            f_pos.append(fitness_fn(w.data))
            apply_antithetic_perturbation(named_params, base_state, s, -1.0, rank=2, sigma=0.05)
            f_neg.append(fitness_fn(w.data))
        eggroll_step_on_params(
            named_params=named_params,
            base_state=base_state,
            pair_seeds=pair_seeds,
            fitness_pos=f_pos,
            fitness_neg=f_neg,
            rank=2,
            sigma=0.05,
            lr=0.15,
            max_update_norm=0.5,
        )
    final_fit = fitness_fn(w.data)
    assert final_fit > init_fit + 0.25, f"EGGROLL did not improve: {init_fit:.4f} -> {final_fit:.4f}"
