"""Fast CPU unit tests for scripts/sweep_thinking_effort.py (no server, no GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sweep_thinking_effort import (  # noqa: E402
    EFFORT_SUITE,
    THINK_BUDGET_SENTINEL,
    TIERS,
    aggregate_budget,
    assert_suite_disjoint,
    build_parser,
    build_phase2_prompt_ids,
    build_server_cmd,
    detect_hit_think_budget,
    load_suite,
    pareto_frontier,
    recommend_budget,
    score_item,
    split_generated_ids,
)


# ---------------------------------------------------------------------------
# 1. Suite integrity + LeakChecker zero-overlap vs all 5 frozen evals
# ---------------------------------------------------------------------------

def test_suite_shape_6_per_tier_unique_ids() -> None:
    assert len(EFFORT_SUITE) == 18
    ids = [item["id"] for item in EFFORT_SUITE]
    assert len(set(ids)) == len(ids)
    for tier in TIERS:
        rows = [i for i in EFFORT_SUITE if i["tier"] == tier]
        assert len(rows) == 6, tier
    for item in EFFORT_SUITE:
        assert item["gold"]["expected_mode"] in ("clarify", "dispatch")
        assert item["user"].strip()


def test_suite_zero_overlap_with_all_frozen_evals() -> None:
    report = assert_suite_disjoint(EFFORT_SUITE)
    assert report["leaks"] == []
    assert len(report["checked_files"]) == 5
    assert report["missing_files"] == []


def test_load_suite_jsonl_roundtrip(tmp_path: Path) -> None:
    rows = [EFFORT_SUITE[0], EFFORT_SUITE[17]]
    path = tmp_path / "suite.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    loaded = load_suite(str(path))
    assert [r["id"] for r in loaded] == [r["id"] for r in rows]
    assert load_suite("effort18")[0]["id"] == EFFORT_SUITE[0]["id"]


# ---------------------------------------------------------------------------
# 2. Budget-exhaustion detection logic
# ---------------------------------------------------------------------------

def test_hit_budget_unrestricted_never_hits() -> None:
    assert detect_hit_think_budget(budget=-1, think_tokens=5000) is False
    assert detect_hit_think_budget(budget=-1, think_tokens=0, sentinel_hit=True) is False


def test_hit_budget_zero_always_hits() -> None:
    assert detect_hit_think_budget(budget=0, think_tokens=0) is True


def test_hit_budget_native_sentinel_and_cap() -> None:
    # server-injected sentinel = exact exhaustion signal
    assert detect_hit_think_budget(budget=128, think_tokens=128, sentinel_hit=True) is True
    # capped at budget (within tolerance) even without sentinel
    assert detect_hit_think_budget(budget=128, think_tokens=128) is True
    assert detect_hit_think_budget(budget=128, think_tokens=126) is True
    # comfortably under budget -> no hit
    assert detect_hit_think_budget(budget=128, think_tokens=40) is False
    assert detect_hit_think_budget(budget=128, think_tokens=125) is False
    # unclosed think block -> hit regardless of length heuristics
    assert detect_hit_think_budget(budget=512, think_tokens=300, closed_naturally=False) is True


def test_hit_budget_two_phase_truncation() -> None:
    assert detect_hit_think_budget(budget=64, think_tokens=64, phase1_truncated=True) is True
    assert detect_hit_think_budget(budget=64, think_tokens=30, phase1_truncated=False,
                                   closed_naturally=True) is False


# ---------------------------------------------------------------------------
# 3. Token-id splitting + two-phase prompt assembly
# ---------------------------------------------------------------------------

def test_split_generated_ids_closed_and_truncated() -> None:
    close = 999
    think_n, answer_ids, closed = split_generated_ids([10, 11, 12, close, 20, 21], close)
    assert (think_n, answer_ids, closed) == (3, [20, 21], True)
    think_n, answer_ids, closed = split_generated_ids([10, 11, 12], close)
    assert (think_n, answer_ids, closed) == (3, [], False)


def test_build_phase2_prompt_ids_injects_close_only_when_truncated() -> None:
    close, nl = 999, [55]
    # truncated inside <think>: inject </think> + newline before continuing
    prompt = build_phase2_prompt_ids([1, 2], [10, 11], close, nl)
    assert prompt == [1, 2, 10, 11, close, 55]
    # model closed think itself: continue verbatim
    prompt = build_phase2_prompt_ids([1, 2], [10, close, 20], close, nl)
    assert prompt == [1, 2, 10, close, 20]


# ---------------------------------------------------------------------------
# 4. Scoring rubric across all 3 tiers
# ---------------------------------------------------------------------------

def _perfect_raw(item: dict[str, Any]) -> str:
    gold = item["gold"]
    if gold["expected_mode"] == "clarify":
        questions = [{"slot": s["slot"], "question": f"Qual sua resposta sobre {s['slot']}?"}
                     for s in gold["missing_slots"]]
        answer = json.dumps({"mode": "clarify",
                             "draft_understanding": "Entendi parcialmente o pedido e faltam pontos criticos.",
                             "questions": questions}, ensure_ascii=False)
    else:
        plan = [{"step_id": i + 1, "task": f"Passo {i + 1} da tarefa solicitada",
                 "agent_role": role, "parallel_group": i + 1, "depends_on": []}
                for i, role in enumerate(gold["expected_roles"])]
        brief_text = " ".join(gold["brief_must_preserve"])
        answer = json.dumps({
            "mode": "dispatch",
            "structured_brief": {"goal": f"Atender o pedido preservando {brief_text} corretamente",
                                 "scope": "Escopo restrito ao pedido do usuario",
                                 "constraints": [brief_text],
                                 "done_criteria": "Pedido atendido conforme criterios combinados"},
            "plan": plan}, ensure_ascii=False)
    return f"<think>raciocinio curto</think>\n{answer}"


def test_scoring_perfect_outputs_all_tiers() -> None:
    for item in EFFORT_SUITE:
        scored = score_item(_perfect_raw(item), item["gold"])
        assert scored["format_valid"] == 1.0, item["id"]
        assert scored["composite"] >= 0.85, (item["id"], scored)


def test_scoring_wrong_mode_and_garbage_penalized() -> None:
    dispatch_item = next(i for i in EFFORT_SUITE if i["gold"]["expected_mode"] == "dispatch")
    clarify_item = next(i for i in EFFORT_SUITE if i["gold"]["expected_mode"] == "clarify")
    # wrong mode: perfect clarify output against a dispatch gold (and vice versa)
    bad = score_item(_perfect_raw(clarify_item), dispatch_item["gold"])
    assert bad["mode_correct"] == 0.0 and bad["composite"] < 0.6
    bad2 = score_item(_perfect_raw(dispatch_item), clarify_item["gold"])
    assert bad2["mode_correct"] == 0.0 and bad2["composite"] < 0.6
    # garbage / truncated think -> zero
    garbage = score_item("<think>pensando sem fechar", dispatch_item["gold"])
    assert garbage["composite"] == 0.0 and garbage["format_valid"] == 0.0
    garbage2 = score_item("isso nao e json nenhum", clarify_item["gold"])
    assert garbage2["composite"] == 0.0


# ---------------------------------------------------------------------------
# 5. Aggregation + Pareto frontier + recommendation
# ---------------------------------------------------------------------------

def _item(tier: str, composite: float, think: int, hit: bool) -> dict[str, Any]:
    return {"tier": tier, "composite": composite, "format_valid": 1.0,
            "think_tokens": think, "answer_tokens": 100, "total_tokens": think + 100,
            "wall_s": 2.0, "tps": 80.0, "hit_think_budget": hit}


def test_aggregate_budget_per_tier_and_hit_rates() -> None:
    items = [
        _item("easy", 0.9, 30, False), _item("easy", 0.7, 130, True),
        _item("medium", 0.6, 200, True),
        _item("hard", 0.5, 128, True), _item("hard", 0.3, 60, False),
    ]
    agg = aggregate_budget(items)
    assert agg["n"] == 5
    assert agg["easy"] == 0.8 and agg["medium"] == 0.6 and agg["hard"] == 0.4
    assert agg["composite"] == 0.6
    assert agg["hit_budget_rate_easy"] == 0.5
    assert agg["hit_budget_rate_hard"] == 0.5
    assert agg["max_think_tokens"] == 200
    assert agg["format_valid_pct"] == 100.0


def _row(budget: int, composite: float, tokens: float, wall: float) -> dict[str, Any]:
    return {"budget": budget, "composite": composite,
            "avg_total_tokens": tokens, "avg_wall_s": wall}


def test_pareto_frontier_filters_dominated() -> None:
    rows = [
        _row(0, 0.50, 150.0, 1.5),     # cheap, frontier
        _row(64, 0.70, 250.0, 2.5),    # frontier
        _row(128, 0.65, 400.0, 4.0),   # dominated by 64
        _row(-1, 0.72, 900.0, 9.0),    # best quality, frontier
        _row(384, 0.71, 950.0, 9.5),   # dominated by -1
    ]
    assert pareto_frontier(rows) == [0, 64, -1]
    assert pareto_frontier([]) == []


def test_recommend_budget_cheapest_within_slack() -> None:
    rows = [_row(0, 0.50, 150.0, 1.5), _row(64, 0.715, 250.0, 2.5), _row(-1, 0.72, 900.0, 9.0)]
    assert recommend_budget(rows) == 64  # within 0.01 of best, cheaper than -1
    assert recommend_budget(rows, slack=0.0) == -1
    assert recommend_budget([]) is None


# ---------------------------------------------------------------------------
# 6. Server command + parser
# ---------------------------------------------------------------------------

def test_server_cmd_reasoning_budget_flags() -> None:
    cmd = build_server_cmd(Path("llama-server.exe"), Path("m.gguf"), 8199, budget=128)
    assert cmd[cmd.index("--reasoning-budget") + 1] == "128"
    assert THINK_BUDGET_SENTINEL in cmd
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-c") + 1] == "32768"
    cmd_free = build_server_cmd(Path("llama-server.exe"), Path("m.gguf"), 8199, budget=-1)
    assert "--reasoning-budget" not in cmd_free
    cmd_zero = build_server_cmd(Path("llama-server.exe"), Path("m.gguf"), 8199, budget=0)
    assert cmd_zero[cmd_zero.index("--reasoning-budget") + 1] == "0"


def test_parser_defaults_and_budgets() -> None:
    args = build_parser().parse_args(["--gguf", "m.gguf", "--name", "exec-v21",
                                      "--budgets", "0", "64", "-1"])
    assert args.budgets == [0, 64, -1]
    assert args.suite == "effort18"
    assert args.two_phase is False
    defaults = build_parser().parse_args(["--gguf", "m.gguf"])
    assert defaults.budgets == [0, 64, 128, 220, 384, 512, -1]
    assert defaults.transport == "completion"
