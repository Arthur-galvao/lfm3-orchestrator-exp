"""Immutable deterministic reward & evaluation metrics shared by GRPO and evaluate.py."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from src.contract import ROSTER_ID, ParsedOutput, parse_model_output


def _normalize(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9_/\-\s]", " ", stripped)


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.35))


@dataclass
class ExampleScore:
    composite: float
    format_valid: float
    mode_correct: float
    over_asking: float  # 1.0 if expected dispatch but predicted clarify
    premature_dispatch: float  # 1.0 if expected clarify but predicted dispatch
    task_quality: float  # question_score (clarify) or routing+brief score (dispatch)
    routing_score: float | None
    parallel_score: float | None
    question_score: float | None
    brief_score: float | None
    think_tokens: int
    answer_tokens: int
    parsed: ParsedOutput


def _score_clarify(parsed_json: dict[str, Any], gold: dict[str, Any]) -> float:
    """Score question count, slot coverage, and conciseness."""
    qs = parsed_json.get("questions", [])
    if not isinstance(qs, list) or len(qs) == 0:
        return 0.0

    # 1. Count penalty: 1..3 is ideal; >3 penalized heavily
    count_score = 1.0 if 1 <= len(qs) <= 3 else max(0.0, 1.0 - 0.35 * (len(qs) - 3))

    # 2. Extract question text + slots
    q_texts = []
    q_slots = []
    for q in qs:
        if isinstance(q, dict):
            q_texts.append(str(q.get("question", "")))
            q_slots.append(str(q.get("slot", "")))
        else:
            q_texts.append(str(q))
    combined = _normalize(" ".join(q_texts + q_slots))

    # 3. Missing-slot coverage (each gold slot has keyword cues in PT-BR & EN)
    gold_slots: list[dict[str, Any]] = gold.get("missing_slots", [])
    if gold_slots:
        hits = 0
        for slot_spec in gold_slots:
            cues = slot_spec.get("cues", [])
            slot_name = _normalize(slot_spec.get("slot", ""))
            if (slot_name and slot_name in combined) or any(_normalize(c) in combined for c in cues):
                hits += 1
        slot_coverage = hits / len(gold_slots)
    else:
        slot_coverage = 1.0

    # 4. Conciseness & draft_understanding check
    du = str(parsed_json.get("draft_understanding", ""))
    du_ok = 1.0 if 15 <= len(du) <= 400 else 0.4
    avg_q_len = sum(len(t) for t in q_texts) / max(1, len(q_texts))
    concise_ok = 1.0 if avg_q_len <= 180 else max(0.3, 1.0 - (avg_q_len - 180) / 300.0)

    return round(0.55 * slot_coverage + 0.25 * count_score + 0.10 * du_ok + 0.10 * concise_ok, 4)


def _score_dispatch(
    parsed_json: dict[str, Any],
    gold: dict[str, Any],
    roster: dict[str, dict[str, Any]],
) -> tuple[float, float, float]:
    """Return (routing_score, parallel_score, brief_score)."""
    plan = parsed_json.get("plan", [])
    gold_roles: list[str] = gold.get("expected_roles", [])
    gold_parallel: bool = bool(gold.get("expect_parallel", False))

    if not isinstance(plan, list) or not plan:
        return 0.0, 0.0, 0.0

    pred_roles = [step.get("agent_role") for step in plan if isinstance(step, dict)]
    valid_pred_roles = [r for r in pred_roles if isinstance(r, str) and r in roster]

    # 1. Role set F1 + cost-awareness penalty for unnecessarily using top-tier agent
    if gold_roles:
        gold_set = set(gold_roles)
        pred_set = set(valid_pred_roles)
        inter = len(gold_set & pred_set)
        prec = inter / len(pred_set) if pred_set else 0.0
        rec = inter / len(gold_set) if gold_set else 0.0
        role_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Penalize over-escalation (e.g., sending a tier-1/2 task to tier-4 architect)
        max_gold_tier = max(roster[r]["cost_tier"] for r in gold_roles if r in roster)
        max_pred_tier = max((roster[r]["cost_tier"] for r in valid_pred_roles), default=4)
        over_esc_penalty = 0.15 * max(0, max_pred_tier - max_gold_tier)
        routing_score = max(0.0, min(1.0, role_f1 - over_esc_penalty))
    else:
        routing_score = 1.0 if valid_pred_roles else 0.0

    # 2. Parallelism / dependency check
    groups = [step.get("parallel_group") for step in plan if isinstance(step, dict) and isinstance(step.get("parallel_group"), int)]
    has_parallel = len(groups) >= 2 and len(set(groups)) < len(groups)
    if len(gold_roles) <= 1:
        parallel_score = 1.0 if len(plan) <= 2 else 0.6
    else:
        parallel_score = 1.0 if (has_parallel == gold_parallel) else 0.35

    # 3. Brief preservation score (checks required keywords/entities from original request)
    brief = parsed_json.get("structured_brief", {})
    if isinstance(brief, dict):
        constraints = brief.get("constraints")
        constraints = constraints if isinstance(constraints, list) else []
        brief_text = _normalize(
            " ".join(
                [
                    str(brief.get("goal", "")),
                    str(brief.get("scope", "")),
                    str(brief.get("done_criteria", "")),
                    " ".join(str(c) for c in constraints),
                ]
            )
        )
        key_terms: list[str] = gold.get("brief_must_preserve", [])
        if key_terms:
            hits = sum(1 for kw in key_terms if _normalize(kw) in brief_text)
            brief_score = hits / len(key_terms)
        else:
            brief_score = 1.0 if len(brief_text) >= 25 else 0.4
    else:
        brief_score = 0.0

    return round(routing_score, 4), round(parallel_score, 4), round(brief_score, 4)


def score_prediction(
    raw_text: str,
    gold: dict[str, Any],
    roster: dict[str, dict[str, Any]] | None = None,
    max_think_tokens: int = 350,
) -> ExampleScore:
    """Compute immutable composite score in [0.0, 1.0] + diagnostic breakdown."""
    active_roster = roster or ROSTER_ID
    parsed = parse_model_output(raw_text, roster=active_roster)
    think_tokens = _approx_tokens(parsed.think_text)
    answer_tokens = _approx_tokens(parsed.answer_text)

    expected_mode = gold["expected_mode"]
    if not parsed.json_valid or parsed.parsed_json is None:
        return ExampleScore(
            composite=0.0,
            format_valid=0.0,
            mode_correct=0.0,
            over_asking=0.0,
            premature_dispatch=0.0,
            task_quality=0.0,
            routing_score=None,
            parallel_score=None,
            question_score=None,
            brief_score=None,
            think_tokens=think_tokens,
            answer_tokens=answer_tokens,
            parsed=parsed,
        )

    pred_mode = parsed.parsed_json.get("mode")
    fmt_score = 1.0 if parsed.schema_valid else 0.4
    mode_ok = 1.0 if pred_mode == expected_mode else 0.0
    over_asking = 1.0 if (expected_mode == "dispatch" and pred_mode == "clarify") else 0.0
    premature_dispatch = 1.0 if (expected_mode == "clarify" and pred_mode == "dispatch") else 0.0

    routing_score = None
    parallel_score = None
    question_score = None
    brief_score = None

    if mode_ok == 1.0:
        if expected_mode == "clarify":
            question_score = _score_clarify(parsed.parsed_json, gold)
            task_quality = question_score
        else:
            routing_score, parallel_score, brief_score = _score_dispatch(
                parsed.parsed_json, gold, active_roster
            )
            task_quality = round(0.50 * routing_score + 0.20 * parallel_score + 0.30 * brief_score, 4)
    else:
        task_quality = 0.0

    # Mild length regularization on bloated <think> blocks (> max_think_tokens)
    think_penalty = 0.0
    if think_tokens > max_think_tokens:
        think_penalty = min(0.10, 0.10 * (think_tokens - max_think_tokens) / max_think_tokens)

    # Composite weights: 15% format + 40% mode calibration + 45% task quality - think bloat
    composite = max(0.0, 0.15 * fmt_score + 0.40 * mode_ok + 0.45 * task_quality - think_penalty)

    return ExampleScore(
        composite=round(composite, 4),
        format_valid=1.0 if parsed.schema_valid else 0.0,
        mode_correct=mode_ok,
        over_asking=over_asking,
        premature_dispatch=premature_dispatch,
        task_quality=round(task_quality, 4),
        routing_score=routing_score,
        parallel_score=parallel_score,
        question_score=question_score,
        brief_score=brief_score,
        think_tokens=think_tokens,
        answer_tokens=answer_tokens,
        parsed=parsed,
    )


def grpo_reward_value(
    raw_text: str,
    gold: dict[str, Any],
    roster: dict[str, dict[str, Any]] | None = None,
) -> float:
    """Scalar reward in [-0.25, 1.0] for GRPO (extra asymmetric penalty on over-asking & premature dispatch)."""
    sc = score_prediction(raw_text, gold, roster=roster)
    if sc.format_valid == 0.0 and not sc.parsed.json_valid:
        return -0.25
    # Extra penalty for mode error so GRPO strongly calibrates clarify vs. dispatch
    penalty = 0.20 * sc.over_asking + 0.20 * sc.premature_dispatch
    return round(sc.composite - penalty, 4)
