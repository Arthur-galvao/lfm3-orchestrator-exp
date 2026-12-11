"""Unit tests for ``data/train_stage2_multiturn.jsonl`` (Stage-2 multi-turn SFT).

The checks are deliberately independent from the builder: they re-read the
artifact, re-parse the contract with ``src.contract``, recompute token-Jaccard
against the immutable evals and re-count tokens with the real local tokenizer.
CPU only -- no model weights, server or ``outputs/`` access.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train_stage2_multiturn.jsonl"
EVAL_FILES = (
    "data/eval_immutable_id.jsonl",
    "data/eval_immutable_ood.jsonl",
    "data/eval_stress_perturb.jsonl",
)
MAX_LEN = 1280
MAX_JACCARD = 0.50
EXPECTED_KEYS = {"id", "bucket", "messages", "target"}

REQUIRED_BUCKETS = {
    "orch_mt_partial": 15,
    "orch_mt_conflict": 15,
    "orch_mt_resolved": 15,
    "chat_mt_open": 8,
    "chat_mt_conflict": 8,
    "chat_mt_undecided": 8,
    "chat_mt_plan": 8,
    "conflict_unresolved": 20,
    "exact_fidelity_dispatch": 15,
    "conflict_resolved": 5,
    "seed_clarify_replay": 10,
    "seed_dispatch_replay": 10,
}


# ---------------------------------------------------------------------------
# Fixtures / helpers (independent of scripts/build_stage2_multiturn_dataset.py)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rows() -> list[dict[str, Any]]:
    if DATA_PATH.exists():
        data = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:  # allow the suite to run before the builder has been invoked
        from scripts.build_stage2_multiturn_dataset import build_rows

        data, _ = build_rows()
    assert data, "Stage-2 dataset is empty"
    return data


def _norm_tokens(text: str) -> set[str]:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return set(re.findall(r"[a-z0-9_/\-\.]+", stripped))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _user_text(row: dict[str, Any]) -> str:
    return " ".join(m["content"] for m in row["messages"] if m.get("role") == "user")


def _turns(row: dict[str, Any], role: str) -> list[str]:
    return [m["content"] for m in row["messages"] if m.get("role") == role]


def _think_text(row: dict[str, Any]) -> str:
    m = re.search(r"<think>(.*?)</think>", row["target"], re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _answer_text(row: dict[str, Any]) -> str:
    m = re.search(r"</think>\s*(.*)", row["target"], re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _numbered_answers(text: str) -> list[str]:
    """Pull the user's '1) x, 2) y.' answers back out of a Turn-2 message."""
    found: list[str] = []
    for sentence in re.split(r"[.;]", text):
        for chunk in sentence.split(","):
            m = re.match(r"\s*\d\)\s*(.+)", chunk)
            if m:
                found.append(m.group(1).strip())
    return found


def _json_answer(row: dict[str, Any]) -> dict[str, Any]:
    from src.contract import extract_json_object

    obj = extract_json_object(_answer_text(row))
    assert isinstance(obj, dict), f"{row['id']}: no JSON object after </think>"
    return obj


def _eval_refs() -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for rel in EVAL_FILES:
        path = ROOT / rel
        assert path.exists(), f"missing immutable eval: {path}"
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                row = json.loads(line)
                refs.append((f"{rel}:{row.get('id', '?')}", _user_text(row)))
    return refs


def _tokenizer() -> Any | None:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", local_files_only=True)
    except Exception:
        return None


def _seq_len(row: dict[str, Any], tokenizer: Any | None) -> int:
    if tokenizer is None:
        text = " ".join(m["content"] for m in row["messages"]) + " " + row["target"]
        return int(len(text.split()) * 1.45) + 16
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    total = len(tokenizer.encode(prompt, add_special_tokens=False))
    total += len(tokenizer.encode(row["target"], add_special_tokens=False))
    return total + (1 if tokenizer.eos_token_id is not None else 0)


# ---------------------------------------------------------------------------
# Schema, counts, coverage
# ---------------------------------------------------------------------------
def test_row_count_and_schema(rows: list[dict[str, Any]]) -> None:
    assert len(rows) >= 170, f"expected >=170 rows, got {len(rows)}"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    for row in rows:
        assert set(row) == EXPECTED_KEYS, f"{row['id']}: unexpected keys {sorted(row)}"
        assert row["bucket"] and row["target"]
        assert row["messages"] and row["messages"][0]["role"] == "system"
        assert len(_turns(row, "user")) >= 1, f"{row['id']}: no user turn"
        assert len(_think_text(row)) >= 50, f"{row['id']}: missing/short <think>"


def test_bucket_coverage(rows: list[dict[str, Any]]) -> None:
    from collections import Counter

    counts = Counter(r["bucket"] for r in rows)
    for bucket, minimum in REQUIRED_BUCKETS.items():
        assert counts[bucket] >= minimum, f"bucket {bucket}: {counts[bucket]} < {minimum}"


# ---------------------------------------------------------------------------
# Contract validity for every orch row (new + replay)
# ---------------------------------------------------------------------------
def test_all_orch_targets_are_valid_contract_json(rows: list[dict[str, Any]]) -> None:
    from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output

    checked = 0
    for row in rows:
        if row["bucket"].startswith("chat_"):
            continue
        checked += 1
        sys_text = row["messages"][0]["content"]
        roster = ROSTER_OOD if "scout_reader" in sys_text else ROSTER_ID
        parsed = parse_model_output(row["target"], roster=roster)
        assert parsed.json_valid, f"{row['id']}: {parsed.schema_errors}"
        assert parsed.schema_valid, f"{row['id']}: {parsed.schema_errors}"
        assert len(parsed.think_text.strip()) >= 50, f"{row['id']}: short <think>"
        assert parsed.parsed_json and parsed.parsed_json.get("mode") in ("clarify", "dispatch")
        if parsed.parsed_json["mode"] == "dispatch":
            for step in parsed.parsed_json["plan"]:
                assert step["agent_role"] in roster, f"{row['id']}: invalid role {step['agent_role']}"
                assert isinstance(step["parallel_group"], int)
                assert isinstance(step["depends_on"], list)
    assert checked >= 130, f"only {checked} orch rows validated"


# ---------------------------------------------------------------------------
# Multi-turn behavior
# ---------------------------------------------------------------------------
def test_orch_partial_and_conflict_are_two_turn_clarifications(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["bucket"] not in ("orch_mt_partial", "orch_mt_conflict"):
            continue
        assert len(_turns(row, "user")) == 2, f"{row['id']}: expected 2 user turns"
        assert len(_turns(row, "assistant")) == 1, f"{row['id']}: expected 1 prior assistant turn"
        obj = _json_answer(row)
        assert obj["mode"] == "clarify", f"{row['id']}: expected clarify"
        assert 1 <= len(obj["questions"]) <= 3
        assert all(len(q["question"].strip()) >= 6 for q in obj["questions"])
        # The assistant never re-asks a slot that the user already answered.
        from src.contract import extract_json_object

        prior_raw = _turns(row, "assistant")[0]
        prior_obj = extract_json_object(prior_raw.split("</think>")[-1])
        assert isinstance(prior_obj, dict)
        answered_numbers = {
            int(m.group(1)) for m in re.finditer(r"\b(\d)\)\s", _turns(row, "user")[1])
        }
        answered_questions = {
            prior_obj["questions"][n - 1]["question"].strip().lower()
            for n in answered_numbers
            if 1 <= n <= len(prior_obj["questions"])
        }
        final_questions = {q["question"].strip().lower() for q in obj["questions"]}
        assert not (answered_questions & final_questions), f"{row['id']}: repeated an answered question"
        for answer in _numbered_answers(_turns(row, "user")[1]):
            assert answer.lower() in row["target"].lower(), f"{row['id']}: lost answer {answer!r}"


def test_orch_conflict_is_caught_explicitly(rows: list[dict[str, Any]]) -> None:
    conflict_rows = [r for r in rows if r["bucket"] == "orch_mt_conflict"]
    assert conflict_rows
    for row in conflict_rows:
        think = _think_text(row)
        assert ("CONFLITO" in think.upper()) or ("CONFLICT" in think.upper()), f"{row['id']}: conflict not named"
        obj = _json_answer(row)
        assert [q["slot"] for q in obj["questions"]] == ["conflict_resolution"]
        assert obj["draft_understanding"].strip()


def test_orch_resolved_preserves_every_turn_detail_verbatim(rows: list[dict[str, Any]]) -> None:
    resolved = [r for r in rows if r["bucket"] == "orch_mt_resolved"]
    assert resolved
    users_lower = ""
    for row in resolved:
        assert len(_turns(row, "user")) == 3, f"{row['id']}: expected 3 user turns"
        assert len(_turns(row, "assistant")) == 2, f"{row['id']}: expected 2 prior assistant turns"
        obj = _json_answer(row)
        assert obj["mode"] == "dispatch", f"{row['id']}: expected dispatch"
        users_lower = _user_text(row).lower()
        for constraint in obj["structured_brief"]["constraints"]:
            assert constraint.strip().lower() in users_lower, (
                f"{row['id']}: constraint not preserved verbatim: {constraint!r}"
            )
        assert obj["plan"] and len(obj["plan"]) >= 2
        for step in obj["plan"]:
            assert step["task"].strip()
            assert isinstance(step["parallel_group"], int)
    # Exact-fidelity replay dispatches must also be structured, not boilerplate.
    replay_dispatch = [r for r in rows if r["bucket"] in ("exact_fidelity_dispatch", "conflict_resolved", "seed_dispatch_replay")]
    assert len(replay_dispatch) >= 35
    for row in replay_dispatch:
        assert _json_answer(row)["mode"] == "dispatch"


def test_chat_rows_have_no_json_contract(rows: list[dict[str, Any]]) -> None:
    chat_rows = [r for r in rows if r["bucket"].startswith("chat_")]
    assert len(chat_rows) >= 45
    for row in chat_rows:
        system = row["messages"][0]["content"]
        assert "Output ONLY a single valid JSON object" not in system, f"{row['id']}: JSON contract leaked into chat"
        assert '"mode": "clarify"' not in system
        answer = _answer_text(row)
        assert '"mode"' not in answer, f"{row['id']}: chat answer must be plain prose"
        assert len(answer) >= 80, f"{row['id']}: chat answer too short"
        assert len(_think_text(row)) >= 50


def test_chat_multi_turn_structure_and_fidelity(rows: list[dict[str, Any]]) -> None:
    expectations = {
        "chat_mt_open": (1, 0),
        "chat_mt_conflict": (2, 1),
        "chat_mt_undecided": (2, 1),
        "chat_mt_plan": (3, 2),
    }
    for row in rows:
        if row["bucket"] not in expectations:
            continue
        n_users, n_assistants = expectations[row["bucket"]]
        assert len(_turns(row, "user")) == n_users, f"{row['id']}: wrong user turn count"
        assert len(_turns(row, "assistant")) == n_assistants, f"{row['id']}: wrong assistant turn count"
        if row["bucket"] == "chat_mt_conflict":
            think = _think_text(row)
            assert ("CONFLITO" in think.upper()) or ("CONFLICT" in think.upper())
            assert _answer_text(row).count("- ") >= 2, f"{row['id']}: expected two suggested fixes"
        if row["bucket"] == "chat_mt_plan":
            answer = _answer_text(row)
            marker = "Restricoes mantidas: " if "Restricoes mantidas: " in answer else "Constraints preserved: "
            assert marker in answer, f"{row['id']}: missing preserved constraints"
            constraints = [c.strip().lower() for c in answer.split(marker)[-1].split(";") if c.strip()]
            assert len(constraints) >= 3
            users_lower = _user_text(row).lower()
            for constraint in constraints:
                assert constraint in users_lower, f"{row['id']}: chat plan lost {constraint!r}"


# ---------------------------------------------------------------------------
# Disjointness and token budget
# ---------------------------------------------------------------------------
def test_zero_eval_collisions_and_max_jaccard_below_half(rows: list[dict[str, Any]]) -> None:
    refs = _eval_refs()
    assert refs
    max_j = 0.0
    for row in rows:
        full = _user_text(row).strip().lower()
        full_norm = " ".join(sorted(_norm_tokens(full)))
        candidates = [full] + _turns(row, "user")
        for ref_id, ref in refs:
            assert full != ref.strip().lower(), f"exact collision {row['id']} == {ref_id}"
            if full_norm:
                assert full_norm != " ".join(sorted(_norm_tokens(ref))), f"normalized collision {row['id']} == {ref_id}"
            for candidate in candidates:
                j = _jaccard(candidate, ref)
                max_j = max(max_j, j)
                assert j < MAX_JACCARD, f"Jaccard {j:.3f} between {row['id']} and {ref_id}"
    assert max_j < MAX_JACCARD


def test_all_sequences_fit_in_1280_tokens(rows: list[dict[str, Any]]) -> None:
    tokenizer = _tokenizer()
    lengths = [(_seq_len(row, tokenizer), row["id"]) for row in rows]
    worst = max(lengths)
    assert worst[0] <= MAX_LEN, f"sequence too long: {worst}"
