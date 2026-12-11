"""Verification suite for data/train_stage2_v13.jsonl."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from scripts.build_stage2_v13_dataset import (
    BANNED_V12_PHRASES,
    LIVE_PROBE_PROMPTS,
    MAX_JACCARD,
    MAX_LEN,
    MIN_THINK_LEN,
    ROOT,
    _load_tokenizer,
    _roster_for,
    check_disjointness,
    load_eval_refs,
    sequence_length,
)
from src.contract import parse_model_output

DATASET_PATH = ROOT / "data/train_stage2_v13.jsonl"


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    assert DATASET_PATH.exists(), f"Missing dataset: {DATASET_PATH}"
    out = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert 250 <= len(out) <= 265, f"Expected 250-265 rows, got {len(out)}"
    return out


def test_unique_ids_and_required_keys(rows: list[dict]) -> None:
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate row IDs found"
    for r in rows:
        assert set(r.keys()) == {"id", "bucket", "messages", "target"}
        assert isinstance(r["messages"], list) and len(r["messages"]) >= 2
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][-1]["role"] == "user"


def test_bucket_counts_and_three_turn_flows(rows: list[dict]) -> None:
    counts = Counter(r["bucket"] for r in rows)
    expected = {
        "orch_mt_partial": 25,
        "orch_mt_conflict": 25,
        "orch_mt_resolved": 30,
        "chat_mt_t1_concise": 15,
        "chat_mt_t2_stack_conflict": 20,
        "chat_mt_t2_infra_conflict": 15,
        "chat_mt_t2_resolved": 20,
        "stage1_dispatch_replay": 85,
        "stage1_clarify_replay": 20,
    }
    assert dict(counts) == expected

    three_turn_resolved = [
        r for r in rows
        if r["bucket"] == "orch_mt_resolved"
        and sum(1 for m in r["messages"] if m["role"] == "user") >= 3
    ]
    assert len(three_turn_resolved) >= 15, f"Expected >=15 3-turn orch_mt_resolved, got {len(three_turn_resolved)}"


def test_orch_schema_and_dispatch_balance(rows: list[dict]) -> None:
    modes: Counter[str] = Counter()
    for r in rows:
        m = re.search(r"<think>\s*(.*?)\s*</think>", r["target"], flags=re.DOTALL)
        assert m is not None, f"{r['id']}: missing <think> block"
        assert len(m.group(1).strip()) >= MIN_THINK_LEN, f"{r['id']}: <think> shorter than {MIN_THINK_LEN}"

        if r["bucket"].startswith("chat_"):
            continue

        parsed = parse_model_output(r["target"], roster=_roster_for(r["messages"]))
        assert parsed.json_valid, f"{r['id']}: invalid JSON ({parsed.schema_errors})"
        assert parsed.schema_valid and parsed.parsed_json is not None, f"{r['id']}: schema error ({parsed.schema_errors})"
        mode = parsed.parsed_json["mode"]
        modes[mode] += 1

    orch_total = modes["dispatch"] + modes["clarify"]
    assert orch_total == 185
    ratio = modes["dispatch"] / orch_total
    assert 0.55 <= ratio <= 0.65, f"orch dispatch ratio {ratio:.3f} outside [0.55, 0.65]"


def test_zero_v12_contamination(rows: list[dict]) -> None:
    for r in rows:
        blob = r["target"] + "\n" + "\n".join(m["content"] for m in r["messages"])
        for phrase in BANNED_V12_PHRASES:
            assert phrase not in blob, f"{r['id']}: found banned v12 phrase {phrase!r}"


def test_zero_leakage_vs_evals_and_live_probes(rows: list[dict]) -> None:
    eval_refs = load_eval_refs(ROOT)
    max_j_eval, max_j_probe = check_disjointness(rows, eval_refs)
    assert max_j_eval < MAX_JACCARD, f"max_j_eval={max_j_eval:.4f} >= {MAX_JACCARD}"
    assert max_j_probe < MAX_JACCARD, f"max_j_probe={max_j_probe:.4f} >= {MAX_JACCARD}"
    assert len(LIVE_PROBE_PROMPTS) == 6


def test_token_budget_under_1280(rows: list[dict]) -> None:
    tokenizer = _load_tokenizer()
    assert tokenizer is not None, "Local LiquidAI/LFM3-1.7B tokenizer must be available"
    max_len = max(sequence_length(r, tokenizer) for r in rows)
    assert max_len <= MAX_LEN, f"Max token length {max_len} > {MAX_LEN}"
