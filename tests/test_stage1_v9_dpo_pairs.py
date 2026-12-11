"""Verification tests for Stage-1 v9 DPO+RPO preference pairs and hw_guard in train_dpo_rpo_rocm."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_stage1_seed_dataset import _norm_tokens, _user_text_from_messages, token_jaccard  # noqa: E402
from scripts.build_stage1_v9_dpo_pairs import load_immutable_eval_refs  # noqa: E402
from scripts.train_dpo_rpo_rocm import verify_no_llama_servers  # noqa: E402
from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output  # noqa: E402

PAIRS_PATH = ROOT / "data" / "dpo_pairs_stage1_v9.jsonl"
DPO_SCRIPT = ROOT / "scripts" / "train_dpo_rpo_rocm.py"


def _load_pairs() -> list[dict]:
    assert PAIRS_PATH.exists(), f"Missing {PAIRS_PATH}"
    return [
        json.loads(line)
        for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _roster_from_system_prompt(sys_prompt: str) -> dict:
    if "scout_reader" in sys_prompt:
        return ROSTER_OOD
    return ROSTER_ID


def test_stage1_v9_dpo_pairs_counts_and_buckets() -> None:
    pairs = _load_pairs()
    assert len(pairs) >= 200, f"Expected >= 200 pairs, got {len(pairs)}"

    buckets = {p["bucket"] for p in pairs}
    expected_buckets = {
        "conflict_unresolved",
        "exact_fidelity_dispatch",
        "conflict_resolved",
        "open_ambiguity",
        "chat_natural",
        "seed_clarify_replay",
        "seed_dispatch_replay",
    }
    assert expected_buckets.issubset(buckets), f"Missing buckets: {expected_buckets - buckets}"

    # Verify both ID and OOD rosters appear in orch pairs
    orch_pairs = [p for p in pairs if p["bucket"] != "chat_natural"]
    has_id = any("fast_researcher" in p["messages"][0]["content"] for p in orch_pairs)
    has_ood = any("scout_reader" in p["messages"][0]["content"] for p in orch_pairs)
    assert has_id and has_ood, "Expected both ID and OOD rosters in orch pairs"


def test_stage1_v9_dpo_pairs_disjoint_from_immutable_evals() -> None:
    pairs = _load_pairs()
    refs = load_immutable_eval_refs(ROOT)
    assert len(refs) == 90 + 90 + 90

    max_j = 0.0
    for pair in pairs:
        u_full = _user_text_from_messages(pair["messages"])
        u_turns = [m["content"] for m in pair["messages"] if m.get("role") == "user"]
        u_norm = " ".join(sorted(_norm_tokens(u_full)))
        for ref_id, ref_txt in refs:
            assert u_full.strip().lower() != ref_txt.strip().lower(), (
                f"Exact collision: {pair['id']} == {ref_id}"
            )
            assert u_norm != " ".join(sorted(_norm_tokens(ref_txt))), (
                f"Normalized collision: {pair['id']} == {ref_id}"
            )
            for cand in [u_full] + u_turns:
                j = token_jaccard(cand, ref_txt)
                if j > max_j:
                    max_j = j
                assert j < 0.50, f"Jaccard {j:.3f} >= 0.50: {pair['id']} vs {ref_id}"
    assert max_j < 0.50


def test_stage1_v9_dpo_pairs_chosen_rejected_and_schema() -> None:
    pairs = _load_pairs()
    for pair in pairs:
        chosen = pair["chosen"]
        rejected = pair["rejected"]
        assert isinstance(chosen, str) and chosen.strip(), f"{pair['id']}: empty chosen"
        assert isinstance(rejected, str) and rejected.strip(), f"{pair['id']}: empty rejected"
        assert chosen.strip() != rejected.strip(), f"{pair['id']}: chosen == rejected"

        if pair["bucket"] != "chat_natural":
            roster = _roster_from_system_prompt(pair["messages"][0]["content"])
            parsed = parse_model_output(chosen, roster=roster)
            assert parsed.json_valid, f"{pair['id']}: chosen invalid JSON"
            assert parsed.schema_valid, f"{pair['id']}: chosen schema errors: {parsed.schema_errors}"


def test_dpo_trainer_cli_help_and_hw_guard() -> None:
    proc = subprocess.run(
        [sys.executable, str(DPO_SCRIPT), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--init-adapter",
        "--train-pairs",
        "--output-dir",
        "--merged-out",
        "--epochs",
        "--max-steps",
        "--lr",
        "--beta",
        "--rpo-alpha",
        "--grad-accum",
        "--max-len",
        "--chunk-size",
    ):
        assert flag in proc.stdout, f"Missing CLI flag {flag}"

    with patch("scripts.train_dpo_rpo_rocm.read_hw_snapshot", return_value={"llama_server_count": 1}):
        with pytest.raises(RuntimeError, match="llama-server"):
            verify_no_llama_servers()

    with patch("scripts.train_dpo_rpo_rocm.read_hw_snapshot", return_value={"llama_server_count": 0}):
        snap = verify_no_llama_servers()
        assert snap["llama_server_count"] == 0

    src_text = DPO_SCRIPT.read_text(encoding="utf-8")
    assert 'enforce_hw_safety(' in src_text
    assert '"dpo_init"' in src_text
    assert 'opt_step % 12 == 0' in src_text
    assert 'f"dpo_e{ep}_s{opt_step}"' in src_text
