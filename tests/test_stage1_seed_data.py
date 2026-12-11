"""Verification tests for Stage-1 Micro-SFT seed dataset and ROCm SFT trainer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_stage1_seed_dataset import (  # noqa: E402
    BANNED_BOILERPLATE,
    check_boilerplate_free,
    check_disjointness,
    load_reference_eval_prompts,
)
from scripts.train_stage1_sft_rocm import (  # noqa: E402
    build_sft_labels,
    encode_sft_sample,
    verify_no_llama_servers,
)
from src.contract import parse_model_output  # noqa: E402
from src.rewards import _normalize, score_prediction  # noqa: E402

SEED_PATH = ROOT / "data" / "train_stage1_seed.jsonl"
SFT_SCRIPT = ROOT / "scripts" / "train_stage1_sft_rocm.py"


def _load_seed_rows() -> list[dict]:
    assert SEED_PATH.exists(), f"Missing {SEED_PATH}"
    return [
        json.loads(line)
        for line in SEED_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_stage1_seed_coverage_and_counts() -> None:
    rows = _load_seed_rows()
    assert 120 <= len(rows) <= 140, f"Expected 120..140 rows, got {len(rows)}"

    groups = {r["group"] for r in rows}
    assert groups == {
        "group_a_conflict_unresolved",
        "group_b_dispatch",
        "group_c_open_clarify",
        "group_c_chat",
    }

    archetypes = {r["archetype"] for r in rows}
    assert "conflict_unresolved" in archetypes
    assert "exact_fidelity_dispatch" in archetypes
    assert "conflict_resolved" in archetypes
    assert "open_ambiguity" in archetypes
    assert "chat_natural" in archetypes

    # Group A covers all 6 distinct contradiction families
    group_a = [r for r in rows if r["group"] == "group_a_conflict_unresolved"]
    assert len(group_a) >= 40
    assert len({r["family_id"] for r in group_a}) == 6

    # Both shuffled ID and shuffled OOD rosters present on orch rows
    orch_rows = [r for r in rows if r["kind"] == "orch"]
    assert any(r["roster_name"] == "id_shuffled" for r in orch_rows)
    assert any(r["roster_name"] == "ood_shuffled" for r in orch_rows)

    # Bilingual PT-BR / EN balance (~65% PT / ~35% EN)
    pt_frac = sum(1 for r in rows if r["lang"] == "pt") / len(rows)
    assert 0.55 <= pt_frac <= 0.75, f"Unexpected PT-BR ratio: {pt_frac:.3f}"


def test_stage1_seed_disjoint_from_immutable_evals_and_val() -> None:
    rows = _load_seed_rows()
    refs = load_reference_eval_prompts(ROOT)
    assert len(refs) == 90 + 90 + 90 + 16
    max_j = check_disjointness(rows, refs, max_jaccard=0.50)
    assert max_j < 0.50, f"Max Jaccard too high: {max_j:.3f}"


def test_stage1_seed_orch_rows_parse_score_and_preserve_fidelity() -> None:
    rows = _load_seed_rows()
    orch_rows = [r for r in rows if r["kind"] == "orch"]
    assert len(orch_rows) >= 100

    det_scores: list[float] = []
    for row in orch_rows:
        parsed = parse_model_output(row["target"], roster=row["roster"])
        assert parsed.json_valid, f"{row['id']} invalid JSON"
        assert parsed.schema_valid, f"{row['id']} schema errors: {parsed.schema_errors}"
        assert len(parsed.think_text.strip()) >= 60, f"{row['id']} <think> too short"

        expected_mode = row["gold"]["expected_mode"]
        assert parsed.parsed_json["mode"] == expected_mode, f"{row['id']} mode mismatch"

        sc = score_prediction(row["target"], row["gold"], roster=row["roster"])
        assert sc.mode_correct == 1.0
        det_scores.append(sc.composite)

        if expected_mode == "dispatch":
            check_boilerplate_free(row)
            brief = parsed.parsed_json["structured_brief"]
            plan_txt = " ".join(s["task"] for s in parsed.parsed_json["plan"])
            combined_norm = _normalize(
                " ".join(
                    [
                        brief["goal"],
                        brief["scope"],
                        " ".join(brief.get("constraints", [])),
                        brief["done_criteria"],
                        plan_txt,
                    ]
                )
            )
            for term in row["gold"].get("brief_must_preserve", []):
                assert _normalize(term) in combined_norm, (
                    f"{row['id']} dropped brief_must_preserve term {term!r}"
                )
            user_low = " ".join(m["content"] for m in row["messages"] if m["role"] == "user").lower()
            ans_low = parsed.answer_text.lower()
            for phrase in BANNED_BOILERPLATE:
                if phrase not in user_low:
                    assert phrase not in ans_low, f"{row['id']} leaked boilerplate {phrase!r}"

    mean_det = sum(det_scores) / len(det_scores)
    assert mean_det >= 0.90, f"Mean deterministic score {mean_det:.4f} < 0.90"


def test_stage1_seed_chat_rows_natural_and_multiturn() -> None:
    rows = _load_seed_rows()
    chat_rows = [r for r in rows if r["kind"] == "chat"]
    assert len(chat_rows) >= 15

    multi_turn = [r for r in chat_rows if sum(1 for m in r["messages"] if m["role"] == "user") >= 2]
    assert len(multi_turn) >= 5

    for row in chat_rows:
        sys_txt = row["messages"][0]["content"]
        assert "structured_brief" not in sys_txt
        assert "Output ONLY a single valid JSON object" not in sys_txt
        parsed = parse_model_output(row["target"])
        assert len(parsed.think_text.strip()) >= 60, f"{row['id']} chat <think> too short"
        assert len(parsed.answer_text.strip()) >= 30, f"{row['id']} chat answer too short"


def test_sft_trainer_cli_help_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(SFT_SCRIPT), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--init-adapter" in proc.stdout
    assert "--grad-accum" in proc.stdout
    assert "--warmup-ratio" in proc.stdout


def test_sft_encode_masks_prompt_tokens_properly() -> None:
    class DummyTokenizer:
        eos_token_id = 999

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = [f"{m['role']}:{m['content']}" for m in messages]
            if add_generation_prompt:
                parts.append("assistant:<think>")
            return "|".join(parts)

        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "oi"},
    ]
    target = "<think>\nok\n</think>\n{\"mode\": \"clarify\"}"

    sample = encode_sft_sample(DummyTokenizer(), messages, target, max_len=512)
    full_ids = sample["input_ids"]
    prompt_len = sample["prompt_len"]
    labels = sample["labels"]

    assert len(full_ids) == len(labels)
    assert prompt_len > 0
    # Every prompt token is masked with -100
    assert all(lbl == -100 for lbl in labels[:prompt_len])
    # Response tokens are unmasked and end with EOS
    resp_labels = labels[prompt_len:]
    assert len(resp_labels) > 0
    assert all(lbl != -100 for lbl in resp_labels)
    assert resp_labels == full_ids[prompt_len:]
    assert resp_labels[-1] == 999

    # Leading <think> in target must not be duplicated after generation prompt <think>
    decoded_resp = "".join(chr(c) for c in resp_labels[:-1])
    assert decoded_resp.startswith("\nok\n</think>")
    assert "<think>" not in decoded_resp

    # Direct label builder check
    assert build_sft_labels([10, 20, 30, 40], 2) == [-100, -100, 30, 40]


def test_verify_no_llama_servers_blocks_when_running() -> None:
    with patch("scripts.train_stage1_sft_rocm.read_hw_snapshot", return_value={"llama_server_count": 1}):
        try:
            verify_no_llama_servers()
            raise AssertionError("Expected RuntimeError when llama_server_count == 1")
        except RuntimeError as exc:
            assert "llama-server" in str(exc)
