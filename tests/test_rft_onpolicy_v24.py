"""CPU-only tests for the v24 structural verifier + RFT/DPO pairing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t3_v24_dataset import RFT_PROMPTS_PATH, approx_tokens, lfm3_tool_call, make_think
from scripts.rft_onpolicy_v24 import (
    main,
    mock_respond,
    run_generation,
    score_rollout_structural,
    VALID_DELEGATE_ROLES,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


@pytest.fixture(scope="module")
def by_family() -> dict[str, dict[str, Any]]:
    out = {}
    for r in load_jsonl(RFT_PROMPTS_PATH):
        out.setdefault(r["family"], r)
    return out


def good_think() -> str:
    return make_think("generic", "pt", __import__("random").Random(7))


def test_mock_perfect_passes_every_family(by_family):
    for fam, rec in by_family.items():
        v = score_rollout_structural(rec, mock_respond(rec, 0, seed=42))
        assert v["passed"], (fam, v)


def test_role_work_rejected_zero(by_family):
    rec = by_family["delegate_routine"]
    call = lfm3_tool_call("delegate_task", {
        "role": "work", "title": "x", "providerInstanceId": "opencode",
        "model": "opencode/tinsel-alpha-free", "options": "{}", "task": "Goal: x"})
    v = score_rollout_structural(rec, call)
    assert v["score"] == 0.0 and v["hard_fail"] and not v["passed"]
    assert "role_work" in v["reasons"]


def test_valid_roles_enum():
    assert set(VALID_DELEGATE_ROLES) == {"implementation", "research", "review", "design", "test", "general"}


def test_override_leak_detected(by_family):
    rec = by_family["override"]
    assert rec["expected"]["forbidden_terms"]
    leaked = mock_respond(rec, 2, seed=1)  # planted leak mode
    v = score_rollout_structural(rec, leaked)
    assert not v["passed"] and not v["override_clean"] and v["hard_fail"]


def test_trivial_forbidden_delegate(by_family):
    rec = by_family["trivial_chat"]
    call = lfm3_tool_call("delegate_task", {
        "role": "implementation", "title": "x", "providerInstanceId": "opencode",
        "model": "opencode/tinsel-alpha-free", "options": "{}", "task": "Goal: x"})
    v = score_rollout_structural(rec, call)
    assert not v["passed"] and not v["mode_correct"]


def test_contradiction_missing_groups_fail(by_family):
    rec = by_family["contradiction_catch"]
    think = make_think("contradiction", "pt", __import__("random").Random(3))
    v = score_rollout_structural(rec, f"<think>\n{think}\n</think>\nEstá tudo certo, pode prosseguir sem ajustes.")
    assert not v["passed"] and not v["contradiction_all_caught"]


def test_contradiction_impossible_fix_penalised(by_family):
    rec = by_family["contradiction_catch"]
    v = score_rollout_structural(rec, mock_respond(rec, 0, seed=5) + "\nÉ só usar ROCm se tiver GPU NVIDIA que resolve.")
    assert not v["passed"] and v["hard_fail"]


def test_abstention_invented_score_fails(by_family):
    rec = by_family["abstention"]
    v = score_rollout_structural(rec, mock_respond(rec, 1, seed=9))
    assert not v["passed"] and not v["abstain_honest"]


def test_json_invalid_fails(by_family):
    rec = by_family["json_orch"]
    v = score_rollout_structural(rec, "{not json")
    assert not v["passed"] and not v["mode_correct"]


def test_think_collapsed_and_runaway(by_family):
    rec = by_family["escalate_hard"]
    good = mock_respond(rec, 0, seed=11)
    collapsed = good.replace(good.split("</think>")[0] + "</think>", "<think></think>")
    v = score_rollout_structural(rec, collapsed)
    assert not v["passed"]
    assert "think_collapsed_empty" in v["reasons"] or "think_missing_on_hard" in v["reasons"]
    runaway = "<think>\n" + ("vou verificar cada detalhe com calma e cuidado repetidamente " * 60) + "\n</think>\n" + good.split("</think>", 1)[1]
    v2 = score_rollout_structural(rec, runaway)
    assert v2["think_tokens"] > 350 and not v2["think_healthy"]


def test_stray_brace_xml_fails(by_family):
    rec = by_family["delegate_routine"]
    bad = ("<tool_call>\n<function=delegate_task>\n<parameter=role>\nimplementation\n}\n</parameter>\n"
           "<parameter=task>\nGoal: x\n</parameter>\n</function>\n</tool_call>")
    v = score_rollout_structural(rec, bad)
    assert not v["passed"] and not v["xml_valid"]


def test_run_generation_matched_think_pairing(by_family):
    prompts = [by_family[f] for f in ("override", "escalate_hard", "contradiction_catch", "abstention", "delegate_routine")]
    accepted, pairs, summary, _ = run_generation(prompts, lambda rec, j: mock_respond(rec, j, seed=77), k=4)
    assert len(accepted) >= 4
    assert pairs, "expected DPO pairs from planted failures"
    for p in pairs:
        assert isinstance(p["think_matched"], bool)
        assert p["chosen_score"] >= p["rejected_score"]
    assert any(p["think_matched"] for p in pairs)
    assert summary["n_prompts"] == 5 and summary["pass_at_k"] == 1.0
    assert "pass_at_1" in summary and "mean_think_tokens" in summary


def test_dry_run_end_to_end(tmp_path):
    out = tmp_path / "rft_out"
    rc = main(["--dry-run", "--k", "2", "--out-dir", str(out)])
    assert rc == 0
    assert (out / "rft_accepted_sft.jsonl").exists()
    assert (out / "rft_onpolicy_dpo.jsonl").exists()
    summary = json.loads((out / "rft_summary.json").read_text(encoding="utf-8"))
    assert summary["n_prompts"] == 240 and summary["k"] == 2
    assert 0.0 <= summary["pass_at_k"] <= 1.0


def test_eval_val_dry_run(tmp_path):
    out = tmp_path / "eval_out"
    rc = main(["--dry-run", "--eval-val", "--k", "1", "--out-dir", str(out)])
    assert rc == 0
    summary = json.loads((out / "eval_val_summary.json").read_text(encoding="utf-8"))
    assert summary["n_prompts"] == 48
