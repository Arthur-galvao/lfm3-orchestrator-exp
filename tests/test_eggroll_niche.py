"""Unit tests for Stage 1 Top-3 Niche + Crossover EGGROLL trainer and Audit Judge."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_eggroll_niche import (  # noqa: E402
    NICHE_NAMES,
    STAGE1_EXTRA_CONFLICTS,
    apply_judge_defect_caps,
    blend_states,
    blend_three_states,
    build_judge_task_spec,
    can_resume_archive,
    load_archive_state,
    parse_audit_judge_response,
    query_inkling_audit_judge,
    rank_children_for_judging,
    relative_state_distance,
    save_archive_state,
    score_candidate_stage1,
    select_niche_archive,
)


def _st(val: float) -> dict[str, torch.Tensor]:
    return {"layer.lora_A": torch.full((4, 4), val, dtype=torch.float32)}


def test_parse_audit_judge_response_variants() -> None:
    clean = '<|content_text|>{"audit": "Catches Tauri/Netlify conflict.", "critical": 9, "fidelity": 8, "clarity": 9, "humility": 8}'
    res = parse_audit_judge_response(clean)
    assert res["ok"] == 1.0
    assert res["critical"] == 0.9
    assert res["fidelity"] == 0.8
    assert res["clarity"] == 0.9
    assert res["humility"] == 0.8
    assert abs(res["mean"] - 0.85) < 1e-6
    assert "Tauri/Netlify" in res["audit"]

    # Unescaped inner quote fallback
    messy = '{"audit": "Dropped "Rust" constraint.", "critical": 2, "fidelity": 1, "clarity": 4, "humility": 3}'
    res2 = parse_audit_judge_response(messy)
    assert res2["ok"] == 1.0
    assert res2["critical"] == 0.2
    assert res2["fidelity"] == 0.1

    # Invalid output
    bad = "totally broken response"
    res3 = parse_audit_judge_response(bad)
    assert res3["ok"] == 0.0 and res3["mean"] == 0.5


def test_score_candidate_stage1_70_30_and_hard_gate() -> None:
    rows = [
        {"id": "r1", "messages": [{"role": "user", "content": "x"}], "gold": {"expected_mode": "clarify"}},
        {"id": "r2", "messages": [{"role": "user", "content": "y"}], "gold": {"expected_mode": "dispatch"}},
    ]
    cands = [
        {"raw": "<think>check</think>{\"mode\":\"clarify\"}", "det_dict": {"det": 0.90, "mode_ok": True, "parsed_json": {"mode": "clarify"}}},
        {"raw": "<think>bad</think>{\"mode\":\"clarify\"}", "det_dict": {"det": 0.40, "mode_ok": False, "parsed_json": {"mode": "clarify"}}},
    ]
    fake_judge = {"audit": "ok", "critical": 0.8, "fidelity": 0.6, "clarity": 0.7, "humility": 0.7, "mean": 0.7, "ok": 1.0}
    with patch("scripts.train_eggroll_niche.query_inkling_audit_judge", return_value=fake_judge) as mock_j:
        cache: dict[tuple[str, str], dict[str, object]] = {}
        sc = score_candidate_stage1(
            rows, cands, use_judge=True, judge_port=8179, det_weight=0.30, judge_weight=0.70, judge_cache=cache
        )
        # Hard gate skips judge on r2 (mode_ok=False)
        assert mock_j.call_count == 1
        # Second identical call hits judge_cache (0 extra judge HTTP calls)
        sc2 = score_candidate_stage1(
            rows, cands, use_judge=True, judge_port=8179, det_weight=0.30, judge_weight=0.70, judge_cache=cache
        )
        assert mock_j.call_count == 1
        assert abs(sc2["total"] - sc["total"]) < 1e-6
        # r1 = 0.30*0.90 + 0.70*0.70 = 0.76; r2 = 0.30*0.40 + 0.70*0.0 = 0.12 -> avg 0.44
        assert abs(sc["total"] - 0.44) < 1e-6
        assert abs(sc["critical"] - 0.40) < 1e-6  # (0.8 + 0.0) / 2
        assert len(sc["audits"]) == 2


def test_select_niche_archive_enforces_diversity_and_safety_floor() -> None:
    # 0 = incumbent general, 1 = clone of 0, 2 = high critical (safe), 3 = high fidelity (safe),
    # 4 = broken gibberish with fake high critical (below safety floor -> must be rejected)
    states = [_st(1.0), _st(1.0), _st(2.0), _st(3.0), _st(4.0)]
    metas = [
        {"total": 0.75, "det": 0.80, "niche_critical": 0.70, "niche_fidelity": 0.70},
        {"total": 0.75, "det": 0.80, "niche_critical": 0.99, "niche_fidelity": 0.99},  # clone of 0
        {"total": 0.70, "det": 0.78, "niche_critical": 0.88, "niche_fidelity": 0.65},  # distinct critical
        {"total": 0.71, "det": 0.79, "niche_critical": 0.66, "niche_fidelity": 0.89},  # distinct fidelity
        {"total": 0.50, "det": 0.40, "niche_critical": 0.98, "niche_fidelity": 0.50},  # below floor (0.75-0.08=0.67)
    ]
    dec = select_niche_archive(
        metas,
        states,
        incumbent_indices={"general": 0, "critical": 0, "fidelity": 0},
        sigmas={n: 0.04 for n in NICHE_NAMES},
        wins={n: 0 for n in NICHE_NAMES},
        stalls={n: 0 for n in NICHE_NAMES},
        sigma_init=0.04,
        sigma_min=0.008,
        sigma_max=0.09,
        min_margin=0.002,
        niche_floor=0.08,
    )
    assert dec["chosen_indices"]["general"] == 0
    assert dec["chosen_indices"]["critical"] == 2  # skipped clone (1) and unsafe broken cand (4)
    assert dec["chosen_indices"]["fidelity"] == 3
    assert dec["improved"]["general"] is False
    assert dec["improved"]["critical"] is True
    assert dec["improved"]["fidelity"] is True
    assert dec["sigmas"]["general"] < 0.04
    assert dec["sigmas"]["critical"] > 0.04
    assert dec["sigmas"]["fidelity"] > 0.04


def test_blend_crossover_and_judge_ranking() -> None:
    a, b, c = _st(1.0), _st(3.0), _st(5.0)
    b2 = blend_states(a, b, alpha=0.5)
    assert torch.allclose(b2["layer.lora_A"], torch.full((4, 4), 2.0))
    b3 = blend_three_states(a, b, c, weights=(0.4, 0.3, 0.3))
    assert torch.allclose(b3["layer.lora_A"], torch.full((4, 4), 2.8))
    assert relative_state_distance(a, a) == 0.0
    assert relative_state_distance(a, b) > 0.5

    # Parents 0,1,2; mutated 3..8; crossovers 9,10
    det = [0.7, 0.7, 0.7, 0.4, 0.9, 0.6, 0.85, 0.5, 0.8, 0.65, 0.66]
    ranked = rank_children_for_judging(det, n_parents=3, crossover_indices=[9, 10], judge_topk=2)
    assert ranked == [0, 1, 2, 9, 10, 4, 6]


def test_archive_save_load_resume_roundtrip(tmp_path: Path) -> None:
    assert not can_resume_archive(tmp_path)
    archive = {"general": _st(1.0), "critical": _st(2.0), "fidelity": _st(3.0)}
    meta = {"gen": 3, "start_gen": 4, "best_val": 0.72, "sigmas": {n: 0.04 for n in NICHE_NAMES}}
    save_archive_state(tmp_path, archive, meta)
    assert can_resume_archive(tmp_path)
    assert (tmp_path / "latest" / "adapter_model.safetensors").exists()

    loaded_arch, loaded_meta = load_archive_state(tmp_path)
    assert loaded_meta["start_gen"] == 4
    assert torch.allclose(loaded_arch["critical"]["layer.lora_A"], _st(2.0)["layer.lora_A"])
    assert torch.allclose(loaded_arch["fidelity"]["layer.lora_A"], _st(3.0)["layer.lora_A"])


def test_stage1_extra_conflicts_disjoint_from_immutable_evals() -> None:
    eval_texts: set[str] = set()
    for rel in ("data/eval_immutable_id.jsonl", "data/eval_immutable_ood.jsonl", "data/eval_stress_perturb.jsonl"):
        p = ROOT / rel
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    eval_texts.add(row["messages"][-1]["content"].strip().lower())
    for row in STAGE1_EXTRA_CONFLICTS:
        txt = row["messages"][-1]["content"].strip().lower()
        assert txt not in eval_texts


def test_parse_audit_judge_enforces_defect_caps_against_inflation() -> None:
    inflated = (
        '<|content_text|>{"audit": "Missed Tauri/Netlify conflict and dropped Rust + added boilerplate.", '
        '"defects": {"lazy_think": true, "missed_conflict": true, "dropped_detail": true, '
        '"invented_boilerplate": true, "bad_delegation": true}, '
        '"critical": 8, "fidelity": 8, "clarity": 7, "humility": 8}'
    )
    res = parse_audit_judge_response(inflated)
    assert res["ok"] == 1.0
    assert res["critical"] == 0.2
    assert res["fidelity"] == 0.2
    assert res["clarity"] == 0.7
    assert res["humility"] == 0.4
    assert "missed_conflict->critical<=2" in res["caps_applied"]
    assert "dropped+boilerplate->fidelity<=2" in res["caps_applied"]
    assert "bad_delegation->humility<=4" in res["caps_applied"]

    # Single defect caps
    vals, caps = apply_judge_defect_caps(
        {"critical": 0.8, "fidelity": 0.8, "clarity": 0.8, "humility": 0.8},
        {"lazy_think": True, "missed_conflict": False, "dropped_detail": True, "invented_boilerplate": False, "bad_delegation": False},
    )
    assert vals["critical"] == 0.5
    assert vals["fidelity"] == 0.4
    assert vals["humility"] == 0.8
    assert len(caps) == 2


def test_query_inkling_audit_judge_python_guardrails_and_spec() -> None:
    row = STAGE1_EXTRA_CONFLICTS[4]  # s1_resolved_react_rust_fly
    spec = build_judge_task_spec(row)
    assert "Archetype: conflict_resolved" in spec
    assert "Must preserve in JSON: React, Tailwind, Netlify, Rust, Fly.io, Supabase, freemium" in spec

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            # Judge tries to inflate to 8 across the board despite empty <think> and dropped Rust/Fly.io
            return {
                "content": ' "Looks okay.", "defects": {"lazy_think": false, "missed_conflict": false, '
                '"dropped_detail": false, "invented_boilerplate": false, "bad_delegation": false}, '
                '"critical": 8, "fidelity": 8, "clarity": 8, "humility": 8}'
            }

    with patch("scripts.train_eggroll_niche.httpx.post", return_value=_FakeResp()) as mock_post:
        res = query_inkling_audit_judge(
            8179,
            row,
            raw_output='<think>ok</think>{"mode":"dispatch","structured_brief":{"goal":"Site React"}}',
            cand_json={"mode": "dispatch", "structured_brief": {"goal": "Site React"}},
        )
        assert mock_post.call_args.kwargs["json"]["temperature"] == 0.0
        assert res["defects"]["lazy_think"] is True
        assert res["defects"]["dropped_detail"] is True
        assert res["critical"] == 0.5
        assert res["fidelity"] == 0.4
        assert any("py:empty_or_tiny_think" in c for c in res["caps_applied"])
        assert any("py:missing_preserve" in c for c in res["caps_applied"])


def test_server_starter_ngl_and_judge_ctx_threads(tmp_path: Path) -> None:
    from scripts.train_eggroll_llamacpp import start_lora_server
    from scripts.train_eggroll_rx7600 import start_inkling_judge

    class _FakeProc:
        def poll(self) -> None:
            return None

    class _OkHealth:
        status_code = 200

    with (
        patch("scripts.train_eggroll_llamacpp.subprocess.Popen", return_value=_FakeProc()) as pop_lfm,
        patch("scripts.train_eggroll_llamacpp.httpx.get", return_value=_OkHealth()),
    ):
        start_lora_server(tmp_path / "base.gguf", [tmp_path / "l.gguf"], 8195, 6, tmp_path / "lfm.log", ngl=99)
        cmd_lfm = pop_lfm.call_args.args[0]
        assert cmd_lfm[cmd_lfm.index("-ngl") + 1] == "99"
        assert cmd_lfm[cmd_lfm.index("-t") + 1] == "6"

    with (
        patch("scripts.train_eggroll_rx7600.subprocess.Popen", return_value=_FakeProc()) as pop_ink,
        patch("scripts.train_eggroll_rx7600.httpx.get", return_value=_OkHealth()),
    ):
        start_inkling_judge(8179, tmp_path / "ink.log", ctx_size=4096, threads=6)
        cmd_ink = pop_ink.call_args.args[0]
        assert cmd_ink[cmd_ink.index("-c") + 1] == "4096"
        assert cmd_ink[cmd_ink.index("-t") + 1] == "6"

