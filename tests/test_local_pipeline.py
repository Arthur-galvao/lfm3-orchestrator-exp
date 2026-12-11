"""Unit tests for local RX 7600 evaluation, calibration, and conflict dataset hygiene."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_gguf import wilson_ci95  # noqa: E402
from scripts.experiment_logprob_gate import calibrate_tau  # noqa: E402
from scripts.generate_conflicts_local import (  # noqa: E402
    CONFLICT_FAMILIES,
    _norm,
    build_clarify_target,
    build_dispatch_target,
    load_forbidden_sets,
)
from src.contract import ROSTER_ID, parse_model_output  # noqa: E402
from src.rewards import score_prediction  # noqa: E402


def test_wilson_ci95_matches_expected_bounds() -> None:
    lo, hi = wilson_ci95(13, 15)
    assert 0.60 <= lo <= 0.64
    assert 0.94 <= hi <= 0.98
    assert wilson_ci95(0, 0) == (0.0, 0.0)


def test_conflict_families_have_zero_eval_leakage_and_valid_targets() -> None:
    forbidden_prompts, forbidden_families = load_forbidden_sets()
    seen_fids = set()
    for fam in CONFLICT_FAMILIES:
        fid = fam["family_id"]
        assert fid not in seen_fids
        seen_fids.add(fid)
        assert fid not in forbidden_families

        for key in ("seed_clarify", "seed_resolved", "seed_clear"):
            assert _norm(fam[key]) not in forbidden_prompts

        c_target, c_gold = build_clarify_target(fam)
        c_parsed = parse_model_output(c_target, roster=ROSTER_ID)
        c_sc = score_prediction(c_target, c_gold, roster=ROSTER_ID)
        assert c_parsed.schema_valid, f"{fid} clarify schema errors: {c_parsed.schema_errors}"
        assert c_sc.mode_correct == 1.0 and c_sc.composite >= 0.90

        for is_res in (True, False):
            d_target, d_gold = build_dispatch_target(fam, is_resolved=is_res)
            d_parsed = parse_model_output(d_target, roster=ROSTER_ID)
            d_sc = score_prediction(d_target, d_gold, roster=ROSTER_ID)
            assert d_parsed.schema_valid, f"{fid} dispatch schema errors: {d_parsed.schema_errors}"
            assert d_sc.mode_correct == 1.0 and d_sc.composite >= 0.90


def test_calibrate_tau_respects_over_asking_cap() -> None:
    dev = [
        {"source": "val", "expected_mode": "clarify", "margin": 2.0},
        {"source": "val", "expected_mode": "clarify", "margin": -1.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -5.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -6.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -7.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -8.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -9.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -10.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -11.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -12.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -13.0},
        {"source": "val", "expected_mode": "dispatch", "margin": -14.0},
        {"source": "val_conflicts", "expected_mode": "clarify", "margin": -2.0},
        {"source": "val_conflicts", "expected_mode": "dispatch", "margin": -7.5},
    ]
    tau, stats = calibrate_tau(dev, max_over_ask=0.10)
    assert -5.0 < tau <= -2.0
    assert stats["val_over_rate"] <= 0.10
    assert stats["dev_prem_rate"] == 0.0
