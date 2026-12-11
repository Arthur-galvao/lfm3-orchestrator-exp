"""CPU-only tests for scripts/soup_and_dawe_v24.py (no GPU, no llama-server)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.soup_and_dawe_v24 import (  # noqa: E402
    build_merged_state,
    build_synthetic_base_state,
    interpolate_deltas,
    main,
    make_synthetic_adapters,
    make_synthetic_dawe_unit_deltas,
    materialize_adapter_delta,
    normalize_lora_module,
    plateau_selection_details,
    run_dawe_sweep,
    select_plateau_center,
    select_soup_winner,
)


def _manual_delta(adapter_dir: Path, module: str) -> torch.Tensor:
    """scaling * B @ A computed by hand from the raw safetensors + config."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    prefix = f"base_model.model.{module}"
    a = state[f"{prefix}.lora_A.weight"].float()
    b = state[f"{prefix}.lora_B.weight"].float()
    r = a.shape[0]
    alpha = float((config.get("alpha_pattern") or {}).get(module, config["lora_alpha"]))
    scaling = alpha / (r**0.5 if config.get("use_rslora") else r)
    return scaling * (b @ a)


def test_exact_interpolation_mismatched_ranks_and_targets(tmp_path):
    a_dir, b_dir = make_synthetic_adapters(tmp_path / "adapters")
    delta_a = materialize_adapter_delta(a_dir)
    delta_b = materialize_adapter_delta(b_dir)

    mod_o6 = "model.layers.6.self_attn.o_proj"
    mod_w8 = "model.layers.8.feed_forward.w2"
    mod_only_a = "model.layers.10.self_attn.o_proj"
    mod_only_b = "model.layers.14.self_attn.o_proj"
    # Materialization matches hand-computed scaling * B@A even though ranks,
    # lora_alpha and alpha_pattern differ between the two adapters.
    assert torch.allclose(delta_a[mod_o6], _manual_delta(a_dir, mod_o6), atol=1e-6)
    assert torch.allclose(delta_b[mod_o6], _manual_delta(b_dir, mod_o6), atol=1e-6)
    assert torch.allclose(delta_b[mod_w8], _manual_delta(b_dir, mod_w8), atol=1e-6)

    alpha = 0.3
    merged = interpolate_deltas(delta_a, delta_b, alpha)
    assert set(merged) == {mod_o6, mod_w8, mod_only_a, mod_only_b}
    expected_shared = alpha * _manual_delta(a_dir, mod_o6) + (1 - alpha) * _manual_delta(b_dir, mod_o6)
    assert torch.allclose(merged[mod_o6], expected_shared, atol=1e-6)
    # Modules present in only one adapter interpolate against zeros.
    assert torch.allclose(merged[mod_only_a], alpha * delta_a[mod_only_a], atol=1e-6)
    assert torch.allclose(merged[mod_only_b], (1 - alpha) * delta_b[mod_only_b], atol=1e-6)
    # Endpoints recover each adapter's delta on shared modules.
    assert torch.allclose(interpolate_deltas(delta_a, delta_b, 1.0)[mod_o6], delta_a[mod_o6], atol=1e-6)
    assert torch.allclose(interpolate_deltas(delta_a, delta_b, 0.0)[mod_o6], delta_b[mod_o6], atol=1e-6)


def test_normalize_and_merged_state(tmp_path):
    assert normalize_lora_module("base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight") == \
        "model.layers.0.self_attn.o_proj"
    a_dir, b_dir = make_synthetic_adapters(tmp_path / "adapters")
    delta_a = materialize_adapter_delta(a_dir)
    delta_b = materialize_adapter_delta(b_dir)
    base = build_synthetic_base_state(delta_a, delta_b)
    base_before = {k: v.clone() for k, v in base.items()}
    soup = interpolate_deltas(delta_a, delta_b, 0.5)
    merged = build_merged_state(base, soup)
    for module, d in soup.items():
        param = f"{module}.weight"
        assert torch.allclose(merged[param], base_before[param] + d, atol=1e-6)
    # Untouched entries pass through and the base dict is never mutated.
    assert torch.allclose(merged["model.embed_tokens.weight"], base_before["model.embed_tokens.weight"])
    for k, v in base.items():
        assert torch.equal(v, base_before[k])


def _row(alpha, val, smoke, role_work=0):
    return {
        "alpha": float(alpha),
        "val_structural_score": float(val),
        "smoke_pass": int(smoke),
        "role_work_count": int(role_work),
        "xml_valid_rate": 1.0,
    }


def test_plateau_center_prefers_center_over_noisy_spike():
    results = [
        _row(0.0, 0.70, 3),
        _row(0.25, 0.845, 4),
        _row(0.40, 0.850, 4),
        _row(0.50, 0.848, 5),
        _row(0.65, 0.860, 4),  # isolated noisy spike at the edge
    ]
    details = plateau_selection_details(results)
    # Plateau (within 0.015 of 0.860) = all four candidates; its center/median
    # is 0.45, realized by alpha 0.40 (tie -> lower), NOT the 0.65 spike.
    assert details["plateau_alphas"] == [0.25, 0.40, 0.50, 0.65]
    assert details["winner_alpha"] == 0.40
    assert select_plateau_center(results)["alpha"] == 0.40


def test_plateau_keeps_baseline_when_all_alphas_regress():
    results = [_row(0.0, 0.80, 4), _row(0.25, 0.70, 6), _row(0.40, 0.72, 6), _row(0.50, 0.69, 6)]
    assert select_plateau_center(results)["alpha"] == 0.0
    # Even when regressed alphas sit inside the plateau band, the promotion
    # guard (val >= baseline - 0.002) keeps alpha=0.0.
    results2 = [_row(0.0, 0.800, 4), _row(0.25, 0.795, 6), _row(0.40, 0.796, 6), _row(0.50, 0.795, 6)]
    details = plateau_selection_details(results2)
    assert details["winner_alpha"] == 0.0
    assert details["promoted_over_baseline"] is False


def test_plateau_guard_blocks_smoke_regression():
    results = [_row(0.0, 0.80, 5), _row(0.25, 0.82, 4), _row(0.40, 0.83, 4), _row(0.50, 0.82, 4)]
    details = plateau_selection_details(results)
    assert details["winner_alpha"] == 0.0
    assert details["guard_reason"] == "smoke_regressed_below_baseline"


def test_soup_winner_tiebreaks():
    results = [
        _row(0.3, 0.85, 4),
        _row(0.5, 0.85, 6),
        _row(0.7, 0.85, 6, role_work=2),
        _row(1.0, 0.80, 6),
    ]
    # Same val: smoke decides (6 > 4); among smoke ties, zero role=work wins.
    assert select_soup_winner(results)["alpha"] == 0.5


def test_dawe_plateau_integration_with_injected_evaluator(tmp_path):
    table = {0.0: (0.70, 3), 0.25: (0.845, 4), 0.40: (0.850, 4), 0.50: (0.848, 5), 0.65: (0.860, 4)}

    def fake_eval(gguf, alpha, mode):
        val, smoke = table[float(alpha)]
        return {
            "val_structural_score": val, "val_pass_at_1": val, "smoke_pass": smoke,
            "smoke_total": 6, "role_work_count": 0, "xml_valid_rate": 1.0,
        }

    report = run_dawe_sweep(
        alphas=[0.25, 0.40, 0.50, 0.65], out_dir=tmp_path / "dawe",
        dry_run=True, unit_deltas=make_synthetic_dawe_unit_deltas(), eval_fn=fake_eval,
    )
    assert report["winner_alpha"] == 0.40
    assert report["plateau_alphas"] == [0.25, 0.40, 0.50, 0.65]
    assert [r["alpha"] for r in report["results"]] == [0.0, 0.25, 0.40, 0.50, 0.65]
    assert (tmp_path / "dawe" / "wsp_subspace.pt").is_file()
    tmp_hfs = tmp_path / "dawe" / "_tmp_hfs"
    assert not tmp_hfs.exists() or not list(tmp_hfs.iterdir())


def test_dry_run_soup_end_to_end(tmp_path):
    out = tmp_path / "soup_out"
    rc = main(["--mode", "soup", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    report = json.loads((out / "soup_sweep_report.json").read_text(encoding="utf-8"))
    assert (out / "soup_sweep_report.md").is_file()
    assert report["winner_alpha"] in {0.3, 0.5, 0.7, 1.0}
    assert [r["alpha"] for r in report["results"]] == [0.3, 0.5, 0.7, 1.0]
    assert (out / "best_hf" / "model.safetensors").is_file()
    assert (out / "v24_soup_best_q8_0.gguf").is_file()
    tmp_hfs = out / "_tmp_hfs"
    assert not tmp_hfs.exists() or not list(tmp_hfs.iterdir())


def test_dry_run_dawe_sweep_end_to_end(tmp_path):
    out = tmp_path / "dawe_out"
    rc = main(["--mode", "dawe-sweep", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    report = json.loads((out / "dawe_plateau_report.json").read_text(encoding="utf-8"))
    assert (out / "dawe_plateau_report.md").is_file()
    assert report["winner_alpha"] in {0.0, 0.25, 0.40, 0.50, 0.65}
    assert 0.0 in [r["alpha"] for r in report["results"]]
    assert (out / "best_hf" / "model.safetensors").is_file()
    assert (out / "v24_dawe_best_q8_0.gguf").is_file()
    assert (out / "wsp_subspace.pt").is_file()
    tmp_hfs = out / "_tmp_hfs"
    assert not tmp_hfs.exists() or not list(tmp_hfs.iterdir())
