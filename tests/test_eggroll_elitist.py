"""Unit tests for the pure selection/checkpoint helpers of the elitist EGGROLL trainer."""

import pytest
import torch

from scripts.train_eggroll_elitist import (
    can_resume,
    load_state,
    rank_topk_children,
    save_state,
    select_next_parent,
)


def _state(*values):
    return {"w": torch.tensor([list(values)], dtype=torch.float32)}


def _select(totals, child_states, **overrides):
    kwargs = dict(
        sigma_rel=0.04,
        sigma_init=0.04,
        sigma_min=0.008,
        sigma_max=0.09,
        min_margin=0.002,
        wins=0,
        stalls=0,
    )
    kwargs.update(overrides)
    return select_next_parent(_state(1.0), {"w": 2.0}, totals, child_states, **kwargs)


def test_win_beats_margin_promotes_child():
    parent = _state(1.0)
    child_a = _state(2.0)
    child_b = _state(3.0)
    d = select_next_parent(
        parent, {"w": 2.0}, [0.50, 0.51, 0.55], [child_a, child_b],
        sigma_rel=0.04, sigma_init=0.04, sigma_min=0.008, sigma_max=0.09,
        min_margin=0.002, wins=1, stalls=2,
    )
    assert d["improved"] is True
    assert d["best_child_idx"] == 2
    assert d["winner_idx"] == 2
    assert torch.equal(d["parent_state"]["w"], child_b["w"])
    assert d["wins"] == 2
    assert d["stalls"] == 0
    assert d["sigma_rel"] == pytest.approx(0.04 * 1.05)
    assert d["param_scales"]["w"] == pytest.approx(3.0)


def test_tie_or_below_margin_keeps_parent_unchanged():
    parent = _state(1.0)
    child = _state(2.0)
    for totals in ([0.50, 0.50, 0.49], [0.50, 0.501, 0.499]):
        d = select_next_parent(
            parent, {"w": 2.0}, totals, [child, child],
            sigma_rel=0.04, sigma_init=0.04, sigma_min=0.008, sigma_max=0.09,
            min_margin=0.002, wins=3, stalls=0,
        )
        assert d["improved"] is False
        assert d["winner_idx"] == 0
        assert d["parent_state"] is parent
        assert d["wins"] == 3
        assert d["stalls"] == 1
        assert d["sigma_rel"] == pytest.approx(0.04 * 0.92)


def test_sigma_expansion_and_contraction_respect_bounds():
    win = _select([0.5, 0.9], [_state(2.0)], sigma_rel=0.09)
    assert win["sigma_rel"] == pytest.approx(0.09)  # capped at sigma_max

    loss = _select([0.5, 0.1], [_state(2.0)], sigma_rel=0.008)
    assert loss["sigma_rel"] == pytest.approx(0.008)  # floored at sigma_min


def test_stall_escape_bumps_sigma_after_four_stalls():
    d = _select([0.5, 0.1], [_state(2.0)], sigma_rel=0.02, sigma_init=0.04, stalls=3)
    expected = min(0.09, max(0.02 * 0.92 * 1.35, 0.04 * 0.70))
    assert d["sigma_rel"] == pytest.approx(expected)
    assert d["stalls"] == 0
    assert d["winner_idx"] == 0


def test_rank_topk_children_returns_parent_plus_best_children():
    assert rank_topk_children([0.5, 0.4, 0.9, 0.7, 0.6], 2) == [0, 2, 3]
    assert rank_topk_children([0.5, 0.4, 0.9], 0) == [0]
    assert rank_topk_children([0.5], 3) == [0]


def test_save_load_state_round_trip(tmp_path):
    run = tmp_path / "run"
    state = {
        "w": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        "b": torch.tensor([0.5, -0.5], dtype=torch.float32),
    }
    meta = {"start_gen": 7, "sigma_rel": 0.04, "best_val": 0.8123, "wins": 4, "stalls": 2}
    save_state(run, state, meta)

    assert can_resume(run)
    assert (run / "latest" / "adapter_model.safetensors").exists()
    assert (run / "state.json").exists()

    loaded, loaded_meta = load_state(run)
    assert set(loaded) == set(state)
    for key in state:
        assert torch.equal(loaded[key], state[key])
    assert loaded_meta == meta
