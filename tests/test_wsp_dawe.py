"""Fast CPU unit tests for src/wsp_dawe.py (tiny synthetic LFM3, no GPU)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.wsp_dawe import (  # noqa: E402
    AXIS_LAYER_PRESETS,
    CONTRASTIVE_PAIRS,
    REAL_LFM3_LAYER_TYPES,
    LeakChecker,
    apply_dawe_patches,
    compute_covariance,
    compute_dawe_patch,
    compute_dawe_patch_info,
    default_frozen_eval_paths,
    export_wsp_subspace,
    is_protected_module_name,
    probe_layers_auc,
    prune_dawe_delta,
    resolve_target_modules,
    sample_hybrid_eggroll_perturbation,
)

# Real Lfm3Config: pad/bos/eos defaults (124893...) exceed a tiny vocab, so
# they are set inside the tiny-vocab range below.
TINY_LAYER_TYPES = list(REAL_LFM3_LAYER_TYPES)


def _tiny_model():
    from transformers import Lfm3Config, Lfm3ForCausalLM

    config = Lfm3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        layer_types=list(TINY_LAYER_TYPES),
        sliding_window=16,
        conv_L_cache=4,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Lfm3ForCausalLM(config).eval()


def _synthetic_ids(n_pos: int, n_neg: int, seq_len: int = 9) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    pos, neg = [], []
    for i in range(n_pos):
        gen = torch.Generator().manual_seed(1000 + i)
        pos.append(torch.randint(10, 500, (seq_len,), generator=gen))
    for i in range(n_neg):
        gen = torch.Generator().manual_seed(2000 + i)
        neg.append(torch.randint(10, 500, (seq_len,), generator=gen))
    return pos, neg


# --------------------------------------------------------------------------- #
# 1. Exact ROME ridge equation (+ multi-key)
# --------------------------------------------------------------------------- #
def test_exact_rome_ridge_equation():
    gen = torch.Generator().manual_seed(7)
    d_in, d_out, n_neutral = 48, 32, 256
    W = torch.randn(d_out, d_in, generator=gen)
    K_neutral = torch.randn(n_neutral, d_in, generator=gen)
    k = torch.randn(d_in, generator=gen)
    d = torch.randn(d_out, generator=gen)
    alpha = 2.5
    delta = compute_dawe_patch(K_neutral, k, d, alpha=alpha, ridge_lambda=0.7)
    assert delta.dtype == torch.float32
    assert delta.shape == (d_out, d_in)
    err = ((W + delta) @ k - (W @ k + alpha * d)).abs().max().item()
    assert err < 1e-4, err

    info = compute_dawe_patch_info(K_neutral, k, d, alpha=alpha, ridge_lambda=0.7)
    # combined key reproduces the rank-1 form: delta = alpha * d (x) w^T
    rank1 = alpha * torch.outer(d, info.combined_key)
    assert (info.delta_w - rank1).abs().max().item() < 1e-5


def test_multi_key_batched_edit_is_exact():
    gen = torch.Generator().manual_seed(11)
    d_in, d_out, m = 40, 24, 4
    K_neutral = torch.randn(200, d_in, generator=gen)
    K_trig = torch.randn(m, d_in, generator=gen)
    d = torch.randn(d_out, generator=gen)
    alpha = 1.75
    delta = compute_dawe_patch(K_neutral, K_trig, d, alpha=alpha, ridge_lambda=0.5)
    for i in range(m):
        err = (delta @ K_trig[i] - alpha * d).abs().max().item()
        assert err < 1e-4, (i, err)


# --------------------------------------------------------------------------- #
# 2. Covariance preservation for keys orthogonal under (C + lam I)^-1
# --------------------------------------------------------------------------- #
def test_covariance_preservation_orthogonal_neutral_key():
    gen = torch.Generator().manual_seed(13)
    d_in, d_out = 48, 32
    K_neutral = torch.randn(256, d_in, generator=gen)
    k = torch.randn(d_in, generator=gen)
    d = torch.randn(d_out, generator=gen)
    lam = 0.7
    delta = compute_dawe_patch(K_neutral, k, d, alpha=1.5, ridge_lambda=lam)
    C = compute_covariance(K_neutral)
    A = C + lam * torch.eye(d_in)
    u = torch.linalg.solve(A, k).reshape(-1)
    r = torch.randn(d_in, generator=gen)
    # k_n orthogonal to k under A^-1: u^T k_n == k^T A^-1 k_n == 0
    k_n = r - k * (float(u @ r) / float(u @ k))
    assert abs(float(u @ k_n)) < 1e-5
    drift = (delta @ k_n).norm().item()
    assert drift < 1e-4, drift


# --------------------------------------------------------------------------- #
# 3. DAWE sparse pruning: keep_frac / keep_energy + projection preservation
# --------------------------------------------------------------------------- #
def _projection(delta: torch.Tensor, k: torch.Tensor, d: torch.Tensor) -> float:
    return float(((delta @ k) * d).sum().item() / float((d * d).sum().item()))


def test_dawe_pruning_keep_frac_and_projection():
    gen = torch.Generator().manual_seed(17)
    d_in, d_out = 64, 48
    K_neutral = torch.randn(300, d_in, generator=gen)
    k = torch.randn(d_in, generator=gen)
    d = torch.randn(d_out, generator=gen)
    alpha = 2.0
    dense = compute_dawe_patch(K_neutral, k, d, alpha=alpha, ridge_lambda=0.7)
    pruned = prune_dawe_delta(dense, k, d, keep_frac=0.005)
    numel = dense.numel()
    kept = int((pruned != 0).sum().item())
    assert 0 < kept <= math.ceil(0.005 * numel), kept
    assert abs(_projection(dense, k, d) - alpha) < 1e-4
    assert abs(_projection(pruned, k, d) - _projection(dense, k, d)) < 1e-4


def test_dawe_pruning_keep_energy():
    gen = torch.Generator().manual_seed(19)
    d_in, d_out = 48, 32
    K_neutral = torch.randn(200, d_in, generator=gen)
    k = torch.randn(d_in, generator=gen)
    d = torch.randn(d_out, generator=gen)
    dense = compute_dawe_patch(K_neutral, k, d, alpha=1.25, ridge_lambda=0.9)
    pruned = prune_dawe_delta(dense, k, d, keep_energy=0.90)
    energy_kept = float((pruned**2).sum().item() / (dense**2).sum().item())
    # Rescaling preserves the directional projection (and scales energy up).
    assert abs(_projection(pruned, k, d) - _projection(dense, k, d)) < 1e-4
    assert int((pruned != 0).sum().item()) < dense.numel()
    assert energy_kept >= 0.85  # survivors held >=90% of dense energy pre-rescale


def test_pruning_rejects_both_options():
    delta = torch.randn(8, 8)
    k = torch.randn(8)
    d = torch.randn(8)
    with pytest.raises(ValueError):
        prune_dawe_delta(delta, k, d, keep_frac=0.1, keep_energy=0.9)


# --------------------------------------------------------------------------- #
# 4. probe_layers_auc on the tiny 24-layer hybrid + verified module names
# --------------------------------------------------------------------------- #
def test_verified_module_names_and_presets():
    model = _tiny_model()
    modules = dict(model.named_modules())
    # Exact attribute paths verified against modeling_lfm3.py:
    # attention output projection is o_proj (not out_proj), MLP down is w2.
    assert "model.layers.6.self_attn.o_proj" in modules
    assert "model.layers.6.feed_forward.w2" in modules
    assert "model.layers.2.self_attn.o_proj" in modules  # full_attention
    assert "model.layers.4.self_attn.o_proj" in modules  # sliding_attention
    assert "model.layers.0.feed_forward.w2" in modules
    w2 = modules["model.layers.8.feed_forward.w2"]
    assert isinstance(w2, torch.nn.Linear)
    assert w2.weight.shape[0] == 64  # down-projection -> hidden_size

    for axis, preset in AXIS_LAYER_PRESETS.items():
        targets = resolve_target_modules(model, axis=axis)
        assert len(targets) == len(preset["layers"])
        for name in targets:
            assert not is_protected_module_name(name)
            assert ".conv." not in name
            assert "embed_tokens" not in name and "lm_head" not in name

    # Applying a patch to a preset target works; protected names are refused.
    target_name = sorted(resolve_target_modules(model, axis="override_obey"))[0]
    mod = modules[target_name]
    delta = torch.zeros_like(mod.weight, dtype=torch.float32)
    apply_dawe_patches(model, {target_name: delta})
    with pytest.raises(ValueError):
        apply_dawe_patches(model, {"model.layers.0.conv.in_proj": torch.zeros(64, 64)})


def test_probe_layers_auc_tiny_hybrid_all_layer_types():
    model = _tiny_model()
    pos, neg = _synthetic_ids(n_pos=6, n_neg=6)
    result = probe_layers_auc(
        model, pos, neg, axis="override_obey", ridge_lambda=1.0, n_folds=3, seed=0
    )
    entries = result.entries
    assert len(entries) == 24
    assert [e["layer_idx"] for e in entries] == list(range(24))
    assert [e["layer_type"] for e in entries] == TINY_LAYER_TYPES
    assert {e["layer_type"] for e in entries} == {"conv", "sliding_attention", "full_attention"}
    for e in entries:
        assert 0.0 <= e["probe_auc"] <= 1.0
        assert e["mean_diff_norm"] > 0.0
        assert e["recommended_role"]
    # Target linear inputs/outputs captured for preset modules.
    names = set(result.activations.target_names)
    assert any(n.endswith("layers.6.self_attn.o_proj") for n in names)
    assert result.activations.k_pos[sorted(names)[0]].shape[0] == 6
    assert result.activations.hidden_pos[0].shape == (6, 64)


# --------------------------------------------------------------------------- #
# 5. Hybrid EGGROLL perturbation structure + determinism; subspace export
# --------------------------------------------------------------------------- #
def test_hybrid_perturbation_half_subspace_half_orthogonal():
    gen = torch.Generator().manual_seed(23)
    d_out, d_in = 32, 48
    U_k, _ = torch.linalg.qr(torch.randn(d_out, 8, generator=gen), mode="reduced")
    pert = sample_hybrid_eggroll_perturbation(
        (d_out, d_in), U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5
    )
    assert pert.delta.shape == (d_out, d_in)
    assert (pert.delta - pert.subspace_part - pert.orthogonal_part).abs().max().item() < 1e-6
    assert pert.subspace_basis.shape == (d_out, 2)   # half of rank 4
    assert pert.orthogonal_basis.shape[1] == 2       # other half
    # Orthogonal part lives in the complement of the FULL U_k.
    if pert.orthogonal_part.norm().item() > 0:
        gram = pert.orthogonal_basis.T @ U_k
        assert gram.abs().max().item() < 1e-5
        gram2 = pert.subspace_part.T @ pert.orthogonal_part
        assert gram2.abs().max().item() < 1e-4
    # Deterministic under the same seed; differs under another seed.
    again = sample_hybrid_eggroll_perturbation(
        (d_out, d_in), U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5
    )
    assert torch.equal(pert.delta, again.delta)
    other = sample_hybrid_eggroll_perturbation(
        (d_out, d_in), U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=6
    )
    assert not torch.allclose(pert.delta, other.delta)


def _hybrid_case():
    gen = torch.Generator().manual_seed(23)
    d_out, d_in = 32, 48
    U_k, _ = torch.linalg.qr(torch.randn(d_out, 8, generator=gen), mode="reduced")
    return (d_out, d_in), U_k


def test_wsp_weight_half_is_bit_for_bit_default():
    shape, U_k = _hybrid_case()
    default = sample_hybrid_eggroll_perturbation(
        shape, U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5
    )
    half = sample_hybrid_eggroll_perturbation(
        shape, U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5, wsp_weight=0.5
    )
    assert torch.equal(default.delta, half.delta)
    assert torch.equal(default.subspace_part, half.subspace_part)
    assert torch.equal(default.orthogonal_part, half.orthogonal_part)


def test_wsp_weight_shifts_energy_and_preserves_total_norm():
    shape, U_k = _hybrid_case()
    base = sample_hybrid_eggroll_perturbation(
        shape, U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5, wsp_weight=0.5
    )
    assert float(base.subspace_part.norm().item()) > 0.0
    assert float(base.orthogonal_part.norm().item()) > 0.0
    base_sub2 = float((base.subspace_part**2).sum().item())
    base_orth2 = float((base.orthogonal_part**2).sum().item())

    def weighted_total2(p, weight):
        # Parts are Frobenius-orthogonal, so the weighted total energy is
        # exactly 2w*||sub||^2 + 2(1-w)*||orth||^2 (expected-energy
        # conservation: sub_mult^2 + orth_mult^2 = 2.0).
        return float((p.delta**2).sum().item()) == pytest.approx(
            2.0 * weight * base_sub2 + 2.0 * (1.0 - weight) * base_orth2, rel=1e-3
        )

    # Early (explore): less WSP energy, more orthogonal novelty.
    explore = sample_hybrid_eggroll_perturbation(
        shape, U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5, wsp_weight=0.30
    )
    assert float(explore.subspace_part.norm().item()) == pytest.approx(
        math.sqrt(2.0 * 0.30) * float(base.subspace_part.norm().item()), rel=1e-5
    )
    assert float(explore.orthogonal_part.norm().item()) == pytest.approx(
        math.sqrt(2.0 * 0.70) * float(base.orthogonal_part.norm().item()), rel=1e-5
    )
    assert weighted_total2(explore, 0.30)

    # Late (exploit): more WSP energy, less orthogonal novelty.
    exploit = sample_hybrid_eggroll_perturbation(
        shape, U_k, rank=4, sigma_rel=0.12, base_norm=10.0, rng=5, wsp_weight=0.70
    )
    assert float(exploit.subspace_part.norm().item()) == pytest.approx(
        math.sqrt(2.0 * 0.70) * float(base.subspace_part.norm().item()), rel=1e-5
    )
    assert float(exploit.orthogonal_part.norm().item()) == pytest.approx(
        math.sqrt(2.0 * 0.30) * float(base.orthogonal_part.norm().item()), rel=1e-5
    )
    assert weighted_total2(exploit, 0.70)
    # Energy share really moved toward the WSP subspace.
    def share(p):
        return float((p.subspace_part**2).sum() / (p.delta**2).sum())
    assert share(exploit) > share(base) > share(explore)


def test_wsp_weight_validation_and_single_side_unchanged():
    shape, U_k = _hybrid_case()
    for bad in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            sample_hybrid_eggroll_perturbation(shape, U_k, rank=4, rng=5, wsp_weight=bad)
    # No subspace: multiplier stays 1.0, so the extreme weight changes nothing.
    plain = sample_hybrid_eggroll_perturbation(shape, None, rank=4, rng=5)
    extreme = sample_hybrid_eggroll_perturbation(shape, None, rank=4, rng=5, wsp_weight=0.9)
    assert torch.equal(plain.delta, extreme.delta)


def test_export_wsp_subspace_roundtrip(tmp_path):
    gen = torch.Generator().manual_seed(29)
    deltas = {
        "model.layers.6.self_attn.o_proj": torch.randn(32, 48, generator=gen),
        "model.layers.8.feed_forward.w2": torch.randn(32, 64, generator=gen),
    }
    out = tmp_path / "wsp_subspace.pt"
    payload = export_wsp_subspace(deltas, k=4, out_path=out)
    loaded = torch.load(out, weights_only=False)
    assert set(loaded["modules"]) == set(deltas)
    for name, entry in loaded["modules"].items():
        assert entry["U"].shape == (deltas[name].shape[0], 4)
        assert entry["Vh"].shape == (4, deltas[name].shape[1])
        assert entry["S"].shape == (4,)
        recon = entry["U"] @ torch.diag(entry["S"]) @ entry["Vh"]
        assert (recon - deltas[name]).norm().item() <= deltas[name].norm().item()
    assert payload["meta"]["top_k"] == 4


# --------------------------------------------------------------------------- #
# 6. Contrastive pairs: zero overlap with frozen evals
# --------------------------------------------------------------------------- #
def test_contrastive_pairs_no_leak_into_frozen_evals():
    paths = default_frozen_eval_paths(ROOT)
    existing = [p for p in paths if p.exists()]
    if not existing:
        pytest.skip("frozen eval files not present in this checkout")
    report = LeakChecker(paths).assert_clean(CONTRASTIVE_PAIRS)
    assert report["leaks"] == []
    assert len(report["checked_files"]) >= 1
    # Every axis has a balanced, non-empty pos/neg split.
    for axis, pairs in CONTRASTIVE_PAIRS.items():
        assert len(pairs["pos"]) == len(pairs["neg"]) >= 4, axis
        assert all(pairs["pos"][i] != pairs["neg"][i] for i in range(len(pairs["pos"])))


def test_leak_checker_detects_planted_leak(tmp_path):
    frozen = tmp_path / "eval_fake.jsonl"
    frozen.write_text(
        json.dumps({"turns": ["planted leak phrase unique to this file"]}) + "\n",
        encoding="utf-8",
    )
    checker = LeakChecker([frozen])
    leaks = checker.find_leaks({"x": {"pos": ["planted leak phrase unique to this file"]}})
    assert leaks == ["planted leak phrase unique to this file"]
