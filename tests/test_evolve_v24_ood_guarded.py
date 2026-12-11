"""CPU-only tests for scripts/evolve_v24_ood_guarded.py (no GPU/server)."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evolve_v24_ood_guarded import (  # noqa: E402
    SMOKE_PROMPT_TEXTS,
    build_banks,
    build_es_step,
    find_bank_leaks,
    main,
    passes_train_gate,
    passes_val_gate,
    rank_centered_weights,
    run_ood_guarded_evolution,
    should_promote,
)
from scripts.train_eggroll_absurd import tiny_targeted_shapes  # noqa: E402


def test_banks_disjoint_sizes_and_stratification():
    train_bank, val_bank = build_banks()
    assert len(train_bank) == 48
    assert len(val_bank) == 24
    train_fams = collections.Counter(r["family"] for r in train_bank)
    val_fams = collections.Counter(r["family"] for r in val_bank)
    assert set(train_fams.values()) == {8} and len(train_fams) == 6
    assert set(val_fams.values()) == {4} and len(val_fams) == 6
    assert not ({r["id"] for r in train_bank} & {r["id"] for r in val_bank})
    assert not ({r["family"] for r in train_bank} & {r["family"] for r in val_bank})
    assert find_bank_leaks(train_bank, val_bank) == []


def test_banks_zero_leak_into_smoke_and_deterministic():
    train_bank, val_bank = build_banks()
    bank_blob = "\n".join(
        str(m.get("content", ""))
        for r in train_bank + val_bank
        for m in (r.get("messages") or [])
    )
    for smoke in SMOKE_PROMPT_TEXTS:
        assert smoke not in bank_blob
    # Deterministic sampling: same seed -> identical banks.
    train2, val2 = build_banks()
    assert [r["id"] for r in train2] == [r["id"] for r in train_bank]
    assert [r["id"] for r in val2] == [r["id"] for r in val_bank]


def test_antithetic_rank_weighted_es_step():
    e = torch.tensor([[1.0, 2.0]])
    f = torch.tensor([[3.0, -1.0]])
    perts = [{"m": e}, {"m": -e}, {"m": f}, {"m": -f}]
    scores = [0.9, 0.1, 0.6, 0.4]
    weights = rank_centered_weights(scores)
    assert weights == pytest.approx([0.5, -0.5, 1 / 6, -1 / 6])
    assert sum(weights) == pytest.approx(0.0)
    # step = lr * (0.5*E - 0.5*(-E) + (1/6)*F - (1/6)*(-F)) = lr * (E + F/3)
    step = build_es_step(perts, scores, lr=2.0)
    expected = 2.0 * (e + f / 3.0)
    assert torch.allclose(step["m"], expected, atol=1e-6)


def _metrics(score, role_work=0, xml=1.0, lazy=0.0):
    return {"score": score, "fitness": score, "role_work_count": role_work,
            "xml_valid": xml, "lazy_rate": lazy, "n": 48}


def test_strict_unseen_val_gate_rejects_train_gains():
    champion_train, champion_val = _metrics(0.80), _metrics(0.75)
    cand_train, cand_val = _metrics(0.95), _metrics(0.60)
    # Improves train (0.95 > 0.80) but regresses unseen val (0.60 < 0.75).
    assert passes_train_gate(cand_train, champion_train)
    assert not passes_val_gate(cand_val, champion_val)
    assert not should_promote(cand_train, champion_train, cand_val, champion_val)


def test_val_gate_margin_and_hard_flags():
    champion_val = _metrics(0.75)
    assert not passes_val_gate(_metrics(0.751), champion_val)  # < +0.002 margin
    assert passes_val_gate(_metrics(0.753), champion_val)
    assert not passes_val_gate(_metrics(0.90, role_work=1), champion_val)
    assert not passes_val_gate(_metrics(0.90, xml=0.90), champion_val)
    # Train gate hard flags independently block val evaluation.
    assert not passes_train_gate(_metrics(0.99, role_work=1), _metrics(0.80))
    assert not passes_train_gate(_metrics(0.99, xml=0.97), _metrics(0.80))
    assert not passes_train_gate(_metrics(0.99, lazy=0.10), _metrics(0.80))
    assert not passes_train_gate(_metrics(0.80), _metrics(0.80))  # must beat strictly


def _scripted_evaluate_factory():
    def evaluate(delta, bank_name, bank):
        if bank_name == "smoke_alarm":
            return {"smoke_pass": 6, "smoke_total": 6, "score": 1.0,
                    "role_work_count": 0, "xml_valid": 1.0, "lazy_rate": 0.0}
        norm = float(sum(float(t.abs().sum()) for t in delta.values()))
        if norm <= 0.0:  # initial champion (zero delta)
            score = 0.80 if bank_name == "train_bank" else 0.75
        else:  # every candidate: train up, unseen val down
            score = 0.95 if bank_name == "train_bank" else 0.60
        return {"score": score, "fitness": score, "role_work_count": 0,
                "xml_valid": 1.0, "lazy_rate": 0.0, "n": len(bank)}
    return evaluate


def test_early_stopping_after_exactly_two_unpromoted_gens(tmp_path):
    train_bank, val_bank = build_banks()
    out = tmp_path / "guarded"
    result = run_ood_guarded_evolution(
        shapes=tiny_targeted_shapes(), gens=6, pop=6, out_dir=out,
        train_bank=train_bank, val_bank=val_bank,
        evaluate_fn=_scripted_evaluate_factory(), dry_run=True,
    )
    assert result["completed_gens"] == 2
    assert result["early_stopped"] is True
    assert result["promotions"] == 0
    assert result["champion_val"]["score"] == 0.75
    rows = [json.loads(line) for line in (out / "evolution_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    # Cosine anneal starts at the guarded defaults.
    assert rows[0]["sigma_scale"] == pytest.approx(0.30)
    assert rows[0]["wsp_weight"] == pytest.approx(0.40)
    assert not (out / "_tmp_loras").exists()
    assert (out / "best_eggroll_lora" / "adapter_model.safetensors").is_file()


def test_dry_run_end_to_end(tmp_path):
    out = tmp_path / "eggroll_dry"
    rc = main(["--dry-run", "--gens", "3", "--pop", "6", "--out-dir", str(out)])
    assert rc == 0
    assert (out / "best_eggroll_lora" / "adapter_model.safetensors").is_file()
    assert (out / "best_eggroll_lora" / "adapter_config.json").is_file()
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["n_train"] == 48 and state["n_val"] == 24
    assert (out / "summary.md").is_file()
    assert (out / "evolution_log.jsonl").is_file()
    assert not (out / "_tmp_loras").exists()
