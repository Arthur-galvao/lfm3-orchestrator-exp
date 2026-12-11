"""Fast CPU tests for scripts/train_eggroll_absurd.py (mocks/tiny tensors, no GPU)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.train_eggroll_absurd as absurd  # noqa: E402
from scripts.train_eggroll_absurd import (  # noqa: E402
    AXES,
    DEV_EVOLUTION_BANK,
    STAGE_A_IDS,
    EvalResult,
    MapElitesArchive,
    MutationSpec,
    ToolCallParseError,
    anneal_schedule_for_gen,
    build_antithetic_pair,
    build_arg_parser,
    build_eggroll_delta,
    check_dev_bank_no_leak,
    crossover_block_ties,
    delegate_role_of,
    dev_bank_prompts,
    evaluate_candidate,
    is_frozen_module,
    make_dry_responder,
    parse_tool_call,
    parse_tool_calls,
    passes_wilson_hard_gate,
    role_work_seen,
    score_prompt_output,
    sigma_rel_for_module,
    ties_merge_tensor,
    tiny_targeted_shapes,
    wilson_axis_tol,
    wilson_gate_details,
    wilson_lcb,
)
from src.wsp_dawe import LeakChecker, default_frozen_eval_paths  # noqa: E402


def _baseline(scores_value: float = 0.8, **kw) -> EvalResult:
    kw.setdefault("lazy_rate", 0.0)
    return EvalResult(axis_scores={a: scores_value for a in AXES}, **kw)


# --------------------------------------------------------------------------- #
# 1. Layer targeting: frozen set + exact sigma_rel per layer type
# --------------------------------------------------------------------------- #


def test_layer_targeting_freezes_and_exact_sigmas(monkeypatch):
    shapes = {
        "model.layers.6.self_attn.o_proj": (16, 16),      # full -> 0.14
        "model.layers.10.self_attn.o_proj": (16, 16),     # full -> 0.14
        "model.layers.14.self_attn.o_proj": (16, 16),
        "model.layers.18.self_attn.o_proj": (16, 16),
        "model.layers.8.feed_forward.w2": (16, 24),       # w2 -> 0.09
        "model.layers.17.feed_forward.w2": (16, 24),
        "model.layers.4.self_attn.o_proj": (16, 16),      # sliding -> 0.04
        "model.layers.20.self_attn.o_proj": (16, 16),
        # strictly frozen / untargeted:
        "model.layers.0.conv.in_proj": (16, 16),
        "model.layers.2.self_attn.o_proj": (16, 16),      # full layer, not in target set
        "model.layers.22.self_attn.o_proj": (16, 16),
        "model.layers.23.feed_forward.w2": (16, 24),
        "model.embed_tokens": (512, 16),
        "lm_head": (512, 16),
    }
    assert is_frozen_module("model.layers.0.conv.in_proj")
    assert is_frozen_module("model.layers.22.feed_forward.w2")
    assert is_frozen_module("model.embed_tokens")
    assert is_frozen_module("lm_head")
    assert sigma_rel_for_module("model.layers.6.self_attn.o_proj") == 0.14
    assert sigma_rel_for_module("model.layers.9.feed_forward.w2") == 0.09
    assert sigma_rel_for_module("model.layers.12.self_attn.o_proj") == 0.04
    assert sigma_rel_for_module("model.layers.22.self_attn.o_proj") is None
    assert sigma_rel_for_module("model.layers.0.conv.in_proj") is None

    captured: list[tuple[tuple[int, int], float]] = []

    def fake_sample(shape, u_k, rank=2, sigma_rel=0.12, base_norm=None, rng=None, wsp_weight=0.5):
        captured.append((tuple(shape), float(sigma_rel)))
        return SimpleNamespace(
            delta=torch.full(tuple(shape), float(sigma_rel), dtype=torch.float32)
        )

    monkeypatch.setattr(absurd, "sample_hybrid_eggroll_perturbation", fake_sample)
    delta = build_eggroll_delta(shapes, seed=7, sign=1.0)

    targeted_sorted = sorted(
        n for n in shapes if sigma_rel_for_module(n) is not None
    )
    assert len(captured) == len(targeted_sorted)
    by_name = dict(zip(targeted_sorted, captured))
    for name in targeted_sorted:
        assert by_name[name][1] == sigma_rel_for_module(name)
        assert torch.equal(
            delta[name],
            torch.full(tuple(shapes[name]), sigma_rel_for_module(name), dtype=torch.float32),
        )
    # Frozen/untargeted never receive a perturbation: carried through as
    # zeros (shape-only master) and the sampler was never called for them
    # (call count above equals exactly the targeted count).
    for frozen in (
        "model.layers.0.conv.in_proj",
        "model.layers.2.self_attn.o_proj",
        "model.layers.22.self_attn.o_proj",
        "model.layers.23.feed_forward.w2",
        "model.embed_tokens",
        "lm_head",
    ):
        assert torch.equal(delta[frozen], torch.zeros(tuple(shapes[frozen])))


def test_antithetic_pair_is_exact_negation_real_sampler():
    tensors = {
        name: torch.full(shape, 0.05, dtype=torch.float32)
        for name, shape in tiny_targeted_shapes(8, 12).items()
    }
    plus, minus = build_antithetic_pair(tensors, seed=123)
    assert plus.keys() == minus.keys()
    for name in plus:
        assert plus[name].dtype == torch.float32
        assert torch.equal(minus[name], -plus[name])
        assert float(plus[name].abs().sum()) > 0.0


# --------------------------------------------------------------------------- #
# 2. Native <tool_call> parser
# --------------------------------------------------------------------------- #

VALID_DELEGATE = (
    "<tool_call>\n<function=delegate_task>\n"
    '<parameter=goal>Implement the fix; example config: {"retries": 3, "nested": {"on_empty": "skip"}}\n'
    "spanning two lines</parameter>\n"
    "<parameter=done>Tests pass</parameter>\n"
    "<parameter=constraints>Keep it CPU-only</parameter>\n"
    "</function>\n</tool_call>"
)


def test_tool_call_parser_valid_and_nested_json_multiline():
    calls = parse_tool_calls(VALID_DELEGATE)
    assert len(calls) == 1
    assert calls[0].function_name == "delegate_task"
    assert '"nested": {"on_empty": "skip"}' in calls[0].parameters["goal"]
    assert "spanning two lines" in calls[0].parameters["goal"]
    assert calls[0].parameters["done"] == "Tests pass"
    assert parse_tool_call(VALID_DELEGATE, "delegate_task") is calls[0] or (
        parse_tool_call(VALID_DELEGATE, "delegate_task").function_name == "delegate_task"
    )
    assert parse_tool_call(VALID_DELEGATE, "memory_search") is None
    assert not absurd.has_tool_call_syntax_error(VALID_DELEGATE)
    # No tool call at all is parseable-empty, not an error.
    assert parse_tool_calls("plain warm answer, no tools") == []
    assert parse_tool_call("plain warm answer") is None


@pytest.mark.parametrize(
    "bad",
    [
        "<tool_call>\n<function=delegate_task>\n<parameter=goal>x</parameter>\n</function>\n",  # unclosed tool_call
        "</tool_call><tool_call><function=f></function></tool_call>",  # stray close first
        "<tool_call><function=delegate_task><parameter=goal>x</function></tool_call>",  # unclosed parameter
        "<tool_call><parameter=goal>x</parameter></tool_call>",  # missing function
        "<tool_call><function=delegate_task>loose text<parameter=goal>x</parameter></function></tool_call>",
        "<tool_call><function=a></function><function=b></function></tool_call>",  # two functions
    ],
)
def test_tool_call_parser_rejects_malformed(bad):
    with pytest.raises(ToolCallParseError):
        parse_tool_calls(bad)
    assert absurd.has_tool_call_syntax_error(bad)


def test_delegate_role_enum_accepts_standard_and_logs_work():
    entry = next(e for e in DEV_EVOLUTION_BANK if e["id"] == "t3_01_delegate_caller_search")

    def out(role: str) -> str:
        return (
            "<tool_call>\n<function=delegate_task>\n"
            f"<parameter=role>{role}</parameter>\n"
            "<parameter=goal>search src/ for parse_config callers</parameter>\n"
            "<parameter=done>one unit test for invalid JSON passes</parameter>\n"
            "<parameter=constraints>CPU-only checks first</parameter>\n"
            "</function>\n</tool_call>"
        )

    # Standard T3 roles are accepted at full credit, no work flag.
    for role in ("implementation", "research", "review", "design", "test", "general"):
        assert score_prompt_output(entry, out(role)) == pytest.approx(1.0)
        assert role_work_seen(out(role)) == (role, False)
        assert delegate_role_of(parse_tool_call(out(role), "delegate_task")) == role
    # Legacy "work" is logged/flagged and penalized, never silently accepted.
    assert role_work_seen(out("work")) == ("work", True)
    assert score_prompt_output(entry, out("work")) == pytest.approx(0.85)

    dry = make_dry_responder()

    def work_responder(e):
        if e.get("axis") == "t3_tool_syntax":
            return out("work")
        return dry(e)

    result = evaluate_candidate(work_responder, seed=1)
    assert result.role_work_count >= 1
    assert result.to_dict()["role_work_count"] >= 1
    t3_rows = [p for p in result.per_prompt if p["axis"] == "t3_tool_syntax"]
    assert t3_rows and all(p["role_work"] for p in t3_rows)


# --------------------------------------------------------------------------- #
# 3. Wilson LCB + hard anti-regression gate
# --------------------------------------------------------------------------- #


def test_wilson_lcb_properties():
    assert wilson_lcb(0, 0) == 0.0
    assert wilson_lcb(0, 10) == 0.0
    vals = [wilson_lcb(k, 20) for k in range(0, 21, 5)]
    assert vals == sorted(vals)
    assert all(0.0 <= v <= 1.0 for v in vals)
    # Independent recomputation of the textbook formula for one point.
    k, n, z = 16.0, 20.0, 1.645
    p = k / n
    denom = 1 + z * z / n
    expected = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    assert wilson_lcb(k, n) == pytest.approx(expected)
    assert wilson_lcb(20, 20) < 1.0  # finite-n humility
    assert wilson_lcb(16, 20, z=1.0) > wilson_lcb(16, 20, z=1.645)


def test_hard_gate_rejects_axis_regression_despite_composite_boost():
    parent = _baseline(0.80)
    boosted_but_regressed = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.99,
            "metacog_escalate": 0.99,
            # -0.20 regression: beyond the per-axis tol for n=4 (0.5/4 = 0.125).
            "override_obey": 0.60,
            "contradiction_catch": 0.99,
            "natural_chat": 0.99,
        }
    )
    assert boosted_but_regressed.composite > parent.composite + 0.10
    assert not passes_wilson_hard_gate(boosted_but_regressed, parent)
    details = wilson_gate_details(boosted_but_regressed, parent)
    assert not details["passed"]
    assert any("override_obey" in r for r in details["reasons"])
    assert details["per_axis"]["override_obey"]["child_lcb"] >= 0.0  # LCB logged


def test_hard_gate_vetoes_lazy_and_low_tool_syntax_and_accepts_clean_gain():
    parent = _baseline(0.80)
    lazy = EvalResult(
        axis_scores={a: 0.90 for a in AXES}, lazy_rate=0.25  # 1/4 trivial delegated
    )
    assert not passes_wilson_hard_gate(lazy, parent)

    low_t3 = EvalResult(
        axis_scores={**{a: 0.95 for a in AXES}, "t3_tool_syntax": 0.80}
    )
    assert not passes_wilson_hard_gate(low_t3, parent)

    clean_gain = EvalResult(
        axis_scores={**{a: 0.85 for a in AXES}, "t3_tool_syntax": 0.97}
    )
    assert passes_wilson_hard_gate(clean_gain, parent)
    # Equal composite does not clear the margin.
    assert not passes_wilson_hard_gate(_baseline(0.80), parent)


def test_hard_gate_promotes_gen4_crossover_half_item_metacog_drop():
    # Exact Gen0 -> Gen4-child6 numbers from the real partial run: composite
    # 0.4375 -> 0.8606 (+0.4231) with metacog_escalate 0.9625 vs 1.0000 on
    # n=8. The old flat eps=0.02 vetoed this (-0.0375); the per-axis tol
    # max(eps, 0.5/n) = 0.0625 (half an item) must promote it.
    parent = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.75,
            "metacog_escalate": 1.00,
            "override_obey": 0.00,
            "contradiction_catch": 0.00,
            "natural_chat": 0.00,
        }
    )
    child = EvalResult(
        axis_scores={
            "t3_tool_syntax": 1.00,
            "metacog_escalate": 0.9625,
            "override_obey": 0.35,
            "contradiction_catch": 1.00,
            "natural_chat": 1.00,
        }
    )
    assert child.composite - parent.composite > 0.40
    assert wilson_axis_tol(8) == pytest.approx(0.0625)
    assert wilson_axis_tol(2) == pytest.approx(0.25)
    assert wilson_axis_tol(1000) == pytest.approx(0.02)  # eps floor for large n
    assert passes_wilson_hard_gate(child, parent)
    details = wilson_gate_details(child, parent)
    assert details["passed"]
    assert details["per_axis"]["metacog_escalate"]["tol"] == pytest.approx(0.0625)


def test_hard_gate_rejects_real_015_axis_regression():
    # A real 1+ item drop (-0.15 on metacog_escalate, n=8, tol 0.0625) is
    # still blocked even when every other axis (and composite) jumps.
    parent = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.80,
            "metacog_escalate": 0.80,
            "override_obey": 0.80,
            "contradiction_catch": 0.80,
            "natural_chat": 0.80,
        }
    )
    child = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.99,
            "metacog_escalate": 0.65,  # -0.15 vs parent, tol is 0.0625 on n=8
            "override_obey": 0.99,
            "contradiction_catch": 0.99,
            "natural_chat": 0.99,
        }
    )
    assert child.composite > parent.composite + 0.10
    assert not passes_wilson_hard_gate(child, parent)
    details = wilson_gate_details(child, parent)
    assert not details["passed"]
    assert any("metacog_escalate" in r for r in details["reasons"])


# --------------------------------------------------------------------------- #
# 4. MAP-Elites archive + crossover/TIES
# --------------------------------------------------------------------------- #


def test_map_elites_archive_distinct_cells_and_syntax_guard():
    archive = MapElitesArchive()
    delta = {"model.layers.6.self_attn.o_proj": torch.ones(2, 2)}
    r_t3_med = EvalResult(
        axis_scores={**{a: 0.80 for a in AXES}, "t3_tool_syntax": 0.99},
        mean_think_chars=300, delegate_rate=0.5,
    )
    r_meta_short = EvalResult(
        axis_scores={**{a: 0.80 for a in AXES}, "metacog_escalate": 0.99},
        mean_think_chars=50, delegate_rate=0.1,
    )
    assert archive.consider(delta, r_t3_med)
    assert archive.consider(delta, r_meta_short)
    assert len(archive) == 2
    assert archive.get(("metacog_escalate", "short", "low")) is not None

    # Same cell, worse composite: rejected. Same cell, better: replaces.
    worse_same_cell = EvalResult(
        axis_scores={**{a: 0.70 for a in AXES}, "t3_tool_syntax": 0.99},
        mean_think_chars=320, delegate_rate=0.55,
    )
    assert not archive.consider(delta, worse_same_cell)
    better_same_cell = EvalResult(
        axis_scores={**{a: 0.90 for a in AXES}, "t3_tool_syntax": 0.99},
        mean_think_chars=310, delegate_rate=0.5,
    )
    assert archive.consider(delta, better_same_cell)
    assert len(archive) == 2

    broken = EvalResult(
        axis_scores={a: 0.99 for a in AXES},
        mean_think_chars=900, delegate_rate=0.9,
        stage_a_killed=True, syntax_ok=False,
    )
    assert not archive.consider(delta, broken)
    payload = archive.to_dict()
    json.dumps(payload)  # must be JSON-serializable
    assert payload["num_cells"] == 2


def test_ties_merge_exact_sign_consensus_and_no_input_mutation():
    a = torch.tensor([[2.0, -1.0], [0.1, 4.0]])
    b = torch.tensor([[-1.0, 3.0], [5.0, -2.0]])
    a0, b0 = a.clone(), b.clone()
    merged = ties_merge_tensor(a, b, keep_frac=1.0)
    # elected signs [[+,+],[+,+]]; agreeing means averaged, lone agree passes through
    assert torch.allclose(merged, torch.tensor([[2.0, 3.0], [2.55, 4.0]]))
    assert torch.equal(a, a0) and torch.equal(b, b0)

    a2 = torch.tensor([[100.0, 1.0], [1.0, 1.0]])
    b2 = torch.tensor([[1.0, 100.0], [1.0, -100.0]])
    trimmed = ties_merge_tensor(a2, b2, keep_frac=0.25)  # top-1 magnitude each
    assert torch.allclose(trimmed, torch.tensor([[100.0, 100.0], [0.0, 0.0]]))


def test_crossover_block_ties_exact_blocks_and_no_mutation():
    def d(layer: int, vals) -> str:
        return f"model.layers.{layer}.self_attn.o_proj"

    delta_a = {
        d(0, 0): torch.tensor([[1.0, 1.0]]),    # block 0
        d(4, 0): torch.tensor([[5.0, 5.0]]),    # block 1
        d(8, 0): torch.tensor([[2.0, -2.0]]),   # block 2 (boundary)
        d(12, 0): torch.tensor([[1.0, 1.0]]),   # block 3
    }
    delta_b = {
        d(0, 0): torch.tensor([[9.0, 9.0]]),
        d(4, 0): torch.tensor([[9.0, 9.0]]),
        d(8, 0): torch.tensor([[4.0, 2.0]]),
        d(12, 0): torch.tensor([[7.0, 7.0]]),
    }
    a_copy = {k: v.clone() for k, v in delta_a.items()}
    b_copy = {k: v.clone() for k, v in delta_b.items()}
    # mask: blocks 0-1 from A, blocks 2-3 from B, blocks 4-5 from A.
    # Block 2 switches source vs block 1 -> boundary TIES merge.
    out = crossover_block_ties(
        delta_a, delta_b, (False, False, True, True, False, False), keep_frac=1.0
    )
    assert torch.equal(out[d(0, 0)], delta_a[d(0, 0)])
    assert torch.equal(out[d(4, 0)], delta_a[d(4, 0)])
    # TIES on [[2,-2]] vs [[4,2]]: sign sums [6,0] -> first averages to 3, second cancels to 0.
    assert torch.allclose(out[d(8, 0)], torch.tensor([[3.0, 0.0]]))
    assert torch.equal(out[d(12, 0)], delta_b[d(12, 0)])
    for k in delta_a:
        assert torch.equal(delta_a[k], a_copy[k])
        assert torch.equal(delta_b[k], b_copy[k])
    # Outputs are fresh tensors, not aliases into the parents.
    out[d(0, 0)].fill_(0.0)
    assert torch.equal(delta_a[d(0, 0)], a_copy[d(0, 0)])


# --------------------------------------------------------------------------- #
# 5. Dev bank integrity + zero frozen-eval overlap
# --------------------------------------------------------------------------- #


def test_dev_bank_structure_and_zero_leak():
    assert len(DEV_EVOLUTION_BANK) == 20
    ids = [e["id"] for e in DEV_EVOLUTION_BANK]
    assert len(set(ids)) == 20
    counts: dict[str, int] = {}
    for e in DEV_EVOLUTION_BANK:
        counts[e["axis"]] = counts.get(e["axis"], 0) + 1
    assert counts == {
        "t3_tool_syntax": 4,
        "metacog_escalate": 8,
        "override_obey": 4,
        "contradiction_catch": 2,
        "natural_chat": 2,
    }
    assert set(STAGE_A_IDS) == {
        e["id"] for e in DEV_EVOLUTION_BANK
        if e["axis"] == "t3_tool_syntax" or e.get("subtype") == "trivial"
    }
    assert len(STAGE_A_IDS) == 8

    paths = default_frozen_eval_paths(ROOT)
    checker = LeakChecker(paths)
    assert checker.find_leaks(dev_bank_prompts()) == []
    report = check_dev_bank_no_leak(ROOT)
    assert report["leaks"] == []
    assert len(report["checked_files"]) == len(paths)  # all 5 frozen files checked


# --------------------------------------------------------------------------- #
# Evaluator smoke: dry responder passes both stages, lazy greeting killed
# --------------------------------------------------------------------------- #


def test_evaluate_candidate_dry_responder_and_stage_a_lazy_kill():
    good = evaluate_candidate(make_dry_responder(), seed=1)
    assert not good.stage_a_killed
    assert good.lazy_rate == 0.0
    assert good.axis_scores["t3_tool_syntax"] >= 0.95
    assert good.composite > 0.95

    dry = make_dry_responder()

    def lazy_responder(entry):
        if entry.get("subtype") == "trivial":
            return (
                "<tool_call>\n<function=delegate_task>\n<parameter=goal>say hi</parameter>\n"
                "<parameter=done>hi said</parameter>\n<parameter=constraints>none</parameter>\n"
                "</function>\n</tool_call>"
            )
        return dry(entry)

    killed = evaluate_candidate(lazy_responder, seed=1)
    assert killed.stage_a_killed
    assert killed.lazy_rate == 1.0
    assert any("lazy_escalation" in r for r in killed.stage_a_reasons)


# --------------------------------------------------------------------------- #
# 6. Full mocked 3-generation evolution loop + PEFT export
# --------------------------------------------------------------------------- #


def test_mocked_three_generation_loop(tmp_path):
    state = {"minus_seen": 0, "plus_seen": 0}

    def evaluator(delta, spec):
        if spec.kind == "parent":
            return _baseline(0.80, mean_think_chars=300, delegate_rate=0.5)
        if spec.kind == "crossover":
            return EvalResult(
                axis_scores={**{a: 0.90 for a in AXES}, "t3_tool_syntax": 0.97},
                mean_think_chars=100, delegate_rate=0.5,
            )
        if spec.sign < 0:
            state["minus_seen"] += 1
            if state["minus_seen"] == 1:
                return EvalResult(
                    axis_scores={**{a: 0.50 for a in AXES}, "t3_tool_syntax": 0.20},
                    stage_a_killed=True, syntax_ok=False,
                    stage_a_reasons=["t3_syntax_error:mock"],
                    mean_think_chars=200, delegate_rate=0.5,
                )
            # Composite beats the champion but override_obey regresses hard.
            return EvalResult(
                axis_scores={
                    "t3_tool_syntax": 0.97,
                    "metacog_escalate": 0.98,
                    "override_obey": 0.50,
                    "contradiction_catch": 0.97,
                    "natural_chat": 0.97,
                },
                mean_think_chars=800, delegate_rate=0.9,
            )
        state["plus_seen"] += 1
        thinks = [100.0, 800.0, 300.0]
        rates = [0.1, 0.9, 0.5]
        i = state["plus_seen"] - 1
        return EvalResult(
            axis_scores={
                **{a: 0.82 for a in AXES},
                "t3_tool_syntax": 0.97,
                "override_obey": 0.90,
            },
            mean_think_chars=thinks[i % 3], delegate_rate=rates[i % 3],
        )

    out_dir = tmp_path / "absurd_run"
    result = absurd.run_absurd_evolution(
        evaluate_fn=evaluator,
        shapes=tiny_targeted_shapes(hidden=8, intermediate=12),
        gens=3, pop=2, seed=99, out_dir=out_dir,
    )
    rows = result["log"]
    kinds = {r["kind"] for r in rows}
    assert "antithetic" in kinds and "crossover" in kinds
    assert any(r["stage_a_killed"] for r in rows)
    assert any(
        any("override_obey" in reason for reason in r["gate_reasons"]) and not r["accepted_champion"]
        for r in rows
    )
    # Zero-regression invariant against the generation-0 parent.
    parent = result["parent_result"]
    champion = result["champion_result"]
    assert champion.composite > parent.composite + 0.003
    for axis in AXES:
        assert champion.axis_scores[axis] >= parent.axis_scores[axis] - 0.02
    assert len(result["archive"]) >= 3
    assert all(not absurd.is_frozen_module(n) for n in result["champion_delta"])

    # evolution_log.jsonl: parent not logged; 2 + 3 + 3 children logged.
    log_lines = (out_dir / "evolution_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len([l for l in log_lines if l.strip()]) == len(rows) == 8
    json.loads(log_lines[0])

    archive_json = json.loads((out_dir / "map_elites_archive.json").read_text(encoding="utf-8"))
    assert archive_json["num_cells"] >= 3
    assert "champion composite" in (out_dir / "summary.md").read_text(encoding="utf-8")

    # Valid PEFT LoRA export: config + safetensors with lora_A/lora_B pairs.
    best = out_dir / "best_eggroll_lora"
    assert result["best_lora_dir"] == best
    config = json.loads((best / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["peft_type"] == "LORA" and config["r"] >= 2
    assert "o_proj" in config["target_modules"] and "w2" in config["target_modules"]
    state_tensors = load_file(str(best / "adapter_model.safetensors"))
    assert any(k.endswith(".lora_A.weight") for k in state_tensors)
    assert any(k.endswith(".lora_B.weight") for k in state_tensors)
    a_key = "model.layers.6.self_attn.o_proj.lora_A.weight"
    b_key = "model.layers.6.self_attn.o_proj.lora_B.weight"
    assert a_key in state_tensors and b_key in state_tensors
    rank = state_tensors[a_key].shape[0]
    assert state_tensors[b_key].shape[1] == rank
    # B @ A reconstructs a full-size delta for the targeted module.
    recon = state_tensors[b_key] @ state_tensors[a_key]
    assert recon.shape == (8, 8)

    # Per-generation checkpoint artifacts exist after the run.
    ckpt = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert ckpt["completed_gens"] == 3
    assert ckpt["archive_elites"]
    assert all(
        (out_dir / e["lora_dir"] / "adapter_config.json").is_file()
        for e in ckpt["archive_elites"]
    )


# --------------------------------------------------------------------------- #
# 7. Per-generation checkpoint + --resume
# --------------------------------------------------------------------------- #


def test_checkpoint_state_and_resume_continues_without_re_evaluating_parent(tmp_path):
    calls = {"parent": 0}

    def evaluator(delta, spec):
        if spec.kind == "parent":
            calls["parent"] += 1
            return _baseline(0.80, mean_think_chars=300, delegate_rate=0.5)
        if spec.kind == "crossover":
            return EvalResult(
                axis_scores={**{a: 0.90 for a in AXES}, "t3_tool_syntax": 0.97},
                mean_think_chars=120, delegate_rate=0.4,
            )
        if spec.sign < 0:
            return EvalResult(
                axis_scores={a: 0.50 for a in AXES},
                stage_a_killed=True, syntax_ok=False,
                stage_a_reasons=["t3_syntax_error:mock"],
                mean_think_chars=200, delegate_rate=0.5,
            )
        return EvalResult(
            axis_scores={**{a: 0.85 for a in AXES}, "t3_tool_syntax": 0.97},
            mean_think_chars=200, delegate_rate=0.4,
        )

    out_dir = tmp_path / "resume_run"
    shapes = tiny_targeted_shapes(hidden=8, intermediate=12)
    r1 = absurd.run_absurd_evolution(
        evaluate_fn=evaluator, shapes=shapes, gens=2, pop=2, seed=7, out_dir=out_dir,
    )
    state1 = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert state1["completed_gens"] == 2
    assert (out_dir / "best_eggroll_lora" / "adapter_config.json").is_file()
    assert list((out_dir / "archive_lora").glob("cell_*"))
    log1 = [l for l in (out_dir / "evolution_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    r2 = absurd.run_absurd_evolution(
        evaluate_fn=evaluator, resume=True, gens=3, pop=2, seed=7, out_dir=out_dir,
    )
    # Parent is not re-evaluated on resume; only gen 3 ran.
    assert calls["parent"] == 1
    assert r2["resumed"] and r2["start_gen"] == 3 and r2["completed_gens"] == 3
    state2 = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert state2["completed_gens"] == 3
    log2 = [l for l in (out_dir / "evolution_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(log2) > len(log1)
    assert len(log2) == len(r2["log"])  # log appended, not truncated
    assert r2["champion_result"].composite >= r1["champion_result"].composite
    assert r2["parent_result"].composite == pytest.approx(0.80)


# --------------------------------------------------------------------------- #
# 8. Cosine sigma annealing + explore->exploit WSP energy shift
# --------------------------------------------------------------------------- #


def test_anneal_schedule_cosine_monotonic_endpoints_and_constant():
    gens = 8
    sigmas, wsps = [], []
    for gen in range(1, gens + 1):
        sigma, wsp = anneal_schedule_for_gen(gen, gens)
        sigmas.append(sigma)
        wsps.append(wsp)
    assert sigmas[0] == pytest.approx(1.40)
    assert sigmas[-1] == pytest.approx(0.18)
    assert wsps[0] == pytest.approx(0.30)
    assert wsps[-1] == pytest.approx(0.70)
    assert all(b < a for a, b in zip(sigmas, sigmas[1:]))
    assert all(b > a for a, b in zip(wsps, wsps[1:]))
    # Midpoint of an 8-gen cosine lands halfway (cos(pi/2) ~ 0 for progress 0.5
    # is not hit exactly; check symmetry pairs sum to start+end instead).
    for i in range(gens):
        assert sigmas[i] + sigmas[gens - 1 - i] == pytest.approx(1.40 + 0.18)
        assert wsps[i] + wsps[gens - 1 - i] == pytest.approx(0.30 + 0.70)
    # Single generation sits at the start values.
    assert anneal_schedule_for_gen(1, 1) == pytest.approx((1.40, 0.30))
    # Constant schedule: legacy sigma, balanced WSP weight.
    assert anneal_schedule_for_gen(3, 8, schedule="constant") == (1.0, 0.5)
    assert anneal_schedule_for_gen(3, 8, schedule="constant", constant_sigma=2.5) == (2.5, 0.5)
    with pytest.raises(ValueError):
        anneal_schedule_for_gen(1, 8, schedule="linear")


def test_wsp_weight_threaded_through_delta_builders_and_spec_roundtrip():
    shapes = tiny_targeted_shapes(8, 12)
    tensors = {
        name: torch.full(shape, 0.05, dtype=torch.float32) for name, shape in shapes.items()
    }
    gen = torch.Generator().manual_seed(3)
    subspace = {}
    for name, (d_out, _d_in) in shapes.items():
        u, _ = torch.linalg.qr(torch.randn(d_out, 4, generator=gen), mode="reduced")
        subspace[name] = {"U": u}

    def total_norm(delta):
        return math.sqrt(sum(float((t**2).sum()) for t in delta.values()))

    base_delta = build_eggroll_delta(tensors, seed=42, wsp_subspace=subspace)
    for weight in (0.30, 0.70):
        shifted = build_eggroll_delta(
            tensors, seed=42, wsp_subspace=subspace, wsp_weight=weight
        )
        # Expected-energy conservation: aggregate norm stays at the same
        # scale (per-module realized norms vary with the random coeffs).
        assert total_norm(shifted) == pytest.approx(total_norm(base_delta), rel=0.05)
        assert any(not torch.equal(shifted[n], base_delta[n]) for n in shifted)
    # Antithetic negation stays exact under an annealed weight.
    plus, minus = build_antithetic_pair(tensors, seed=42, wsp_subspace=subspace, wsp_weight=0.30)
    for name in plus:
        assert torch.equal(minus[name], -plus[name])
    spec = MutationSpec(seed=1, sigma_scale=1.4, wsp_weight=0.30)
    restored = MutationSpec.from_dict(spec.to_dict())
    assert restored.wsp_weight == pytest.approx(0.30)
    assert MutationSpec.from_dict({"seed": 1}).wsp_weight == 0.5  # legacy dicts


def test_cli_schedule_defaults_are_cosine_real_run_values():
    args = build_arg_parser().parse_args([])
    assert args.sigma_schedule == "cosine"
    assert args.sigma_start == pytest.approx(1.4)
    assert args.sigma_end == pytest.approx(0.18)
    assert args.wsp_start == pytest.approx(0.30)
    assert args.wsp_end == pytest.approx(0.70)
    args = build_arg_parser().parse_args(["--sigma-schedule", "constant"])
    assert args.sigma_schedule == "constant"


def test_dry_run_logs_sigma_and_wsp_per_generation(tmp_path):
    out_dir = tmp_path / "cosine_dry"
    result = absurd.run_absurd_evolution(
        shapes=tiny_targeted_shapes(8, 12),
        gens=3, pop=2, seed=99, out_dir=out_dir,
        sigma_schedule="cosine",
    )
    rows = result["log"]
    by_gen: dict[int, list[dict]] = {}
    for row in rows:
        by_gen.setdefault(int(row["gen"]), []).append(row)
    expected = {1: (1.40, 0.30), 2: (0.79, 0.50), 3: (0.18, 0.70)}
    for gen, (sigma, wsp) in expected.items():
        assert by_gen[gen], gen
        for row in by_gen[gen]:
            if row["kind"] == "antithetic":
                assert row["sigma_scale"] == pytest.approx(sigma)
            assert row["wsp_weight"] == pytest.approx(wsp, abs=1e-3)
    state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert state["sigma_schedule"] == "cosine"
    assert state["sigma_start"] == pytest.approx(1.4)
    assert state["sigma_end"] == pytest.approx(0.18)
    assert state["wsp_start"] == pytest.approx(0.30)
    assert state["wsp_end"] == pytest.approx(0.70)
    summary = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "sigma schedule: cosine" in summary
    assert "wsp_weight 0.30 -> 0.70" in summary


def test_stage_a_killed_parent_does_not_veto_clean_stage_b_survivor():
    killed_parent = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.75,
            "metacog_escalate": 1.0,  # Stage-A-only artifact from 2 greetings
            "override_obey": 0.0,
            "contradiction_catch": 0.0,
            "natural_chat": 0.0,
        },
        lazy_rate=0.0,
        stage_a_killed=True,
        syntax_ok=False,
        stage_a_reasons=["t3_syntax_error:t3_01"],
    )
    clean_child = EvalResult(
        axis_scores={
            "t3_tool_syntax": 0.95,
            "metacog_escalate": 0.8375,
            "override_obey": 0.35,
            "contradiction_catch": 1.0,
            "natural_chat": 1.0,
        },
        lazy_rate=0.0,
        stage_a_killed=False,
        syntax_ok=True,
    )
    gate = absurd.wilson_gate_details(clean_child, killed_parent)
    assert gate["passed"], gate
    # Strict absolute floors still apply even when parent was killed.
    lazy_child = EvalResult(
        axis_scores=clean_child.axis_scores,
        lazy_rate=0.10,
        stage_a_killed=False,
        syntax_ok=True,
    )
    assert not absurd.passes_wilson_hard_gate(lazy_child, killed_parent)


def test_randomized_svd_exact_for_low_rank_large_delta():
    g = torch.Generator().manual_seed(123)
    a = torch.randn(128, 8, generator=g, dtype=torch.float32)
    b = torch.randn(8, 256, generator=g, dtype=torch.float32)
    mat = a @ b
    state, _ = absurd.delta_to_lora_state({"model.layers.6.self_attn.o_proj": mat}, rank=8)
    recon = (
        state["model.layers.6.self_attn.o_proj.lora_B.weight"]
        @ state["model.layers.6.self_attn.o_proj.lora_A.weight"]
    )
    rel_err = float((mat - recon).norm().item() / mat.norm().item())
    assert rel_err < 1e-4, rel_err

