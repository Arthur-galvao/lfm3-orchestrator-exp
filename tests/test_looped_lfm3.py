"""CPU tests for the 32-layer unrolled looped LFM3 (tiny synthetic 24-layer config).

Runs on the native transformers Lfm3 and, when the LFM3-1.7B snapshot is cached, on its remote code
(the implementation the training scripts actually load with trust_remote_code=True).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.looped_lfm3 import (  # noqa: E402
    PASS2_LAYERS,
    build_unrolled_looped_config,
    build_unrolled_looped_model,
    fold_and_save_unrolled_hf,
    get_peft_loop_model,
    load_loop_gates,
    loop_gates,
    save_loop_gates,
    unrolled_source_index,
)

TARGETS = ["w1", "w2", "w3", "in_proj", "o_proj", "q_proj", "k_proj", "v_proj", "out_proj", "gate_proj"]
TINY = dict(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    sliding_window=4,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def _classes(flavor: str):
    if flavor == "native":
        from transformers import Lfm3Config, Lfm3ForCausalLM

        return Lfm3Config, Lfm3ForCausalLM
    from huggingface_hub import try_to_load_from_cache
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cached = try_to_load_from_cache("LiquidAI/LFM3-1.7B", "modeling_lfm3.py")
    if not isinstance(cached, str):
        pytest.skip("LFM3-1.7B remote code not cached")
    snapshot = str(Path(cached).parent)
    return (
        get_class_from_dynamic_module("configuration_lfm3.Lfm3Config", snapshot),
        get_class_from_dynamic_module("modeling_lfm3.Lfm3ForCausalLM", snapshot),
    )


@pytest.fixture(params=["native", "remote"])
def base(request):
    config_cls, model_cls = _classes(request.param)
    torch.manual_seed(0)
    return model_cls(config_cls(**TINY)).eval()


def _ids(length: int = 17, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, 256, (2, length), generator=torch.Generator().manual_seed(seed))


def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def _lora():
    from peft import LoraConfig

    return LoraConfig(r=4, lora_alpha=8, bias="none", task_type="CAUSAL_LM", target_modules=list(TARGETS))


def _randomize(peft_model) -> None:
    """Distinct non-zero adapters and gates everywhere, so every merge/fold path matters."""
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
        for offset, gate in enumerate(loop_gates(peft_model).values()):
            gate.fill_(0.15 * (offset + 1) * (-1) ** offset)


def test_config_layout(base):
    config = build_unrolled_looped_config(base.config)
    types = list(base.config.layer_types)
    assert config.num_hidden_layers == 32
    assert config.layer_types == types[:18] + types[10:18] + types[18:]
    assert [config.layer_types[i] for i in range(32)] == [types[unrolled_source_index(i)] for i in range(32)]
    assert base.config.num_hidden_layers == 24 and len(base.config.layer_types) == 24


def test_structure_and_tying(base):
    model = build_unrolled_looped_model(base)
    untied = build_unrolled_looped_model(base, tie_loop_base_weights=False)
    for idx, layer in enumerate(model.model.layers):
        assert {m.layer_idx for m in layer.modules() if hasattr(m, "layer_idx")} == {idx}
    for idx in PASS2_LAYERS:
        first, second = model.model.layers[idx - 8], model.model.layers[idx]
        assert first is not second and first.feed_forward.w2 is not second.feed_forward.w2
        assert first.feed_forward.w2.weight is second.feed_forward.w2.weight
        assert untied.model.layers[idx - 8].feed_forward.w2.weight is not untied.model.layers[idx].feed_forward.w2.weight
    # Independent from the base unless share_with_base is requested.
    assert len(base.model.layers) == 24
    assert base.model.layers[23].feed_forward.w2.weight is not model.model.layers[31].feed_forward.w2.weight
    shared = build_unrolled_looped_model(base, share_with_base=True)
    assert base.model.layers[23].feed_forward.w2.weight is shared.model.layers[31].feed_forward.w2.weight
    assert base.model.layers[23].conv.layer_idx == 23 and shared.model.layers[31].conv.layer_idx == 31


@pytest.mark.parametrize("init_gate,tolerance", [(0.0, 1e-4), (1e-3, 2e-2)])
def test_step0_identity(base, init_gate, tolerance):
    ids = _ids()
    model = build_unrolled_looped_model(base, init_gate=init_gate).eval()
    assert _max_diff(_logits(model, ids), _logits(base, ids)) < tolerance


def test_pass2_is_live_and_deepcopy_safe(base):
    ids = _ids()
    model = build_unrolled_looped_model(base).eval()
    clone = copy.deepcopy(model)
    with torch.no_grad():
        for gate in loop_gates(clone).values():
            gate.fill_(0.5)
    assert _max_diff(_logits(clone, ids), _logits(base, ids)) > 1e-2
    assert _max_diff(_logits(model, ids), _logits(base, ids)) < 1e-4


def test_cached_decode_uses_separate_pass_states(base):
    ids = _ids(length=15)
    model = build_unrolled_looped_model(base, init_gate=0.5).eval()
    full = _logits(model, ids)
    with torch.no_grad():
        out = model(input_ids=ids[:, :13], use_cache=True)
        assert _max_diff(out.logits, full[:, :13]) < 1e-4
        cache = getattr(out, "past_key_values", None) or out.cache
        for step in (13, 14):
            # Explicit position_ids: the remote code on transformers 5.25 derives them from a conv layer's
            # counter, which stalls after one decode step (same bug in the stock 24-layer model).
            position_ids = torch.full((ids.shape[0], 1), step)
            out = model(
                input_ids=ids[:, step : step + 1], position_ids=position_ids, past_key_values=cache, use_cache=True
            )
            assert _max_diff(out.logits[:, -1], full[:, step]) < 1e-4
    assert len(cache.layers) == 32
    # attention 10 vs 18 (full), 12 vs 20 (sliding); conv 11 vs 19
    for first, second in ((10, 18), (12, 20)):
        assert cache.layers[first].keys is not cache.layers[second].keys
        assert _max_diff(cache.layers[first].keys, cache.layers[second].keys) > 0
    a, b = cache.layers[11].conv_states, cache.layers[19].conv_states
    a, b = (a[0], b[0]) if isinstance(a, (list, tuple, dict)) else (a, b)
    assert a is not b and _max_diff(a, b) > 0


def test_generate_matches_uncached_greedy(base):
    if type(base).__module__.startswith("transformers_modules"):
        pytest.xfail("transformers>=5.25 generate() passes `cache=`; LFM3 remote code only reads `past_key_values`")
    prompt = _ids(length=11)
    model = build_unrolled_looped_model(base, init_gate=0.5).eval()
    expected = prompt
    for _ in range(5):
        expected = torch.cat([expected, _logits(model, expected)[:, -1:].argmax(-1)], dim=-1)
    with torch.no_grad():
        got = model.generate(
            prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=5, min_new_tokens=5,
            do_sample=False, pad_token_id=0, eos_token_id=None,
        )
    assert torch.equal(got, expected)


def test_pass2_gradients_without_lora(base):
    model = build_unrolled_looped_model(base, init_gate=1e-3, tie_loop_base_weights=False).train()
    ids = _ids()
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    for idx in PASS2_LAYERS:
        layer = model.model.layers[idx]
        assert layer.loop_gate.grad.abs() > 0
        assert layer.feed_forward.w2.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("init_gate", [0.0, 1e-3])
def test_pass2_lora_gradients(base, init_gate):
    model = get_peft_loop_model(build_unrolled_looped_model(base, init_gate=init_gate), _lora()).train()
    core = model.get_base_model()
    ids = _ids()

    def grads():
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        gate = [float(core.model.layers[i].loop_gate.grad.abs()) for i in PASS2_LAYERS]
        lora_b = [float(core.model.layers[i].feed_forward.w2.lora_B["default"].weight.grad.abs().sum()) for i in PASS2_LAYERS]
        return gate, lora_b

    first = core.model.layers[10].feed_forward.w2
    second = core.model.layers[18].feed_forward.w2
    assert first.lora_B["default"].weight is not second.lora_B["default"].weight
    assert first.base_layer.weight is second.base_layer.weight and not second.base_layer.weight.requires_grad

    gate, lora_b = grads()
    assert min(gate) > 0
    if init_gate:
        assert min(lora_b) > 0
        return
    assert max(lora_b) == 0.0  # the zero-init trap: nothing reaches pass-2 LoRA until the gate moves
    with torch.no_grad():
        for g in loop_gates(model).values():
            g.add_(-0.1 * g.grad)
    gate, lora_b = grads()
    assert min(lora_b) > 0


@pytest.mark.parametrize("tie", [True, False])
def test_fold_matches_gated_lora_model(base, tie, tmp_path):
    ids = _ids()
    model = get_peft_loop_model(build_unrolled_looped_model(base, tie_loop_base_weights=tie), _lora()).eval()
    _randomize(model)
    expected = _logits(model, ids)
    assert _max_diff(expected, _logits(base, ids)) > 1e-2
    before = {k: v.clone() for k, v in model.state_dict().items()}

    fold_and_save_unrolled_hf(model, tmp_path)

    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items()), "fold mutated its input"
    loaded, info = type(base).from_pretrained(str(tmp_path), dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    assert loaded.config.num_hidden_layers == 32 and not loop_gates(loaded)
    assert _max_diff(_logits(loaded.eval(), ids), expected) < 1e-5
    w10, w18 = (loaded.model.layers[i].feed_forward.w2.weight for i in (10, 18))
    assert not torch.equal(w10, w18), "pass-1 and pass-2 adapters were not kept apart"


def test_output_projection_scaling_does_not_fold(base):
    """Why the gate lives on the post-norm weight: RMSNorm divides a projection scale back out."""
    ids = _ids()
    # Lift the tiny random model out of the RMSNorm eps regime (real LFM3 outputs are far above eps).
    with torch.no_grad():
        base.model.layers[3].feed_forward.w2.weight.mul_(200.0)
    scaled = copy.deepcopy(base)
    with torch.no_grad():
        scaled.model.layers[3].feed_forward.w2.weight.mul_(0.5)
    assert _max_diff(_logits(scaled, ids), _logits(base, ids)) < 1e-4
    with torch.no_grad():
        scaled.model.layers[3].post_ffn_norm.weight.mul_(0.5)
    assert _max_diff(_logits(scaled, ids), _logits(base, ids)) > 1e-3


def test_gate_roundtrip(base, tmp_path):
    model = get_peft_loop_model(build_unrolled_looped_model(base), _lora())
    with torch.no_grad():
        loop_gates(model)[20].fill_(0.25)
    save_loop_gates(model, tmp_path / "gates.json")
    other = build_unrolled_looped_model(base)
    load_loop_gates(other, tmp_path / "gates.json")
    assert loop_gates(other)[20].item() == 0.25 and loop_gates(other)[18].item() == 0.0
