"""32-layer unrolled looped LFM3: layers 10..17 run twice, the second pass behind a learnable gate.

Layer map (base index in brackets):
    0..9   prelude      [0..9]
    10..17 loop pass 1  [10..17]
    18..25 loop pass 2  [10..17]  gated, own layer_idx (own KV cache and ShortConv state)
    26..31 coda         [18..23]

Gate math. With sandwich norm a decoder layer is
    h1 = h  + P1(op(N1(h)))        P1 = post_operator_norm
    h2 = h1 + P2(ffn(N2(h1)))      P2 = post_ffn_norm
and a pass-2 layer multiplies the output of P1 and of P2 by g = tanh(loop_gate). RMSNorm is
`weight * x / rms(x)`, so `g * P(x)` is the same RMSNorm with `weight * g`: the gate folds exactly
into a stock layer. Two alternatives do NOT fold:
  * scaling o_proj / out_proj / w2: the following RMSNorm divides the factor out;
  * gating the whole layer delta `h + g * (layer(h) - h)`: the FFN would see `h + d1`, while any
    folded layer feeds it `h + g * d1`.

Gradients. At g == 0 every pass-2 output is multiplied by zero, so on step 1 only `loop_gate`
receives gradient; pass-2 LoRA gets it from step 2. With `init_gate=1e-3` both get it on step 1
(LoRA A stays at zero gradient until B moves, which is ordinary LoRA).

PEFT notes:
  * `get_peft_model` freezes `loop_gate`: use `get_peft_loop_model` (or `enable_loop_gates`).
  * adapter checkpoints do not contain the gates: use `save_loop_gates` / `load_loop_gates`.
  * never call `merge_and_unload()` while pass-2 base weights are tied: it adds both passes' deltas
    into the one shared tensor. `fold_and_save_unrolled_hf` merges out of place.
"""

from __future__ import annotations

import copy
import json
import math
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn

BASE_NUM_LAYERS = 24
LOOP_START = 10
LOOP_END = 18  # exclusive
LOOP_LEN = LOOP_END - LOOP_START
UNROLLED_NUM_LAYERS = BASE_NUM_LAYERS + LOOP_LEN
PASS2_LAYERS = tuple(range(LOOP_END, LOOP_END + LOOP_LEN))
LOOP_MOTIF = ["full_attention", "conv", "sliding_attention", "conv"]
_GATED_NORMS = ("post_operator_norm", "post_ffn_norm")


def unrolled_source_index(layer_idx: int) -> int:
    """Base-model layer that unrolled layer `layer_idx` takes its weights from."""
    if not 0 <= layer_idx < UNROLLED_NUM_LAYERS:
        raise IndexError(layer_idx)
    return layer_idx if layer_idx < LOOP_END else layer_idx - LOOP_LEN


def build_unrolled_looped_config(base_config: Any) -> Any:
    """Return a 32-layer copy of a 24-layer Lfm3Config."""
    types = list(base_config.layer_types)
    if base_config.num_hidden_layers != BASE_NUM_LAYERS or len(types) != BASE_NUM_LAYERS:
        raise ValueError(f"expected a {BASE_NUM_LAYERS}-layer config, got {base_config.num_hidden_layers}")
    if types[LOOP_START:LOOP_END] != LOOP_MOTIF * 2:
        raise ValueError(f"loop block {LOOP_START}..{LOOP_END - 1} is not two {LOOP_MOTIF} motifs")
    if not base_config.use_sandwich_norm:
        raise ValueError("the foldable loop gate needs use_sandwich_norm=True")
    config = copy.deepcopy(base_config)
    config.num_hidden_layers = UNROLLED_NUM_LAYERS
    config.layer_types = types[:LOOP_END] + types[LOOP_START:LOOP_END] + types[LOOP_END:]
    return config


def _apply_loop_gate(layer: nn.Module, _module: nn.Module, _args: tuple, output: torch.Tensor) -> torch.Tensor:
    return output * torch.tanh(layer.loop_gate).to(output.dtype)


def _set_layer_idx(layer: nn.Module, layer_idx: int) -> None:
    for module in layer.modules():
        if hasattr(module, "layer_idx"):
            module.layer_idx = layer_idx


def build_unrolled_looped_model(
    base_model: nn.Module,
    *,
    init_gate: float = 0.0,
    tie_loop_base_weights: bool = True,
    share_with_base: bool = False,
) -> nn.Module:
    """Build the 32-layer model from a plain 24-layer Lfm3ForCausalLM (native or remote code).

    Load the base with `use_kernels=False` on Windows ROCm; the copy inherits that. To warm-start from
    a LoRA adapter, `merge_and_unload()` it into the base first.

    init_gate: effective gate value tanh(loop_gate) of every pass-2 layer.
    tie_loop_base_weights: pass-2 modules reuse the pass-1 Parameters (the modules stay distinct, so
        PEFT gives each pass its own adapters).
    share_with_base: reuse the base model's Parameters instead of cloning them (saves a full model of
        memory; freezing, moving or training the result then affects `base_model` too).
    """
    if hasattr(base_model, "peft_config"):
        raise TypeError("pass a plain Lfm3ForCausalLM (merge_and_unload any adapter first)")
    if not -1.0 < init_gate < 1.0:
        raise ValueError("init_gate must be inside (-1, 1)")
    config = build_unrolled_looped_config(base_model.config)

    memo: dict[int, Any] = {id(base_model.config): config}
    if share_with_base:
        memo.update({id(t): t for t in (*base_model.parameters(), *base_model.buffers())})
    model = copy.deepcopy(base_model, memo)

    layers = list(model.model.layers)
    pass2 = []
    for source in layers[LOOP_START:LOOP_END]:
        clone_memo: dict[int, Any] = {id(config): config}
        if tie_loop_base_weights:
            clone_memo.update({id(p): p for p in source.parameters()})
        pass2.append(copy.deepcopy(source, clone_memo))
    model.model.layers = nn.ModuleList(layers[:LOOP_END] + pass2 + layers[LOOP_END:])

    for idx, layer in enumerate(model.model.layers):
        _set_layer_idx(layer, idx)

    theta = math.atanh(init_gate)
    for idx in PASS2_LAYERS:
        layer = model.model.layers[idx]
        device = layer.ffn_norm.weight.device
        # float32 on purpose: small optimizer steps vanish in a bf16 scalar.
        layer.loop_gate = nn.Parameter(torch.tensor(theta, dtype=torch.float32, device=device))
        for name in _GATED_NORMS:
            getattr(layer, name).register_forward_hook(partial(_apply_loop_gate, layer))
    return model


def _core_model(model: nn.Module) -> nn.Module:
    """The Lfm3ForCausalLM inside an optional PeftModel wrapper."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def loop_gates(model: nn.Module) -> dict[int, nn.Parameter]:
    """Raw gate parameters keyed by layer index."""
    layers = _core_model(model).model.layers
    return {i: layer.loop_gate for i, layer in enumerate(layers) if hasattr(layer, "loop_gate")}


def enable_loop_gates(model: nn.Module) -> list[nn.Parameter]:
    gates = list(loop_gates(model).values())
    for gate in gates:
        gate.requires_grad_(True)
    return gates


def get_peft_loop_model(model: nn.Module, peft_config: Any) -> nn.Module:
    """`get_peft_model` that keeps the loop gates trainable."""
    from peft import get_peft_model

    peft_model = get_peft_model(model, peft_config)
    enable_loop_gates(peft_model)
    return peft_model


def save_loop_gates(model: nn.Module, path: str | Path) -> None:
    raw = {str(i): float(g.detach().float().cpu()) for i, g in loop_gates(model).items()}
    Path(path).write_text(json.dumps(raw, indent=2), encoding="utf-8")


def load_loop_gates(model: nn.Module, path: str | Path) -> None:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    gates = loop_gates(model)
    if set(raw) != {str(i) for i in gates}:
        raise ValueError(f"gate file layers {sorted(raw)} do not match the model")
    with torch.no_grad():
        for idx, gate in gates.items():
            gate.fill_(raw[str(idx)])


def _merged_weight(module: nn.Module, name: str) -> torch.Tensor:
    """`module.<name>` with any active, unmerged LoRA delta added, without touching the module."""
    if not hasattr(module, "base_layer"):
        return getattr(module, name).detach()
    base = getattr(module.base_layer, name).detach()
    if name != "weight" or module.disable_adapters:
        return base
    merged = None
    for adapter in module.active_adapters:
        if adapter in module.merged_adapters or adapter not in module.lora_A:
            continue
        if module.use_dora.get(adapter) or module.lora_bias.get(adapter):
            raise NotImplementedError("fold supports plain LoRA only (no DoRA / LoRA bias)")
        delta = module.get_delta_weight(adapter).detach().to(base.device, torch.float32)
        merged = (base.float() if merged is None else merged) + delta
    return base if merged is None else merged.to(base.dtype)


def folded_state_dict(model: nn.Module) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """Return (stock 32-layer model on `meta`, merged and gate-folded CPU state dict). No mutation."""
    core = _core_model(model)
    gates = {i: torch.tanh(g.detach().float().cpu()) for i, g in loop_gates(model).items()}
    if sorted(gates) != list(PASS2_LAYERS):
        raise ValueError("model is not an unrolled looped LFM3 (missing loop gates)")

    config = copy.deepcopy(core.config)
    with torch.device("meta"):
        stock = type(core)(config)
    folded_norms = {f"model.layers.{i}.{n}.weight": g for i, g in gates.items() for n in _GATED_NORMS}

    state: dict[str, torch.Tensor] = {}
    seen: set[int] = set()
    for key in stock.state_dict():
        if key == "lm_head.weight" and config.tie_word_embeddings:
            continue
        module_path, name = key.rsplit(".", 1)
        tensor = _merged_weight(core.get_submodule(module_path), name).cpu()
        if key in folded_norms:
            # Kept in float32 (llama.cpp stores norms as F32): bf16 would round g * w by up to 0.4 %.
            tensor = tensor.float() * folded_norms[key]
        # safetensors refuses aliased tensors, so tied pass-2 weights are written out twice.
        pointer = tensor.untyped_storage().data_ptr()
        if pointer in seen:
            tensor = tensor.clone()
        seen.add(tensor.untyped_storage().data_ptr())
        state[key] = tensor.contiguous()
    if config.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return stock, state


def fold_and_save_unrolled_hf(model: nn.Module, out_dir: str | Path) -> Path:
    """Merge LoRA, fold the gates and save a stock 32-layer Lfm3ForCausalLM (tokenizer not included)."""
    stock, state = folded_state_dict(model)
    stock.generation_config = copy.deepcopy(_core_model(model).generation_config)
    out_dir = Path(out_dir)
    stock.save_pretrained(str(out_dir), state_dict=state)
    return out_dir
