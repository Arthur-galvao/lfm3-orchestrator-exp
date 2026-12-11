"""CPU tests for the matched-budget looped LFM3 trainer (tiny synthetic config).

No 1.7B weights are downloaded or loaded and no GPU is touched: 24-layer and
32-layer models are built from a tiny Lfm3Config, and --dry-run is exercised
with a fake tokenizer.

  1. 32L r=12 LoRA param count matches 24L r=16 within 1% (gates excluded).
  2. get_peft_loop_model leaves gates trainable; one optimizer step updates
     both the loop gates and pass-2 LoRA weights.
  3. save_loop_gates / load_loop_gates round-trip (and the trainer's
     save_checkpoint writes loop_gates.json next to the adapter).
  4. fold_and_save_unrolled_hf exports a clean 32-layer HF dir without
     modifying the live tied model.
  5. --dry-run CLI path exits cleanly on CPU.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import Lfm3Config, Lfm3ForCausalLM  # noqa: E402

from scripts import train_looped_lfm3_rocm as train  # noqa: E402
from src.looped_lfm3 import (  # noqa: E402
    PASS2_LAYERS,
    build_unrolled_looped_model,
    fold_and_save_unrolled_hf,
    get_peft_loop_model,
    load_loop_gates,
    loop_gates,
    save_loop_gates,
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


def _base() -> Lfm3ForCausalLM:
    torch.manual_seed(0)
    return Lfm3ForCausalLM(Lfm3Config(**TINY)).eval()


def _lora(rank: int, alpha: int):
    from peft import LoraConfig

    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=list(TARGETS))


def _looped_peft(rank: int = 4, alpha: int = 8):
    return get_peft_loop_model(
        build_unrolled_looped_model(_base(), init_gate=1e-3, share_with_base=True),
        _lora(rank, alpha),
    )


def _ids(length: int = 17, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, 256, (2, length), generator=torch.Generator().manual_seed(seed))


class FakeTokenizer:
    """Deterministic char-level stand-in: enough for encode + save_pretrained."""

    eos_token_id = 2
    pad_token_id = 0
    eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(ch) % 180) for ch in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kwargs):
        text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def save_pretrained(self, path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer.json").write_text("{}", encoding="utf-8")


# ---------------------------------------------------------------------------
# Defaults / matched budget accounting
# ---------------------------------------------------------------------------
def test_trainer_import_does_not_load_torch():
    code = "import sys; import scripts.train_looped_lfm3_rocm; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_stage_defaults_are_the_matched_v22_budget():
    sft = train.parse_args(["--stage", "sft"])
    assert (sft.lora_rank, sft.lora_alpha, sft.init_gate) == (12, 24, 1e-3)
    assert (sft.lr, sft.epochs, sft.grad_accum, sft.seed) == (8e-5, 1.5, 8, 42)
    assert sft.data.name == "train_exec_v22_sft.jsonl" and sft.val_data.name == "val_exec_v22_sft.jsonl"
    assert sft.init_adapter is None and sft.export_gguf is None

    dpo = train.parse_args(["--stage", "dpo"])
    assert (dpo.lora_rank, dpo.lora_alpha) == (12, 24)
    assert (dpo.lr, dpo.epochs, dpo.grad_accum, dpo.beta, dpo.rpo_alpha) == (1.5e-5, 1.0, 4, 0.1, 0.5)
    assert dpo.data.name == "train_exec_v22_dpo.jsonl"
    assert dpo.init_adapter == ROOT / "outputs" / "sft_looped32_v22match" / "best"

    from peft import LoraConfig

    config = LoraConfig(**train.lora_config_kwargs(sft))
    assert (config.r, config.lora_alpha, config.bias) == (12, 24, "none")
    assert set(config.target_modules) == set(train.LORA_TARGET_MODULES)

    overridden = train.parse_args(["--stage", "sft", "--lora-rank", "16", "--lora-alpha", "32"])
    assert (overridden.lora_rank, overridden.lora_alpha) == (16, 32)
    assert train.matched_budget_report(12)["matched"] is True
    assert train.matched_budget_report(16)["matched"] is False


# ---------------------------------------------------------------------------
# 1. Parameter parity
# ---------------------------------------------------------------------------
def test_lora_param_parity_32l_r12_vs_24l_r16():
    model24 = get_peft_loop_model(_base(), _lora(16, 32))
    model32 = _looped_peft(rank=12, alpha=24)

    count24 = train.trainable_lora_param_count(model24)
    count32 = train.trainable_lora_param_count(model32)
    assert count24 > 0 and count32 > 0
    assert abs(count32 - count24) / count24 < 0.01, (count24, count32)

    # The gates are real trainable params too, just not part of the LoRA budget.
    assert set(loop_gates(model32)) == set(PASS2_LAYERS)
    assert train.trainable_lora_param_count(model32, include_gates=True) == count32 + len(PASS2_LAYERS)


# ---------------------------------------------------------------------------
# 2. Gates trainable; one step updates gates AND pass-2 LoRA
# ---------------------------------------------------------------------------
def test_one_optimizer_step_updates_gates_and_pass2_lora():
    model = _looped_peft(rank=4, alpha=8).train()
    core = model.get_base_model()
    gates = loop_gates(model)
    assert all(g.requires_grad for g in gates.values())

    pass2_b = core.model.layers[PASS2_LAYERS[0]].feed_forward.w2.lora_B["default"].weight
    gates_before = {i: g.detach().clone() for i, g in gates.items()}
    b_before = pass2_b.detach().clone()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-3)
    ids = _ids()
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    optimizer.step()

    assert all(not torch.equal(gates[i].detach(), before) for i, before in gates_before.items())
    assert not torch.equal(pass2_b.detach(), b_before)


# ---------------------------------------------------------------------------
# 3. Gate checkpoint round-trip
# ---------------------------------------------------------------------------
def test_gate_save_reload_roundtrip(tmp_path):
    model = _looped_peft()
    with torch.no_grad():
        for offset, gate in enumerate(loop_gates(model).values()):
            gate.fill_(0.1 * (offset + 1) * (-1) ** offset)
    expected = {i: g.detach().clone() for i, g in loop_gates(model).items()}

    # Trainer wrapper: adapter dir must carry loop_gates.json alongside.
    train.save_checkpoint(model, FakeTokenizer(), tmp_path / "ckpt")
    gates_file = tmp_path / "ckpt" / "loop_gates.json"
    assert gates_file.is_file()
    assert set(json.loads(gates_file.read_text(encoding="utf-8"))) == {str(i) for i in PASS2_LAYERS}

    other = build_unrolled_looped_model(_base(), init_gate=1e-3, share_with_base=True)
    with torch.no_grad():
        for gate in loop_gates(other).values():
            gate.fill_(99.0)
    load_loop_gates(other, gates_file)
    for idx, before in expected.items():
        assert torch.equal(loop_gates(other)[idx].detach(), before)

    # Raw save/load helpers agree with the trainer path.
    direct = tmp_path / "gates.json"
    save_loop_gates(model, direct)
    third = build_unrolled_looped_model(_base(), init_gate=1e-3, share_with_base=True)
    load_loop_gates(third, direct)
    for idx, before in expected.items():
        assert torch.equal(loop_gates(third)[idx].detach(), before)

    # Effective (folded) values reported by the trainer are tanh of the raw gates.
    import math

    for idx, value in train.effective_gate_values(model).items():
        assert value == pytest.approx(math.tanh(float(expected[int(idx)])))


# ---------------------------------------------------------------------------
# 4. Fold export: clean 32-layer HF dir, live model untouched
# ---------------------------------------------------------------------------
def test_fold_exports_32l_without_mutating_live_model(tmp_path):
    base = _base()
    model = get_peft_loop_model(build_unrolled_looped_model(base, init_gate=1e-3, share_with_base=True), _lora(4, 8)).eval()
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
        for offset, gate in enumerate(loop_gates(model).values()):
            gate.fill_(0.15 * (offset + 1) * (-1) ** offset)

    ids = _ids()
    with torch.no_grad():
        expected = model(input_ids=ids, use_cache=False).logits
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    out_dir = tmp_path / "hf32"
    fold_and_save_unrolled_hf(model, out_dir)

    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items()), "fold mutated its input"
    assert (out_dir / "config.json").is_file()
    loaded, info = Lfm3ForCausalLM.from_pretrained(str(out_dir), dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    assert loaded.config.num_hidden_layers == 32
    assert not loop_gates(loaded)
    with torch.no_grad():
        got = loaded.eval()(input_ids=ids, use_cache=False).logits
    assert float((got - expected).abs().max()) < 1e-5


# ---------------------------------------------------------------------------
# 5. --dry-run CLI path (CPU only, fake tokenizer)
# ---------------------------------------------------------------------------
def test_dry_run_cli_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "_load_tokenizer", lambda *a, **k: FakeTokenizer())
    train_path = tmp_path / "train.jsonl"
    rows = [
        {
            "id": f"r{i}",
            "bucket": "base_replay",
            "messages": [{"role": "user", "content": f"question {i}"}],
            "target": f"answer {i} with some detail",
        }
        for i in range(4)
    ]
    train_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    train.main(
        [
            "--stage", "sft", "--dry-run",
            "--data", str(train_path),
            "--val-data", str(tmp_path / "absent_val.jsonl"),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["stage"] == "sft"
    assert report["encoding"]["kept_rows"] == 4
    assert report["supervised_tokens"] > 0
    assert report["opt_steps"] >= 1
    assert report["lora"]["r"] == 12 and report["lora"]["lora_alpha"] == 24
    assert report["matched_budget"] == {
        "looped_layers": 32,
        "looped_rank": 12,
        "looped_rank_layers": 384,
        "baseline_layers": 24,
        "baseline_rank": 16,
        "baseline_rank_layers": 384,
        "matched": True,
    }
    assert report["looped_layers"] == 32 and report["init_gate"] == 1e-3
