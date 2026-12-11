"""Deterministic CPU unit tests for the upgraded ROCm SFT v20 trainer.

No GPU training, no llama-server, no model download: only tiny mock tensors/models.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_sft_v20_rocm import (  # noqa: E402
    count_supervised_tokens,
    encode_multiturn_sample,
    encode_sft_dataset,
    encode_sft_sample,
    half_epoch_milestones,
    milestone_step,
    register_neftune_hook,
    chunked_token_ce,
)

SCRIPT = ROOT / "scripts" / "train_sft_v20_rocm.py"


class DummyTokenizer:
    """Character-level tokenizer: every character is one token id (ord)."""

    eos_token_id = 999

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant><think>")
        text = "|".join(parts)
        return [ord(c) for c in text] if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class TinyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class TinyCausal(nn.Module):
    """Minimal stand-in exposing `.model`, `.lm_head` and `get_input_embeddings()`."""

    def __init__(self, vocab: int = 32, hidden: int = 8):
        super().__init__()
        self.model = TinyBackbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab)

    def get_base_model(self):
        return self

    def get_input_embeddings(self):
        return self.model.emb


def _sample(vocab: int, length: int, prompt_len: int):
    ids = torch.randint(0, vocab, (1, length))
    labels = [-100] * prompt_len + [int(t) for t in ids[0, prompt_len:]]
    return ids, labels


def _exact_sum_ce(model: TinyCausal, input_ids, labels):
    """Full-materialization reference sum CE at supervised positions (CPU only)."""
    hidden = model.model.emb(input_ids)
    logits = model.lm_head(hidden).float()  # (1, T, V)
    positions = [t for t in range(1, int(input_ids.shape[1])) if labels[t] != -100]
    if not positions:
        return torch.zeros((), dtype=torch.float32)
    # hidden at t-1 predicts the token at position t.
    pred_logits = logits[0, [t - 1 for t in positions]]
    return F.cross_entropy(pred_logits, input_ids[0, positions], reduction="sum")


# ---------------------------------------------------------------------------
# 1. Token-weighted batch loss equivalence
# ---------------------------------------------------------------------------
def test_chunked_token_weighted_loss_matches_exact_full_batch_ce() -> None:
    torch.manual_seed(7)
    model = TinyCausal(vocab=32, hidden=8)
    model.eval()

    # 20-token `clarify` vs 180-token `dispatch` sample (unequal lengths on purpose).
    short_ids, short_labels = _sample(32, length=20, prompt_len=4)
    long_ids, long_labels = _sample(32, length=180, prompt_len=9)
    samples = [(short_ids, short_labels), (long_ids, long_labels)]

    assert count_supervised_tokens(short_labels) == 16
    assert count_supervised_tokens(long_labels) == 171
    total_batch_tokens = sum(count_supervised_tokens(lbl) for _, lbl in samples)
    assert total_batch_tokens == 187

    # Chunked path: summed CE per sample scaled by 1 / total_batch_tokens.
    chunked_sum = 0.0
    for ids, labels in samples:
        ce, n_tok = chunked_token_ce(model, ids, labels, chunk_size=32)
        assert n_tok == count_supervised_tokens(labels)
        chunked_sum += float(ce.item())
    chunked_weighted = chunked_sum / max(1, total_batch_tokens)

    # Exact full-batch token-weighted CE.
    with torch.no_grad():
        exact_weighted = sum(
            float(_exact_sum_ce(model, ids, lbl).item()) for ids, lbl in samples
        ) / total_batch_tokens
    assert abs(chunked_weighted - exact_weighted) < 1e-5

    # Gradient equivalence: chunked scaled backward == exact token-averaged backward.
    chunked_losses = [
        chunked_token_ce(model, ids, lbl, chunk_size=32)[0] / total_batch_tokens
        for ids, lbl in samples
    ]
    for loss in chunked_losses:
        loss.backward()
    chunked_grad = model.lm_head.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    exact_loss = sum(_exact_sum_ce(model, ids, lbl) for ids, lbl in samples) / total_batch_tokens
    exact_loss.backward()
    torch.testing.assert_close(
        chunked_grad, model.lm_head.weight.grad.detach(), atol=1e-6, rtol=1e-6
    )


# ---------------------------------------------------------------------------
# 2. Overflow filtering (drop, never truncate; >10% aborts)
# ---------------------------------------------------------------------------
def test_overflow_rows_are_dropped_not_truncated() -> None:
    tok = DummyTokenizer()
    short_row = {
        "id": "ok",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "oi"}],
        "target": "resposta curta",
    }
    long_row = {
        "id": "overflow",
        "messages": short_row["messages"],
        "target": "x" * 120,
    }
    short_len = len(encode_sft_sample(tok, short_row["messages"], short_row["target"], 10**6)["input_ids"])
    long_ids = encode_sft_sample(tok, long_row["messages"], long_row["target"], 10**6)["input_ids"]
    assert len(long_ids) > short_len

    rows = [short_row] * 10 + [long_row]  # 1/11 = 9.09% <= 10%
    encoded, stats = encode_sft_dataset(tok, rows, max_len=short_len)

    assert stats["total_rows"] == 11
    assert stats["kept_rows"] == 10
    assert stats["dropped_overflow_rows"] == 1
    assert stats["overflow_ratio"] == pytest.approx(1 / 11, abs=1e-6)
    assert len(encoded) == 10
    assert all(len(ex["input_ids"]) <= short_len for ex in encoded)
    # The overflow row was not silently chopped into a kept sample.
    assert all(ex["input_ids"] != long_ids[:short_len] for ex in encoded)


def test_overflow_above_ten_percent_raises_value_error() -> None:
    tok = DummyTokenizer()
    long_row = {
        "id": "overflow",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        "target": "y" * 100,
    }
    short_row = {
        "id": "ok",
        "messages": long_row["messages"],
        "target": "curto",
    }
    short_len = len(encode_sft_sample(tok, short_row["messages"], short_row["target"], 10**6)["input_ids"])
    rows = [short_row] * 8 + [long_row] * 2  # 2/10 = 20% > 10%
    with pytest.raises(ValueError, match="[Oo]verflow"):
        encode_sft_dataset(tok, rows, max_len=short_len)


# ---------------------------------------------------------------------------
# 3. Assistant-only masking (target-style and native multi-turn)
# ---------------------------------------------------------------------------
def test_target_style_masks_prompt_and_supervises_response() -> None:
    tok = DummyTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "oi"},
    ]
    target = "<think>\nok\n</think>\n{\"mode\": \"clarify\"}"
    ex = encode_sft_sample(tok, messages, target, max_len=512)

    prompt_len = ex["prompt_len"]
    assert prompt_len > 0
    assert ex["labels"][:prompt_len] == [-100] * prompt_len
    assert ex["labels"][prompt_len:] == ex["input_ids"][prompt_len:]
    assert ex["labels"][-1] == tok.eos_token_id
    assert ex["valid_tokens"] == count_supervised_tokens(ex["labels"])
    decoded = "".join(chr(c) for c in ex["labels"][prompt_len:-1])
    assert decoded.startswith("\nok\n</think>")  # leading <think> deduplicated


def _multi_turn_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "SYSTEM_INSTRUCTIONS"},
        {"role": "user", "content": "PRIMEIRA_PERGUNTA"},
        {"role": "assistant", "content": "PRIMEIRA_RESPOSTA_ASSISTENTE"},
        {"role": "user", "content": "SEGUNDA_PERGUNTA"},
        {"role": "assistant", "content": "SEGUNDA_RESPOSTA_ASSISTENTE"},
    ]


def _assert_role_token_masking(ex: dict, messages: list[dict[str, str]]) -> None:
    """Tokens of each message's content must be masked iff its role is not assistant."""
    text = "".join(chr(c) for c in ex["input_ids"][:-1])  # final token is EOS
    for msg in messages:
        start = text.index(msg["content"])
        positions = range(start, start + len(msg["content"]))
        if msg["role"] == "assistant":
            assert all(ex["labels"][t] != -100 for t in positions), msg["content"]
        else:
            assert all(ex["labels"][t] == -100 for t in positions), msg["content"]


def test_multiturn_masks_system_user_and_supervises_assistant_turns() -> None:
    tok = DummyTokenizer()
    messages = _multi_turn_messages()

    ex_all = encode_multiturn_sample(tok, messages, max_len=512, supervise_all=True)
    assert ex_all["supervision"] == "multiturn_all"
    assert len(ex_all["labels"]) == len(ex_all["input_ids"])
    assert ex_all["labels"][-1] == tok.eos_token_id  # final EOS supervised
    _assert_role_token_masking(ex_all, messages)
    assert ex_all["valid_tokens"] > 0

    ex_last = encode_multiturn_sample(tok, messages, max_len=512, supervise_all=False)
    assert ex_last["supervision"] == "multiturn_last"
    text = "".join(chr(c) for c in ex_last["input_ids"][:-1])
    first = text.index(messages[2]["content"])
    second = text.index(messages[4]["content"])
    assert all(ex_last["labels"][t] == -100 for t in range(first, first + len(messages[2]["content"])))
    assert all(ex_last["labels"][t] != -100 for t in range(second, second + len(messages[4]["content"])))
    # System/user tokens stay masked in the last-turn-only mode too.
    for msg in messages:
        if msg["role"] != "assistant":
            start = text.index(msg["content"])
            assert all(
                ex_last["labels"][t] == -100 for t in range(start, start + len(msg["content"]))
            ), msg["content"]


def test_multiturn_rows_flow_through_dataset_encoding() -> None:
    tok = DummyTokenizer()
    messages = _multi_turn_messages()
    rows = [{"id": "mt", "messages": messages}]  # no `target`
    encoded, stats = encode_sft_dataset(tok, rows, max_len=512)
    assert stats["kept_rows"] == 1
    assert encoded[0]["supervision"] == "multiturn_all"
    assert any(lbl != -100 for lbl in encoded[0]["labels"])


# ---------------------------------------------------------------------------
# 4. NEFTune hook
# ---------------------------------------------------------------------------
def test_neftune_hook_train_only_with_expected_scale() -> None:
    model = TinyCausal(vocab=16, hidden=8)
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.manual_seed(0)
    base = model.model.emb(ids).detach().clone()

    handle = register_neftune_hook(model, alpha=5.0)
    assert handle is not None

    model.train()
    torch.manual_seed(1)
    noisy = model.model.emb(ids)
    scale = 5.0 / math.sqrt(4 * 8)
    diff = (noisy - base).abs().detach()
    assert float(diff.max()) > 0.0
    assert float(diff.max()) <= scale + 1e-6

    model.eval()
    torch.manual_seed(2)
    eval_out = model.model.emb(ids)
    assert torch.allclose(eval_out, base, atol=0.0, rtol=0.0)

    handle.remove()
    model.train()
    assert torch.equal(model.model.emb(ids), base)


def test_neftune_alpha_zero_is_identity() -> None:
    model = TinyCausal(vocab=16, hidden=8)
    ids = torch.tensor([[1, 2, 3, 4]])
    base = model.model.emb(ids).detach().clone()
    assert register_neftune_hook(model, alpha=0.0) is None
    model.train()
    assert torch.equal(model.model.emb(ids), base)


# ---------------------------------------------------------------------------
# 5. 0.5-epoch checkpoint schedule
# ---------------------------------------------------------------------------
def test_half_epoch_checkpoint_schedule_for_two_epochs() -> None:
    assert half_epoch_milestones(2) == [
        ("ckpt_ep0.5", 0.5),
        ("ckpt_ep1.0", 1.0),
        ("ckpt_ep1.5", 1.5),
        ("ckpt_ep2.0", 2.0),
    ]

    steps_per_epoch = 10  # e.g. 160 rows / grad_accum=16 -> 10 optimizer steps per epoch
    triggered = [milestone_step(f, steps_per_epoch) for _, f in half_epoch_milestones(2)]
    assert triggered == [5, 10, 15, 20]
    assert sum(1 for _ in range(1, 21) if _ in triggered) == 4

    # Non-even steps_per_epoch: ceil guarantees the checkpoint happens at/after the fraction.
    assert [milestone_step(f, 7) for _, f in half_epoch_milestones(2)] == [4, 7, 11, 14]


def test_cli_help_exposes_all_new_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--lora-r",
        "--lora-alpha",
        "--lora-dropout",
        "--init-adapter",
        "--val-data",
        "--max-len",
        "--supervise-all-assistant-turns",
        "--neftune-alpha",
        "--grad-accum",
        "--warmup-ratio",
        "--max-grad-norm",
        "--save-every-half-epoch",
    ):
        assert flag in proc.stdout, f"missing {flag} in --help"


# ---------------------------------------------------------------------------
# 6. Real LiquidAI/LFM3-1.7B tokenizer multi-turn span verification
# ---------------------------------------------------------------------------
def _contiguous_supervised_spans(tokenizer, input_ids: list[int], labels: list[int]) -> list[str]:
    spans: list[str] = []
    cur: list[int] = []
    for tok_id, lab in zip(input_ids, labels):
        if lab != -100:
            cur.append(tok_id)
        elif cur:
            spans.append(tokenizer.decode(cur, skip_special_tokens=False))
            cur = []
    if cur:
        spans.append(tokenizer.decode(cur, skip_special_tokens=False))
    return spans


def test_real_lfm3_tokenizer_multiturn_spans_no_user_leak_and_no_double_eos() -> None:
    from transformers import AutoTokenizer
    from src.contract import MODEL_ID

    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Local LFM3 tokenizer cache unavailable: {exc}")

    memo_messages = [
        {"role": "system", "content": "You are LFM3-Exec."},
        {"role": "user", "content": "Qual GPU o Alex usa?"},
        {
            "role": "assistant",
            "content": "<think>Preciso consultar a memoria para confirmar a GPU.</think>\n<memo_query>Qual GPU o Alex usa?</memo_query>",
        },
        {
            "role": "user",
            "content": '[MeMo stage=grounding] Respostas da memória:\n<memo_response status="ok">AMD Radeon RX 7600 8 GB.</memo_response>',
        },
        {
            "role": "assistant",
            "content": "<think>Memoria confirmou RX 7600 8 GB.</think>\nEle usa uma AMD Radeon RX 7600 8 GB.",
        },
    ]

    chat_messages = [
        {"role": "system", "content": "You are LFM3-Exec."},
        {"role": "user", "content": "Quero um CLI em Rust offline."},
        {
            "role": "assistant",
            "content": "<think>Faltam SO e formato de entrada.</think>\nQual SO alvo e qual formato de entrada voce precisa?",
        },
        {"role": "user", "content": "Windows 11, arquivos JSONL."},
        {
            "role": "assistant",
            "content": "<think>Agora esta claro: Rust CLI Windows 11 lendo JSONL.</think>\nUse clap + serde_json com BufReader.",
        },
    ]

    eos_str = tok.decode([tok.eos_token_id], skip_special_tokens=False)
    for conv in (memo_messages, chat_messages):
        ex = encode_multiturn_sample(tok, conv, max_len=2048, supervise_all=True)
        spans = _contiguous_supervised_spans(tok, ex["input_ids"], ex["labels"])
        assert len(spans) == 2, f"Expected 2 assistant spans, got {len(spans)}: {spans!r}"

        for span in spans:
            assert "<|im_start|>user" not in span, f"User turn leaked into supervised span: {span!r}"
            assert "[MeMo stage=" not in span, f"MeMo stage leaked into supervised span: {span!r}"
            assert "<memo_response" not in span, f"memo_response leaked into supervised span: {span!r}"
            # LFM3's generation prompt already emits the opening <think>; verify thinking body + </think> are supervised.
            assert "</think>" in span and not span.startswith("</think>"), (
                f"Intermediate/final <think> body stripped: {span!r}"
            )
            assert span.endswith(eos_str), f"Supervised span should end with EOS {eos_str!r}: {span!r}"

        # No duplicate <|im_end|> at sequence tail.
        tail_decoded = tok.decode(ex["input_ids"][-4:], skip_special_tokens=False)
        assert tail_decoded.count(eos_str) == 1, f"Duplicate EOS at tail: {tail_decoded!r}"
