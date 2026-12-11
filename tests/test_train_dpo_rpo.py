"""Deterministic CPU unit tests for scripts/train_dpo_rpo_rocm.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dpo_rpo_rocm import _ends_with_eos, chat_template_str, encode_pair  # noqa: E402
from src.contract import MODEL_ID  # noqa: E402


class _MockTokenizer:
    eos_token_id = 2

    def __init__(self, *, support_preserve_thinking: bool = True) -> None:
        self.support_preserve_thinking = support_preserve_thinking
        self.last_preserve_thinking: bool | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        if "preserve_thinking" in kwargs:
            if not self.support_preserve_thinking:
                raise TypeError("unexpected keyword argument 'preserve_thinking'")
            self.last_preserve_thinking = kwargs["preserve_thinking"]
        parts = [f"{m['role']}:{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for tok in text.split(" "):
            if tok == "<EOS>":
                out.append(self.eos_token_id)
            elif tok == "\n":
                out.append(10)
            elif tok:
                out.append(100 + (abs(hash(tok)) % 500))
        if text == "\n":
            return [10]
        return out


def test_encode_pair_drops_overflow_by_default_and_slices_when_disabled() -> None:
    tok = _MockTokenizer()
    msgs = [{"role": "user", "content": "a b c d e"}]
    resp = "f g h i j k l m"

    dropped = encode_pair(tok, msgs, resp, max_len=6, drop_overflow=True)
    assert dropped is None
    assert tok.last_preserve_thinking is True

    sliced = encode_pair(tok, msgs, resp, max_len=6, drop_overflow=False)
    assert sliced is not None
    full_ids, prompt_len = sliced
    assert len(full_ids) == 6
    assert 0 <= prompt_len < len(full_ids)


def test_chat_template_str_falls_back_on_type_error() -> None:
    tok = _MockTokenizer(support_preserve_thinking=False)
    rendered = chat_template_str(tok, [{"role": "user", "content": "oi"}], True, preserve_thinking=True)
    assert "user:oi" in rendered
    assert "assistant:" in rendered


def test_ends_with_eos_avoids_double_eos() -> None:
    tok = _MockTokenizer()
    assert _ends_with_eos(tok, [101, 2]) is True
    assert _ends_with_eos(tok, [101, 2, 10]) is True
    assert _ends_with_eos(tok, [101, 102]) is False

    res = encode_pair(tok, [{"role": "user", "content": "hi"}], "ok <EOS>", max_len=64)
    assert res is not None
    full_ids, _ = res
    assert full_ids.count(tok.eos_token_id) == 1


def test_encode_pair_real_lfm3_tokenizer_no_double_eos_and_overflow_drop() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    messages = [
        {"role": "system", "content": "You are LFM3-Exec."},
        {"role": "user", "content": "Explique DPO em uma frase."},
    ]
    eos_tok = tokenizer.eos_token or ""
    resp_with_eos = f"<think>breve</think>\nDPO otimiza preferencias diretamente.{eos_tok}"
    res = encode_pair(tokenizer, messages, resp_with_eos, max_len=1536, drop_overflow=True)
    assert res is not None
    full_ids, prompt_len = res
    assert prompt_len > 0
    assert full_ids[-1] == tokenizer.eos_token_id
    # Never duplicate EOS at the tail
    assert full_ids[-2] != tokenizer.eos_token_id

    # Overflow drop returns None cleanly
    too_long = encode_pair(tokenizer, messages, resp_with_eos, max_len=8, drop_overflow=True)
    assert too_long is None
