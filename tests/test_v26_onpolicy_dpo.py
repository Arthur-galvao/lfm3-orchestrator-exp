"""Deterministic CPU tests for the Stage-8 v26 on-policy DPO dataset builder."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v26_onpolicy_dpo import (  # noqa: E402
    BANNED_RE,
    MT_VAL_PATH,
    POOL_D_PATH,
    PROMPTS_PATH,
    ROLE_WORK_RE,
    TRAIN_DPO_PATH,
    build_pool_a,
    build_pool_b,
    build_pool_c,
    build_prompt_pools,
    fit_think_ratio,
    json_system_text,
    load_jsonl,
    score_rollout,
    strip_think,
    t3_system_and_tools,
    think_block,
)
from scripts.train_dpo_rpo_rocm import chat_template_str  # noqa: E402

TOKENIZER_DIR = ROOT / "outputs" / "dpo_rpo_v24" / "final"


@pytest.fixture(scope="module")
def pools() -> tuple[list[dict], list[dict]]:
    return build_prompt_pools()


def test_pool_sizes_and_disjoint(pools: tuple[list[dict], list[dict]]) -> None:
    train, val = pools
    assert len(train) == 160
    assert len(val) == 16
    from collections import Counter

    assert Counter(r["pool"] for r in train) == {"A": 56, "B": 56, "C": 48}
    assert Counter(r["pool"] for r in val) == {"A": 6, "B": 6, "C": 4}

    def fp(r: dict) -> str:
        return "\n".join(m["content"] for m in r["messages"] if m["role"] != "system")

    assert len({fp(r) for r in train}) == 160
    assert not ({fp(r) for r in val} & {fp(r) for r in train})


def test_history_assistant_has_no_think(pools: tuple[list[dict], list[dict]]) -> None:
    train, val = pools
    for rec in train + val:
        if rec["pool"] in ("A", "B"):
            hist = [m for m in rec["messages"] if m["role"] == "assistant"]
            assert hist, rec["id"]
            for m in hist:
                assert "<think>" not in m["content"], rec["id"]
            # Pool A/B history is a real dispatch JSON.
            obj = json.loads(hist[0]["content"])
            assert obj["mode"] == "dispatch", rec["id"]


def test_no_banned_entities_or_role_work_in_fresh_pools(pools: tuple[list[dict], list[dict]]) -> None:
    train, val = pools
    for rec in train + val:
        blob = json.dumps(rec, ensure_ascii=False)
        assert BANNED_RE.search(blob) is None, rec["id"]
        assert ROLE_WORK_RE.search(blob) is None, rec["id"]


def test_curated_targets_pass_their_pool_scorer(pools: tuple[list[dict], list[dict]]) -> None:
    train, _ = pools
    for rec in train:
        verdict = score_rollout(rec, rec["target_text"])
        assert verdict["passed"], f"{rec['id']}: {verdict['reasons']}"


def test_pool_a_scorer_rejects_dropped_leak(pools: tuple[list[dict], list[dict]]) -> None:
    train, _ = pools
    rec = next(r for r in train if r["pool"] == "A")
    leak = rec["target_text"].replace(
        '"mode": "dispatch"', f'"mode": "dispatch", "note": "{rec["scoring"]["forbidden_terms"][0]}"'
    )
    verdict = score_rollout(rec, leak)
    assert not verdict["passed"]


def test_pool_b_scorer_rejects_clarify_regression(pools: tuple[list[dict], list[dict]]) -> None:
    train, _ = pools
    rec = next(r for r in train if r["pool"] == "B")
    bad = rec["target_text"].replace('"mode": "dispatch"', '"mode": "clarify"')
    verdict = score_rollout(rec, bad)
    assert not verdict["passed"]


def test_fit_think_ratio_caps_edited_chosen() -> None:
    chosen = "<think>\n" + " ".join(["word"] * 200) + "\n</think>\n{\"mode\": \"dispatch\"}"
    rejected_empty = "{\"mode\": \"clarify\"}"
    fitted = fit_think_ratio(chosen, rejected_empty)
    assert len(think_block(fitted).split()) <= 60  # ~75 tok cap

    rejected_think = "<think>\n" + " ".join(["x"] * 30) + "\n</think>\nbody"
    fitted2 = fit_think_ratio(chosen, rejected_think)
    words = len(think_block(fitted2).split())
    assert words <= int(1.4 * 30) + 2


def test_offline_template_parity_preserve_thinking_false() -> None:
    if not (TOKENIZER_DIR / "tokenizer_config.json").exists():
        pytest.skip("local tokenizer snapshot not available")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
    messages = [
        {"role": "system", "content": "You are a test orchestrator."},
        {"role": "user", "content": "build a small local tool with a text log"},
        {"role": "assistant", "content": "<think>\nhidden prior reasoning\n</think>\n{\"mode\": \"dispatch\"}"},
        {"role": "user", "content": "drop the report, keep the log"},
    ]
    stripped = chat_template_str(tok, messages, True, preserve_thinking=False)
    kept = chat_template_str(tok, messages, True, preserve_thinking=True)
    assert "hidden prior reasoning" not in stripped
    assert "hidden prior reasoning" in kept
    assert stripped.rstrip().endswith("<think>") or "<think>" in stripped.rsplit("assistant", 1)[-1]


def test_written_artifacts_when_present() -> None:
    if not PROMPTS_PATH.exists():
        pytest.skip("prompts not built yet (run build_v26_onpolicy_dpo.py --build-prompts)")
    prompts = load_jsonl(PROMPTS_PATH)
    assert len(prompts) == 160
    assert MT_VAL_PATH.exists() and len(load_jsonl(MT_VAL_PATH)) == 16
    if POOL_D_PATH.exists():
        pool_d = load_jsonl(POOL_D_PATH)
        assert len(pool_d) == 160
        for row in pool_d:
            blob = json.dumps(row, ensure_ascii=False)
            assert ROLE_WORK_RE.search(blob) is None
            assert think_block(row["chosen"]).strip()
            assert think_block(row["rejected"]).strip()
    if TRAIN_DPO_PATH.exists():
        train = load_jsonl(TRAIN_DPO_PATH)
        assert train
        for row in train:
            assert ROLE_WORK_RE.search(json.dumps(row, ensure_ascii=False)) is None


def test_pool_builders_are_deterministic() -> None:
    jsys = json_system_text()
    a1 = build_pool_a(3, random.Random(42), jsys)
    a2 = build_pool_a(3, random.Random(42), jsys)
    assert a1["messages"] == a2["messages"]
    assert a1["target_text"] == a2["target_text"]
    sys_text, tools = t3_system_and_tools()
    c1 = build_pool_c(5, random.Random(7), sys_text, tools)
    assert strip_think(c1["target_text"])
    assert re.search(r"\(pergunta|\(caso|\(dúvida|\(pedido", c1["messages"][1]["content"])
