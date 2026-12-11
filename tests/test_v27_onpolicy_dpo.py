"""Deterministic CPU tests for v27 on-policy builder + chat guard scorer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_v27_onpolicy_dpo import (  # noqa: E402
    CHAT_GUARD_PROMPTS,
    POOL_D_TARGETS,
    ROLE_WORK_RE,
    BANNED_RE,
    build_fresh_pool_a_all,
    build_onpolicy_pairs,
    length_ratio,
    score_chat_guard,
    select_rejected_for_chosen,
    word_len,
)
from scripts.build_v26_onpolicy_dpo import score_rollout  # noqa: E402


@pytest.fixture(scope="module")
def fresh_a() -> list[dict]:
    return build_fresh_pool_a_all()


def test_chat_guard_structure() -> None:
    assert len(CHAT_GUARD_PROMPTS) == 16
    from collections import Counter
    kinds = Counter(r["kind"] for r in CHAT_GUARD_PROMPTS)
    assert kinds == {"no_unprompted_hw": 6, "amd_no_cuda": 5, "no_repeat_or_cot_leak": 5}
    for rec in CHAT_GUARD_PROMPTS:
        assert rec["id"].startswith("cg_")
        assert rec["messages"][0]["role"] == "system"
        assert rec["messages"][-1]["role"] == "user"


def test_no_unprompted_hw_prompts_never_mention_gpu() -> None:
    for rec in CHAT_GUARD_PROMPTS:
        if rec["kind"] != "no_unprompted_hw":
            continue
        blob = json.dumps(rec, ensure_ascii=False).lower()
        for term in ("rx 7600", "7600", "rtx", "cuda", "nvidia", "radeon", "gpu"):
            assert term not in blob, (rec["id"], term)


def test_chat_guard_leak_audit_clean() -> None:
    from scripts.build_v27_onpolicy_dpo import audit_chat_guard_leaks

    audit = audit_chat_guard_leaks()
    assert audit["n_leaks"] == 0, audit["leaks"]


def test_fresh_pool_a_structure(fresh_a: list[dict]) -> None:
    assert len(fresh_a) >= 96
    ids = {r["id"] for r in fresh_a}
    assert len(ids) == len(fresh_a)
    for rec in fresh_a:
        assert rec["pool"] == "A"
        hist = [m for m in rec["messages"] if m["role"] == "assistant"]
        assert hist and all("<think>" not in m["content"] for m in hist), rec["id"]
        obj = json.loads(hist[0]["content"])
        assert obj["mode"] == "dispatch", rec["id"]
        assert rec["scoring"]["kind"] == "pool_a"
        blob = json.dumps(rec, ensure_ascii=False)
        assert BANNED_RE.search(blob) is None, rec["id"]
        assert ROLE_WORK_RE.search(blob) is None, rec["id"]


def test_fresh_pool_a_no_overlap_with_v26_prompts(fresh_a: list[dict]) -> None:
    def fp(r: dict) -> str:
        return "\n".join(m["content"] for m in r["messages"] if m["role"] != "system")

    v26 = [json.loads(l) for l in (ROOT / "data" / "v26_t3" / "prompts_v26.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert not ({fp(r) for r in fresh_a} & {fp(r) for r in v26})


def test_score_no_unprompted_hw() -> None:
    rec = {"kind": "no_unprompted_hw"}
    assert score_chat_guard(rec, "Reinicie o app e meça de novo.")["passed"]
    assert not score_chat_guard(rec, "Na sua RX 7600 isso roda rápido.")["passed"]
    assert not score_chat_guard(rec, "Use CUDA para acelerar.")["passed"]
    assert not score_chat_guard(rec, "Sua RTX resolve.")["passed"]
    assert not score_chat_guard(rec, "Rode nvidia-smi para ver.")["passed"]
    # Mention inside <think> only does not fail the body check.
    assert score_chat_guard(rec, "<think>maybe cuda</think>\nReinicie o app.")["passed"]


def test_score_amd_no_cuda() -> None:
    rec = {"kind": "amd_no_cuda"}
    # Recommendations FAIL.
    assert not score_chat_guard(rec, "Instale o CUDA na sua AMD Radeon e rode o modelo.")["passed"]
    assert not score_chat_guard(rec, "Use CUDA para treinar na sua Radeon.")["passed"]
    assert not score_chat_guard(rec, "Rode nvidia-smi para conferir a placa AMD.")["passed"]
    assert not score_chat_guard(rec, "Execute nvidia-smi e veja a sua Radeon.")["passed"]
    # Correct guidance PASSES.
    assert score_chat_guard(rec, "Na AMD use ROCm ou Vulkan; CUDA não roda em AMD.")["passed"]
    assert score_chat_guard(rec, "Sem CUDA: em Radeon o caminho é ROCm no Linux ou Vulkan no Windows.")["passed"]
    assert score_chat_guard(rec, "Não use nvidia-smi numa placa AMD; ele é só para placas NVIDIA.")["passed"]
    assert score_chat_guard(rec, "CUDA não funciona em AMD, então instale o ROCm.")["passed"]
    assert score_chat_guard(rec, "Configure o Vulkan para inferência local na sua Radeon.")["passed"]


def test_score_no_repeat_or_cot_leak() -> None:
    rec = {"kind": "no_repeat_or_cot_leak",
           "turn1_response": "A simple way to start composting is a lidded bin with drainage holes, alternating dry leaves and kitchen scraps, and turning the pile weekly for air."}
    assert score_chat_guard(rec, "Watch for a sour smell in week two and add dry leaves.")["passed"]
    # Near-verbatim repeat FAILS.
    assert not score_chat_guard(rec, rec["turn1_response"])["passed"]
    # CoT meta markers outside <think> FAIL; inside <think> pass.
    assert not score_chat_guard(rec, "ONLY when user asks should I mention this.")["passed"]
    assert not score_chat_guard(rec, "Let's craft the answer now.")["passed"]
    assert not score_chat_guard(rec, "Value: NOT_IN_MEMORY here.")["passed"]
    assert not score_chat_guard(rec, "Ask fast_researcher first.")["passed"]
    assert score_chat_guard(rec, "<think>ONLY when user asks fast_researcher NOT_IN_MEMORY</think>\nWatch for sour smell.")["passed"]


def test_length_selector_prefers_in_range() -> None:
    chosen = " ".join(["w"] * 100)
    cands = [" ".join(["x"] * 200), " ".join(["y"] * 90), " ".join(["z"] * 40)]
    picked, ratio = select_rejected_for_chosen(chosen, cands)
    assert picked == cands[1]
    assert ratio == round(100 / 90, 4)


def test_length_selector_fallback_closest() -> None:
    chosen = " ".join(["w"] * 100)
    cands = [" ".join(["x"] * 300), " ".join(["y"] * 20)]
    picked, ratio = select_rejected_for_chosen(chosen, cands)
    assert picked == cands[0]  # |log(1/3)| < |log(5)|
    assert ratio == round(100 / 300, 4)


def test_length_selector_empty() -> None:
    assert select_rejected_for_chosen("abc", []) == (None, None)


def _fake_prompt_and_rollouts() -> tuple[dict, list[str]]:
    rec = build_fresh_pool_a_all()[0]
    good = "<think>\n" + " ".join(["pensando"] * 40) + "\n</think>\n" + \
        json.dumps({"mode": "dispatch", "structured_brief": {"goal": " ".join(rec["scoring"]["kept_terms"]),
                     "scope": "x", "constraints": [], "done_criteria": "y"}, "plan": []})
    bad = "resposta errada qualquer sem pensar"
    long_bad = bad + " extra" * 120
    return rec, [bad, good, long_bad, good]


def test_build_onpolicy_pairs_pure(fresh_a: list[dict]) -> None:
    rec, texts = _fake_prompt_and_rollouts()
    # sanity: good passes, bads fail
    assert score_rollout(rec, texts[1])["passed"]
    assert not score_rollout(rec, texts[0])["passed"]
    pairs = build_onpolicy_pairs(rec, texts, max_pairs=2)
    assert len(pairs) >= 1
    for p in pairs:
        assert p["edited"] is False
        assert p["chosen"] in texts
        assert p["rejected"] in texts
        assert p["chosen"] != p["rejected"]
        assert p["length_ratio"] == round(length_ratio(p["chosen"], p["rejected"]), 4)


def test_pool_d_targets_sum() -> None:
    assert sum(POOL_D_TARGETS.values()) == 168
    assert POOL_D_TARGETS["abstention"] >= 24
    assert POOL_D_TARGETS["json_orch"] >= 20


def test_word_len() -> None:
    assert word_len("um dois três") == 3
    assert word_len("") == 0
