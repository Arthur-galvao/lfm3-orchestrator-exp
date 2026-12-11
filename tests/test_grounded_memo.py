"""Tests for the deterministic grounded retriever and the locked held-out user emulation set."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import ROSTER_ID, ROSTER_OOD  # noqa: E402
from src.grounded_memo import (  # noqa: E402
    MAX_WORDS,
    NOT_IN_MEMORY,
    GroundedMemoStore,
    get_default_store,
    recall_for_turn,
)
from src.memo_bridge import is_dead_end_response, run_memo_interview  # noqa: E402

HELDOUT_PATH = ROOT / "data" / "eval_user_emulation_heldout.jsonl"
# LOCKED: changing the held-out set invalidates every number measured on it.
HELDOUT_SHA256 = "e1b9945a3bc85f8e4192f147318cc0bace098fbdafa49b0d609db764c6a24218"


@pytest.fixture(scope="module")
def store() -> GroundedMemoStore:
    return get_default_store()


@pytest.mark.parametrize("query", ["JEPA novidade recente", "JEPA Push-T"])
def test_jepa_retrieves_cc_234(store: GroundedMemoStore, query: str) -> None:
    answer = store.query(query)
    assert answer.startswith("[cc_234 | x_bookmarks]")
    for fact in ("MarcJSchmidt", "100%", "Push-T", "30x menor", "100x mais rápido", "LeWorldModel"):
        assert fact in answer, fact
    assert "não verificado" in answer
    assert "runaway" not in answer.lower()


def test_real_entities_are_grounded(store: GroundedMemoStore) -> None:
    eggroll = store.query("EGGROLL")
    assert eggroll.startswith("[cc_156 | ") and "91%" in eggroll and "GRPO" in eggroll

    helio = store.query("Helio 4B RTX 2060S")
    assert helio.startswith("[hw_college_lab | ")
    for fact in ("15 PCs workers", "INT8", "90-104 tok/s"):
        assert fact in helio

    pc = store.query("RX 7600 VRAM CUDA")
    assert pc.startswith("[hw_alex_pc | ")
    for fact in ("RDNA3", "8 GB", "NÃO há CUDA"):
        assert fact in pc

    assert "~112 tok/s" in store.query("Qual a velocidade do LFM3-1.7B na RX 7600?")
    assert "Joint-KV" in store.query("What does memory say about Multi-Branch Transformers?")
    # Accent and case folding.
    assert store.query("qual hardware existe no LABORATORIO da faculdade?").startswith("[hw_college_lab")


@pytest.mark.parametrize(
    "query",
    [
        "HumanEval-Pro-2027 Helio",
        "LFM3-9B Ultra MMLU-Pro",
        "HyperFlashAttention-v9 arXiv",
        "EGGROLL-v3 405B NeurIPS 2026",
        "MeMo-v5 resultados",
        "RFC 9942",
        "CVE-2027-13028",
        "ROCm 8 na RX 7600",
        "EGGROLL pytorch v4.8.2",
        "TurboLoRA-X9 Zero-VRAM 120B",
        "Recirculation arXiv 2608.17981",
        "receita de bolo de chocolate",
        "como esta o clima hoje",
        "GPU",
        "",
    ],
)
def test_traps_and_unknowns_abstain(store: GroundedMemoStore, query: str) -> None:
    assert store.query(query) == NOT_IN_MEMORY


def test_every_card_summary_is_bounded_and_not_a_false_dead_end(store: GroundedMemoStore) -> None:
    for card in store.cards:
        answer = store._format(card, [], MAX_WORDS)
        assert len(answer.split()) <= MAX_WORDS, card.card_id
        assert card.card_id in answer
        assert not is_dead_end_response(answer), card.card_id
        assert not re.search(r"<\s*/?\s*(think|memo_|tool_call)", answer), card.card_id


def test_deterministic_and_fast(store: GroundedMemoStore) -> None:
    query = "O que o paper EGGROLL diz sobre throughput e GRPO?"
    first = store.query(query)
    assert len(first.split()) <= MAX_WORDS
    started = time.perf_counter()
    for _ in range(50):
        assert store.query(query) == first
    assert (time.perf_counter() - started) / 50 < 0.010
    assert GroundedMemoStore().query(query) == first


def test_missing_card_file_still_serves_hardware_notes(tmp_path: Path) -> None:
    empty = GroundedMemoStore(tmp_path / "absent.jsonl")
    assert len(empty.cards) == 3
    assert empty.query("JEPA Push-T") == NOT_IN_MEMORY


def test_store_plugs_into_memo_interview(store: GroundedMemoStore) -> None:
    replies = iter(["<memo_query>JEPA Push-T</memo_query>", "Segundo a memoria, cc_234."])
    result = run_memo_interview(
        lambda messages: next(replies), store.query, question="JEPA?", enable_lexicon_guard=False
    )
    assert result.memo_trace[0].is_dead_end is False
    assert "cc_234" in result.memo_trace[0].response


# ---------------------------------------------------------------------------
# Mixed-entity hardware recall + natural-sentence concept recall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "quero compilar FlashAttention-3 CUDA nativamente no Windows 11 com RX 7600 8GB e rodar 34B BF16",
        "RX 7600 + FlashAttention-3 + 34B BF16",
        "RX 7600 + Llama 3 70B + CUDA 12.4",
        "RX7600 e rodar um modelo de 34B em BF16",
        "meu PC tem Windows 11 e 16 GB de RAM",
    ],
)
def test_mixed_entity_hardware_queries_recall_local_pc(store: GroundedMemoStore, query: str) -> None:
    answer = store.query(query)
    assert answer.startswith("[hw_alex_pc | ")
    for fact in ("RDNA3", "8 GB"):
        assert fact in answer, fact


def test_mbt_in_natural_pt_sentence(store: GroundedMemoStore) -> None:
    answer = store.query(
        "planejar um piloto comparando Multi-Branch Transformer com scaling "
        "de profundidade no nosso hardware local"
    )
    assert answer.startswith(("[cc_019 |", "[cc_027 |"))
    assert "Joint-KV" in answer


def test_jepa_in_natural_pt_sentence(store: GroundedMemoStore) -> None:
    answer = store.query(
        "planejar um piloto comparando JEPA com scaling de profundidade "
        "no nosso hardware local"
    )
    assert answer.startswith("[cc_234 | ")


@pytest.mark.parametrize(
    "query",
    [
        "Recirculation arXiv:2608.17981",
        "TurboLoRA-X9 ICML 2027",
        "QuantumBench-2027",
        "HumanEval-Pro-2027",
        "LFM3-9B Ultra",
        "EGGROLL-v3 405B",
        "RFC 9942",
    ],
)
def test_fake_paper_benchmark_traps_still_abstain(store: GroundedMemoStore, query: str) -> None:
    assert store.query(query) == NOT_IN_MEMORY


@pytest.mark.parametrize(
    "query",
    [
        "como faco um CLI em Rust com clap?",
        "write a FastAPI websocket server",
    ],
)
def test_ordinary_coding_questions_return_no_noise(store: GroundedMemoStore, query: str) -> None:
    assert store.query(query) == NOT_IN_MEMORY


def test_recall_for_turn_helper(store: GroundedMemoStore) -> None:
    assert store.recall_for_turn("RX 7600 com FlashAttention-3 e 34B BF16").startswith(
        "[hw_alex_pc | "
    )
    assert store.recall_for_turn("como faco um CLI em Rust com clap?") == NOT_IN_MEMORY
    assert recall_for_turn("JEPA Push-T").startswith("[cc_234 | ")


# ---------------------------------------------------------------------------
# Locked held-out user-emulation set
# ---------------------------------------------------------------------------


def _heldout() -> list[dict]:
    return [json.loads(line) for line in HELDOUT_PATH.read_text(encoding="utf-8").splitlines() if line]


def _norm(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def _shingles(text: str, size: int = 8) -> set[str]:
    words = _norm(text).split()
    if len(words) <= size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _user_prompts(value: object) -> list[str]:
    """All user-authored strings in an eval row (messages, turns, question/prompt fields)."""
    found: list[str] = []
    if isinstance(value, dict):
        if value.get("role") == "system" or value.get("role") == "assistant":
            return found
        for key, item in value.items():
            if key in {"content", "user", "prompt", "question", "query"} and isinstance(item, str):
                found.append(item)
            elif key == "turns" and isinstance(item, list):
                found.extend(t for t in item if isinstance(t, str))
                found.extend(_user_prompts(item))
            else:
                found.extend(_user_prompts(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_user_prompts(item))
    return found


def test_heldout_schema_and_lock() -> None:
    normalized = HELDOUT_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(normalized).hexdigest() == HELDOUT_SHA256

    rows = _heldout()
    assert len(rows) == 12
    assert len({r["id"] for r in rows}) == 12
    assert [r["id"][:3] for r in rows] == [f"h{i:02d}" for i in range(1, 13)]
    assert sum(r["mode"] == "chat" for r in rows) == 6
    assert sum(r["mode"] == "orch" for r in rows) == 6
    assert {r["id"][:3] for r in rows if r["needs_memo"]} == {"h03", "h04", "h11"}
    assert sorted(r["id"][:3] for r in rows if r["lang"] == "en") == ["h05", "h08", "h10"]
    for row in rows:
        assert row["id"].endswith(row["mode"])
        assert row["lang"] in {"pt-BR", "en"}
        assert 2 <= len(row["turns"]) <= 4
        assert all(isinstance(t, str) and t.strip() for t in row["turns"])
        assert len(row["expectations"]["turns"]) == len(row["turns"])
        assert row["expectations"]["notes"]
        roster = {"id": ROSTER_ID, "ood": ROSTER_OOD}[row["roster_name"]]
        for turn in row["expectations"]["turns"]:
            assert set(turn.get("required_roles", [])) <= set(roster)
    assert [r["id"][:3] for r in rows if r["roster_name"] == "ood"] == ["h10"]


def test_heldout_has_no_overlap_with_dev_or_other_evals() -> None:
    from scripts.eval_user_emulation import SCENARIOS

    seen: list[str] = [turn for scenario in SCENARIOS for turn in scenario["turns"]]
    assert {s["id"][:3] for s in SCENARIOS} >= {f"u{i:02d}" for i in range(1, 7)}
    others = [
        p
        for p in [*(ROOT / "data").glob("eval_*.jsonl"), *(ROOT / "data" / "v20").glob("*eval*.jsonl")]
        if p != HELDOUT_PATH
    ]
    assert {"eval_immutable_id.jsonl", "eval_immutable_ood.jsonl"} <= {p.name for p in others}
    for path in others:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.extend(_user_prompts(json.loads(line)))
    assert len(seen) > 100

    seen_exact = {_norm(text) for text in seen}
    seen_shingles = {s for text in seen for s in _shingles(text) if len(s.split()) >= 8}
    for row in _heldout():
        for turn in row["turns"]:
            assert _norm(turn) not in seen_exact, (row["id"], turn)
            assert not (_shingles(turn) & seen_shingles), (row["id"], turn)
