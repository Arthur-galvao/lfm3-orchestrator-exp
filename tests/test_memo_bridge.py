"""Deterministic CPU-only tests for the MeMo Executive <-> Memory runtime bridge."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.memo_bridge import (  # noqa: E402
    DEAD_END_MESSAGE,
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    EXEC_CHAT_SYSTEM_PROMPT,
    MEMO_EXEC_INSTRUCTION,
    MEMO_SYSTEM_PROMPT,
    DualLfm3ServerManager,
    build_orch_memo_system_prompt,
    check_dual_lfm3_vram_budget,
    detect_fabricated_memo_response,
    extract_memo_queries,
    is_dead_end_response,
    load_corpus_lexicon,
    run_memo_interview,
    sanitize_visible_answer,
    strip_memo_tags,
    strip_think_blocks,
)


def test_extract_memo_queries_ignores_think_blocks() -> None:
    text = (
        "<think><memo_query>secret inside reasoning</memo_query></think>"
        "<memo_query> who is Ana? </memo_query>\n"
        '<memo_query stage="grounding">where does she work?</memo_query>'
    )
    assert extract_memo_queries(text) == ["who is Ana?", "where does she work?"]
    assert extract_memo_queries("<think><memo_query>hidden</memo_query>") == []
    assert extract_memo_queries("<think>plain reasoning</think>no memory needed") == []


def test_strip_memo_tags_and_dead_end_markers() -> None:
    text = (
        "<think>raciocínio</think>"
        '<memo_query>pergunta</memo_query><memo_response status="dead_end">'
        "NÃO TENHO ESSA INFORMAÇÃO NA MEMÓRIA</memo_response>resposta final"
    )
    assert strip_memo_tags(text) == "<think>raciocínio</think>resposta final"
    for marker in (
        "NOT_IN_MEMORY",
        "I don't know",
        "not found in memory",
        "Não tenho essa informação na memória",
        '<memo_response status="dead_end">x</memo_response>',
    ):
        assert is_dead_end_response(marker), marker
    assert not is_dead_end_response("Ana trabalha na ACME.")
    assert not is_dead_end_response("")


def test_zero_query_pass_through_never_calls_memo() -> None:
    exec_calls = 0

    def exec_fn(messages: list[dict[str, str]]) -> str:
        nonlocal exec_calls
        exec_calls += 1
        assert messages[-1]["role"] == "user"
        return "<think>direto</think>Resposta direta."

    def memo_fn(query: str, stage_hint: str) -> str:
        pytest.fail(f"memo_fn should not be called ({query!r}, {stage_hint!r})")

    result = run_memo_interview(exec_fn, memo_fn, question="Oi")

    assert exec_calls == 1
    assert result.total_memo_queries == 0
    assert result.memo_trace == []
    assert result.final_think == "direto"
    assert result.final_answer == "Resposta direta."
    assert result.hit_dead_end_limit is False


@pytest.mark.parametrize(
    "final_payload",
    [
        "Ana trabalha na ACME no projeto X.",
        json.dumps(
            {
                "mode": "dispatch",
                "structured_brief": {"goal": "Resume Ana", "scope": "memória", "done_criteria": "OK"},
                "plan": [],
            },
            ensure_ascii=False,
        ),
    ],
    ids=["chat", "orch_json"],
)
def test_three_stage_interview_synthesizes_answers(final_payload: str) -> None:
    script = [
        "<think>ground</think><memo_query>Quem é Ana?</memo_query>",
        "<memo_query>Onde Ana trabalha?</memo_query>",
        "<memo_query>Qual projeto da Ana?</memo_query>",
        f"<think>final</think>{final_payload}",
    ]
    exec_calls = 0
    seen_messages: list[list[dict[str, str]]] = []
    memo_calls: list[tuple[str, str]] = []
    stage_answers = {
        "grounding": "Ana é pesquisadora.",
        "entity_pinning": "Ana trabalha na ACME.",
        "answer_seeking": "O projeto é X.",
    }

    def exec_fn(messages: list[dict[str, str]]) -> str:
        nonlocal exec_calls
        seen_messages.append(list(messages))
        out = script[exec_calls]
        exec_calls += 1
        return out

    def memo_fn(query: str, stage_hint: str) -> str:
        memo_calls.append((query, stage_hint))
        return stage_answers[stage_hint]

    result = run_memo_interview(exec_fn, memo_fn, question="Fale sobre Ana")

    assert [stage for _, stage in memo_calls] == ["grounding", "entity_pinning", "answer_seeking"]
    assert [turn.turn for turn in result.memo_trace] == [1, 2, 3]
    assert [turn.stage for turn in result.memo_trace] == [
        "grounding",
        "entity_pinning",
        "answer_seeking",
    ]
    assert all(not turn.is_dead_end for turn in result.memo_trace)
    assert all(turn.wall_s >= 0.0 for turn in result.memo_trace)
    assert result.total_memo_queries == 3
    assert result.hit_dead_end_limit is False
    assert result.final_think == "final"
    assert result.final_answer == final_payload
    assert exec_calls == 4
    # Respostas de memória são injetadas no turno seguinte do Executive.
    assert any("memo_response" in msg["content"] for msg in seen_messages[2])
    if final_payload.startswith("{"):
        assert json.loads(result.final_answer)["mode"] == "dispatch"


def test_dead_end_threshold_forces_honest_final_answer() -> None:
    script = [
        "<memo_query>pergunta 1</memo_query>",
        "<memo_query>pergunta 2</memo_query>",
        "<think>parei</think>Não tenho essa informação na memória; respondo com honestidade.",
    ]
    exec_calls = 0
    last_messages: list[dict[str, str]] = []

    def exec_fn(messages: list[dict[str, str]]) -> str:
        nonlocal exec_calls, last_messages
        last_messages = list(messages)
        out = script[exec_calls]
        exec_calls += 1
        return out

    memo_calls = 0

    def memo_fn(query: str, stage_hint: str) -> str:
        nonlocal memo_calls
        memo_calls += 1
        return "NOT_IN_MEMORY"

    result = run_memo_interview(exec_fn, memo_fn, question="X?", dead_end_threshold=2)

    assert memo_calls == 2
    assert exec_calls == 3
    assert result.total_memo_queries == 2
    assert all(turn.is_dead_end for turn in result.memo_trace)
    assert result.hit_dead_end_limit is True
    assert "honestidade" in result.final_answer
    assert any(
        'status="dead_end"' in msg["content"] and "fast_researcher" in msg["content"]
        for msg in last_messages
    )


def test_duplicate_query_guard_stops_loop() -> None:
    script = [
        "<memo_query>Same Question?</memo_query>",
        "<memo_query> same  question? </memo_query>",
        "<think>loop detectado</think>Resposta final sem repetir consulta.",
    ]
    exec_calls = 0
    memo_calls: list[str] = []

    def exec_fn(messages: list[dict[str, str]]) -> str:
        nonlocal exec_calls
        out = script[exec_calls]
        exec_calls += 1
        return out

    def memo_fn(query: str, stage_hint: str) -> str:
        memo_calls.append(query)
        return "achei a resposta"

    result = run_memo_interview(exec_fn, memo_fn, question="X?", max_memo_turns=3)

    assert memo_calls == ["Same Question?"]
    assert exec_calls == 3
    assert result.total_memo_queries == 1
    assert result.hit_dead_end_limit is True
    assert result.final_answer == "Resposta final sem repetir consulta."


def test_dual_lfm3_budget_rejects_inkling_and_builds_flags() -> None:
    snap = {
        "ram_total_gb": 16.0,
        "ram_used_gb": 8.0,
        "ram_free_gb": 8.0,
        "ram_pct": 50.0,
        "vram_dedicated_mb": 800.0,
        "vram_shared_mb": 100.0,
        "llama_server_count": 0,
    }
    with patch("src.memo_bridge.find_inkling_processes", return_value=[]):
        report = check_dual_lfm3_vram_budget(snapshot=snap)
        assert report["ok"] is True
        assert report["free_vram_gb"] == 7.12

        with patch("src.memo_bridge.find_inkling_processes", return_value=[4242]):
            with pytest.raises(RuntimeError, match="Inkling-2-Mini"):
                check_dual_lfm3_vram_budget(snapshot=snap)

    manager = DualLfm3ServerManager(
        server_bin="llama-server.exe",
        exec_model="exec_q8.gguf",
        memo_model="memo_q8.gguf",
        exec_port=8081,
        memo_port=8082,
    )
    exec_cmd = manager.build_exec_cmd()
    memo_cmd = manager.build_memo_cmd()
    assert exec_cmd[exec_cmd.index("-c") + 1] == "32768"
    assert memo_cmd[memo_cmd.index("-c") + 1] == "8192"
    assert "--jinja" in exec_cmd
    assert "--no-reasoning-preserve" in exec_cmd
    assert "--jinja" in memo_cmd
    for cmd in (exec_cmd, memo_cmd):
        assert cmd[cmd.index("-ngl") + 1] == "99"
        assert cmd[cmd.index("-fa") + 1] == "on"
        assert cmd[cmd.index("-np") + 1] == "1"

    assert "LFM3-Exec" in EXEC_CHAT_SYSTEM_PROMPT
    assert "<memo_query>" in EXEC_CHAT_MEMO_SYSTEM_PROMPT
    assert "NOT_IN_MEMORY" in MEMO_SYSTEM_PROMPT
    orch_memo = build_orch_memo_system_prompt()
    assert "<memo_query>" in orch_memo and "fast_researcher" in orch_memo


def test_dual_server_manager_stops_both_servers() -> None:
    class FakeProc:
        def __init__(self) -> None:
            self.exited = False
            self.terminated = False

        def poll(self) -> int | None:
            return 0 if self.exited else None

        def wait(self, timeout: float | None = None) -> int:
            self.exited = True
            return 0

        def terminate(self) -> None:
            self.exited = True
            self.terminated = True

        def kill(self) -> None:
            self.exited = True
            self.terminated = True

    procs: list[FakeProc] = []

    def fake_popen(cmd: list[str], **kwargs: object) -> FakeProc:
        proc = FakeProc()
        procs.append(proc)
        return proc

    manager = DualLfm3ServerManager(
        server_bin="llama-server.exe",
        exec_model="exec_q8.gguf",
        memo_model="memo_q8.gguf",
        exec_port=8081,
        memo_port=8082,
    )
    with (
        patch("src.memo_bridge.check_dual_lfm3_vram_budget", return_value={"ok": True}),
        patch("src.memo_bridge.subprocess.Popen", side_effect=fake_popen),
        patch("src.memo_bridge.hw_guard.count_llama_servers", return_value=0),
    ):
        with manager:
            assert len(procs) == 2
            assert manager.exec_base_url.endswith(":8081/v1")
            assert manager.memo_base_url.endswith(":8082/v1")
        manager.stop()  # idempotent

    assert len(procs) == 2
    assert all(proc.terminated for proc in procs)


def test_selective_memo_prompt_and_lexicon_hallucination_guard() -> None:
    assert "ONLY" in MEMO_EXEC_INSTRUCTION
    assert "NEVER emit <memo_query>" in MEMO_EXEC_INSTRUCTION
    assert "sanity-check" in MEMO_EXEC_INSTRUCTION
    assert MEMO_EXEC_INSTRUCTION in EXEC_CHAT_MEMO_SYSTEM_PROMPT
    assert MEMO_EXEC_INSTRUCTION in build_orch_memo_system_prompt()

    lexicon = load_corpus_lexicon()
    assert len(lexicon) > 100

    # Real v1 hallucinations not in corpus must be caught
    hallucinations = [
        ("Qual a CVE do bug?", "Foi corrigido na CVE-2027-13028."),
        ("Como usar Rune?", "Instale a crate vc_rune_kit no Cargo.toml."),
        ("Qual flag de cache?", "Ative QUERY_ONLY_CACHE para reduzir VRAM."),
        ("Qual ferramenta?", "Use PromptToGo para exportar prompts."),
        ("Qual rede social?", "Poste direto no OnlySocial."),
        ("Qual kernel?", "Ative HyperFlash no servidor."),
        ("Qual RFC define isso?", "Conforme a RFC 9942, o header e obrigatorio."),
    ]
    for query, resp in hallucinations:
        flagged, reason = detect_fabricated_memo_response(query, resp, lexicon)
        assert flagged is True, (query, resp)
        assert reason, (query, resp)

    # SmartNIC is caught when absent from lexicon (present in real concept_cards.jsonl)
    flagged_sn, reason_sn = detect_fabricated_memo_response(
        "Qual placa de rede?", "Configure o offload via SmartNIC.", frozenset({"sqlite", "fts5"})
    )
    assert flagged_sn is True and reason_sn == "fabricated_entity:SmartNIC"

    # Real valid MeMo answers must NOT be flagged
    valid_cases = [
        ("Como indexar memoria local?", "Use SQLite com FTS5 e BM25 para busca rapida local."),
        ("Onde ficam os servidores MCP?", "Os servidores ficam na pasta ./servers do projeto."),
        ("Como carregar LFM3?", "Passe trust_remote_code=True no AutoTokenizer e AutoModel."),
        ("Qual a diferenca entre EGGROLL e DPO?", "EGGROLL usa evolucao sem gradientes enquanto DPO otimiza pares."),
    ]
    for query, resp in valid_cases:
        flagged, reason = detect_fabricated_memo_response(query, resp, lexicon)
        assert flagged is False, (query, resp, reason)

    # Wired into run_memo_interview: fabricated response becomes dead_end + records guard_reason
    script = [
        "<think>check</think><memo_query>Qual a CVE?</memo_query>",
        "<think>honest</think>Nao tenho essa informacao na memoria.",
    ]
    idx = 0

    def exec_fn(messages: list[dict[str, str]]) -> str:
        nonlocal idx
        out = script[idx]
        idx += 1
        return out

    result = run_memo_interview(
        exec_fn,
        lambda q, s: "A vulnerabilidade e CVE-2027-13028 no modulo vc_rune_kit.",
        question="Qual a CVE?",
        dead_end_threshold=1,
        corpus_lexicon=lexicon,
    )
    assert result.total_memo_queries == 1
    assert result.memo_trace[0].is_dead_end is True
    assert result.memo_trace[0].response == DEAD_END_MESSAGE
    assert result.memo_trace[0].guard_reason.startswith("fabricated_cve:")
    assert result.hit_dead_end_limit is True


def _scripted(replies: list[str], seen: list[list[dict[str, str]]]):
    def exec_fn(messages: list[dict[str, str]]) -> str:
        seen.append(list(messages))
        return replies[len(seen) - 1]

    return exec_fn


@pytest.mark.parametrize(
    ("raw", "visible"),
    [
        ("<think>a</think>fato", "fato"),
        ("<THINK >a\nb</think> fato", "fato"),
        ("raciocinio pre-aberto</think>fato", "fato"),
        ("fato<think>cortado no meio", "fato"),
        ("<think>so raciocinio", ""),
    ],
)
def test_strip_think_blocks(raw: str, visible: str) -> None:
    assert strip_think_blocks(raw) == visible


def test_memo_think_never_reaches_executive() -> None:
    seen: list[list[dict[str, str]]] = []
    result = run_memo_interview(
        _scripted(["<memo_query>Quem e Ana?</memo_query>", "Ana e pesquisadora."], seen),
        # Reasoning mentions an abstention marker: it must not turn a real answer into a dead end.
        lambda q, s: "<think>SEGREDO: se nao achar, NOT_IN_MEMORY</think>Ana e pesquisadora.",
        question="Ana?",
        enable_lexicon_guard=False,
    )
    injected = seen[1][-1]["content"]
    assert '<memo_response status="ok">Ana e pesquisadora.</memo_response>' in injected
    assert "SEGREDO" not in injected and "<think>" not in injected
    assert result.memo_trace[0].response == "Ana e pesquisadora."
    assert result.memo_trace[0].is_dead_end is False


def test_memo_reply_that_is_only_think_is_a_dead_end() -> None:
    seen: list[list[dict[str, str]]] = []
    result = run_memo_interview(
        _scripted(["<memo_query>x?</memo_query>", "Nao sei."], seen),
        lambda q, s: "<think>cortado",
        question="x?",
    )
    assert result.memo_trace[0].is_dead_end is True
    assert result.memo_trace[0].response == DEAD_END_MESSAGE


@pytest.mark.parametrize(
    "leak",
    [
        "<memo_query>ainda quero consultar</memo_query>",
        "<memo_query>sem fechar a tag",
        '<tool_call>{"name": "search"}</tool_call>',
        "<|tool_call_start|>[search(q='x')]<|tool_call_end|>",
    ],
)
def test_tags_only_after_dead_end_triggers_one_clean_fallback(leak: str) -> None:
    seen: list[list[dict[str, str]]] = []
    result = run_memo_interview(
        _scripted(["<memo_query>q1</memo_query>", leak, "<think>ok</think>Resposta limpa."], seen),
        lambda q, s: "NOT_IN_MEMORY",
        question="x?",
        dead_end_threshold=1,
    )
    assert len(seen) == 3
    assert result.final_answer == "Resposta limpa."
    assert result.final_think == "ok"
    assert seen[2][-2] == {"role": "assistant", "content": leak}


def test_persistent_leak_never_shows_raw_tags() -> None:
    seen: list[list[dict[str, str]]] = []
    leak = "<tool_call>{}</tool_call>"
    result = run_memo_interview(
        _scripted([leak, leak], seen), lambda q, s: "", question="x?"
    )
    assert len(seen) == 2  # exactly one forced retry
    assert result.final_answer == DEAD_END_MESSAGE


def test_partial_leak_is_stripped_without_extra_call() -> None:
    seen: list[list[dict[str, str]]] = []
    result = run_memo_interview(
        _scripted(["Resposta util. <tool_call>{}</tool_call>"], seen),
        lambda q, s: "",
        question="x?",
    )
    assert len(seen) == 1
    assert result.final_answer == "Resposta util."
    assert sanitize_visible_answer("a </memo_response> b") == "a  b"
    assert sanitize_visible_answer("use <b>negrito</b>") == "use <b>negrito</b>"
