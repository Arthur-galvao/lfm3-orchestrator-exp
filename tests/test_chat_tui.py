"""Unit tests for the self-managed 3-model TUI chat harness."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.chat_tui import (  # noqa: E402
    MEMO_DEPOSIT_GGUF,
    MODELS,
    ChatState,
    InlineThinkSplitter,
    ModelServerManager,
    TurnRecord,
    build_arg_parser,
    handle_command,
    parse_sse_line,
    pick_free_port,
    render_header,
    resolve_memo_enabled,
    run_turn,
    save_conversation,
)
from src.memo_bridge import (  # noqa: E402
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    EXEC_CHAT_SYSTEM_PROMPT,
    MEMO_SYSTEM_PROMPT,
    MemoTurn,
)


def test_payload_chat_vs_orch_and_generous_limits() -> None:
    st = ChatState(mode="chat")
    assert st.max_tokens == 16384
    assert st.ctx_size == 131072

    p_chat = st.build_payload("lfm3-base", "oi")
    assert p_chat["messages"] == [
        {"role": "system", "content": EXEC_CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": "oi"},
    ]
    assert p_chat["temperature"] == 0.1
    assert p_chat["top_k"] == 50
    assert p_chat["repeat_penalty"] == 1.1
    assert p_chat["max_tokens"] == 16384
    assert p_chat["stream"] is True

    st.mode = "orch"
    p_orch = st.build_payload("lfm3-v6-gen5", "cria um site")
    assert len(p_orch["messages"]) == 2
    assert p_orch["messages"][0]["role"] == "system"
    assert p_orch["messages"][1] == {"role": "user", "content": "cria um site"}


def test_model_server_manager_cmd_and_free_port() -> None:
    port = pick_free_port()
    assert 1024 <= port <= 65535

    mgr = ModelServerManager(ctx_size=131072, threads=8)
    cmd = mgr.build_server_cmd("lfm3-v6-gen5", port)
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "131072"
    assert "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "99"
    assert "-fa" in cmd and cmd[cmd.index("-fa") + 1] == "on"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == str(port)
    assert "--alias" in cmd and cmd[cmd.index("--alias") + 1] == "lfm3-v6-gen5"


def test_parse_sse_line_reasoning_content_and_done() -> None:
    chunk = {
        "choices": [{"delta": {"reasoning_content": "pensando...", "content": ""}}],
    }
    ev = parse_sse_line("data: " + json.dumps(chunk))
    assert ev is not None
    assert ev.reasoning == "pensando..."
    assert ev.content == ""
    assert not ev.done

    ev_done = parse_sse_line("data: [DONE]")
    assert ev_done is not None and ev_done.done is True
    assert parse_sse_line(": keep-alive") is None


def test_inline_think_splitter_handles_split_tags() -> None:
    sp = InlineThinkSplitter()
    t1, c1 = sp.feed("<thi")
    t2, c2 = sp.feed("nk>abc</th")
    t3, c3 = sp.feed("ink>ola!")
    t4, c4 = sp.flush()
    assert t1 + t2 + t3 + t4 == "abc"
    assert c1 + c2 + c3 + c4 == "ola!"


def test_commands_switch_unload_max_mode_and_clear(tmp_path: Path) -> None:
    console = Console(file=io.StringIO(), force_terminal=False)
    st = ChatState(chats_dir=tmp_path)
    mgr = ModelServerManager(external_url="http://127.0.0.1:9999/v1")
    st.histories["lfm3-v6-gen5"].append({"role": "user", "content": "a"})
    st.histories["lfm3-base"].append({"role": "user", "content": "b"})

    assert st.model_id == "lfm3-exec-v21"

    ex, all_p = handle_command(console, st, mgr, "/2")
    assert not ex and all_p is None and st.model_id == "lfm3-exec-v22-evolved"

    ex, all_p = handle_command(console, st, mgr, "/8")
    assert not ex and all_p is None and st.model_id == "lfm3-base"
    assert mgr.active_model_id == "lfm3-base"

    handle_command(console, st, mgr, "/clear")
    assert st.histories["lfm3-base"] == []
    assert len(st.histories["lfm3-v6-gen5"]) == 1

    handle_command(console, st, mgr, "/max 4096")
    assert st.max_tokens == 4096

    handle_command(console, st, mgr, "/mode")
    assert st.mode == "orch"

    handle_command(console, st, mgr, "/unload")
    assert mgr.active_model_id is None

    ex, all_p = handle_command(console, st, mgr, "/all teste")
    assert not ex and all_p == "teste"

    ex, _ = handle_command(console, st, mgr, "/quit")
    assert ex is True


def test_clear_and_quit_save_markdown_transcripts(tmp_path: Path) -> None:
    out = io.StringIO()
    console = Console(file=out, force_terminal=False)
    st = ChatState(chats_dir=tmp_path)
    mgr = ModelServerManager(external_url="http://127.0.0.1:9999/v1")

    # Empty /clear and /quit produce no files.
    handle_command(console, st, mgr, "/clear")
    assert list(tmp_path.glob("*.md")) == []

    # Record turns on two models, including triple-backticks inside <think>.
    st.transcripts["lfm3-v6-gen5"].append(
        TurnRecord(
            timestamp="07:35:01",
            mode="chat",
            user="oi v6",
            reasoning="pensei com ```py\nprint(1)\n``` dentro",
            content="ola do v6",
            stat="40 tok @ 80.0 tok/s | prompt 12t | 0.50s",
        )
    )
    st.histories["lfm3-v6-gen5"].extend(
        [{"role": "user", "content": "oi v6"}, {"role": "assistant", "content": "ola do v6"}]
    )
    st.transcripts["lfm3-base"].append(
        TurnRecord(
            timestamp="07:35:10",
            mode="orch",
            user="oi base",
            reasoning="raciocinio base",
            content="ola da base",
            stat="55 tok @ 75.0 tok/s | prompt 500t | 0.75s",
        )
    )
    st.histories["lfm3-base"].extend(
        [{"role": "user", "content": "oi base"}, {"role": "assistant", "content": "ola da base"}]
    )

    # /save writes snapshot without clearing.
    handle_command(console, st, mgr, "/save")
    manual_files = list(tmp_path.glob("*_session_manual.md"))
    assert len(manual_files) == 1
    assert len(st.transcripts["lfm3-v6-gen5"]) == 1
    assert len(st.transcripts["lfm3-base"]) == 1

    # /clear on active model (v6) saves only v6 and clears only v6.
    handle_command(console, st, mgr, "/v6")
    handle_command(console, st, mgr, "/clear")
    clear_files = list(tmp_path.glob("*_lfm3-v6-gen5_clear.md"))
    assert len(clear_files) == 1
    clear_text = clear_files[0].read_text(encoding="utf-8")
    assert "oi v6" in clear_text and "ola do v6" in clear_text
    assert "````text" in clear_text  # fence escaped safely around ```py
    assert "oi base" not in clear_text
    assert st.transcripts["lfm3-v6-gen5"] == []
    assert st.histories["lfm3-v6-gen5"] == []
    assert len(st.transcripts["lfm3-base"]) == 1

    # /quit saves only the remaining unsaved model (base) and clears it so no duplicate save occurs.
    ex, _ = handle_command(console, st, mgr, "/quit")
    assert ex is True
    quit_files = list(tmp_path.glob("*_lfm3-base_quit.md"))
    assert len(quit_files) == 1
    quit_text = quit_files[0].read_text(encoding="utf-8")
    assert "oi base" in quit_text and "ola da base" in quit_text
    assert "oi v6" not in quit_text
    assert save_conversation(st, reason="quit") is None


def test_memo_command_missing_gguf_refuses_gracefully(tmp_path: Path) -> None:
    out = io.StringIO()
    console = Console(file=out, force_terminal=False)
    missing = tmp_path / "nonexistent_memo_deposit_v1_q8_0.gguf"
    st = ChatState(chats_dir=tmp_path, memo_gguf=missing, memo_enabled=False, memo_backend="neural")
    mgr = ModelServerManager(
        external_url="http://127.0.0.1:9999/v1",
        external_memo_url="http://127.0.0.1:9998/v1",
    )

    assert MEMO_DEPOSIT_GGUF.name == "memo_deposit_v3_q8_0.gguf"
    assert st.memo_enabled is False

    ex, all_p = handle_command(console, st, mgr, "/memo on")
    assert not ex and all_p is None
    assert st.memo_enabled is False
    text = out.getvalue()
    assert "ainda nao foi exportado" in text
    assert "OFF" in text

    # Toggling /memo when GGUF is missing also stays OFF safely.
    handle_command(console, st, mgr, "/memo")
    assert st.memo_enabled is False


def test_memo_command_on_off_toggle_status_and_server_cmd(tmp_path: Path) -> None:
    out = io.StringIO()
    console = Console(file=out, force_terminal=False)
    dummy_gguf = tmp_path / "memo_deposit_v1_q8_0.gguf"
    dummy_gguf.write_bytes(b"GGUF")

    st = ChatState(chats_dir=tmp_path, memo_gguf=dummy_gguf, memo_enabled=False, memo_backend="neural")
    mgr = ModelServerManager(
        external_url="http://127.0.0.1:9999/v1",
        external_memo_url="http://127.0.0.1:9998/v1",
    )

    cmd = mgr.build_memo_server_cmd(dummy_gguf, 18081)
    assert "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "99"
    assert "-fa" in cmd and cmd[cmd.index("-fa") + 1] == "on"
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "4096"
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "1"
    assert "--jinja" in cmd
    assert "--temp" in cmd and cmd[cmd.index("--temp") + 1] == "0.0"

    handle_command(console, st, mgr, "/memo on")
    assert st.memo_enabled is True
    assert mgr.memo_gguf_active == dummy_gguf

    handle_command(console, st, mgr, "/memo status")
    status_out = out.getvalue()
    assert "backend: neural" in status_out
    assert "ON" in status_out
    assert "presente" in status_out

    # Toggle off via bare /memo
    handle_command(console, st, mgr, "/memo")
    assert st.memo_enabled is False

    # Toggle back on, then explicit /memo off
    handle_command(console, st, mgr, "/memo")
    assert st.memo_enabled is True
    handle_command(console, st, mgr, "/memo off")
    assert st.memo_enabled is False
    assert mgr.memo_gguf_active is None


def test_save_conversation_includes_memo_trace(tmp_path: Path) -> None:
    st = ChatState(chats_dir=tmp_path)
    st.transcripts["lfm3-stage2-v13-a50"].append(
        TurnRecord(
            timestamp="21:30:00",
            mode="orch",
            user="Qual o hardware do lab?",
            reasoning="Consultei a memoria e consolidei.",
            content="O lab tem 16 PCs com RTX 2060 SUPER 8 GB.",
            stat="MeMo 2q | 0.42s",
            memo_trace=[
                MemoTurn(
                    turn=1,
                    stage="grounding",
                    query="Qual hardware existe no lab da faculdade?",
                    response="16 PCs com RTX 2060 SUPER 8 GB e i5-9400F.",
                    is_dead_end=False,
                    wall_s=0.12,
                ),
                MemoTurn(
                    turn=2,
                    stage="entity_pinning",
                    query="Qual o IP exato do servidor chefe?",
                    response="NOT_IN_MEMORY",
                    is_dead_end=True,
                    wall_s=0.08,
                ),
            ],
        )
    )

    saved = save_conversation(st, reason="manual", model_ids=["lfm3-stage2-v13-a50"])
    assert saved is not None
    md = saved.read_text(encoding="utf-8")
    assert "**MeMo Deposit (2 consulta(s)):**" in md
    assert "**[grounding]** (ok, 0.12s)" in md
    assert "Qual hardware existe no lab da faculdade?" in md
    assert "16 PCs com RTX 2060 SUPER 8 GB e i5-9400F." in md
    assert "**[entity_pinning]** (dead_end, 0.08s)" in md
    assert "NOT_IN_MEMORY" in md
    assert "O lab tem 16 PCs com RTX 2060 SUPER 8 GB." in md


def test_run_turn_memo_interview_mocked(tmp_path: Path, monkeypatch) -> None:
    import scripts.chat_tui as chat_tui

    out = io.StringIO()
    console = Console(file=out, force_terminal=False, width=120)
    dummy_gguf = tmp_path / "memo_deposit_v1_q8_0.gguf"
    dummy_gguf.write_bytes(b"GGUF")

    st = ChatState(chats_dir=tmp_path, memo_enabled=True, memo_gguf=dummy_gguf, memo_backend="neural")
    mgr = ModelServerManager(
        external_url="http://127.0.0.1:9999/v1",
        external_memo_url="http://127.0.0.1:9998/v1",
    )

    exec_calls = {"n": 0}

    def fake_complete_chat(base_url: str, payload: dict) -> str:
        if base_url == "http://127.0.0.1:9999/v1":
            assert payload["messages"][0]["content"] == EXEC_CHAT_MEMO_SYSTEM_PROMPT
            exec_calls["n"] += 1
            if exec_calls["n"] == 1:
                return "<think>Preciso consultar a memoria.</think>\n<memo_query>Qual GPU o Alex usa em casa?</memo_query>"
            return "<think>Memoria confirmou RX 7600.</think>\nAlex usa uma AMD Radeon RX 7600 de 8 GB."
        if base_url == "http://127.0.0.1:9998/v1":
            assert payload["temperature"] == 0.0
            assert payload["messages"][0]["content"] == MEMO_SYSTEM_PROMPT
            assert payload["messages"][1]["content"] == "Qual GPU o Alex usa em casa?"
            return "<think>LEAKED_MEMO_THOUGHT</think>AMD Radeon RX 7600 8 GB VRAM (RDNA3)."
        raise AssertionError(f"Unexpected base_url: {base_url}")

    monkeypatch.setattr(chat_tui, "complete_chat", fake_complete_chat)

    run_turn(console, st, mgr, 0, "Qual GPU tenho em casa?")

    rendered = out.getvalue()
    assert "MeMo Deposit" in rendered
    assert "3-stage interview" in rendered
    assert "grounding" in rendered
    assert "Qual GPU o Alex usa em casa?" in rendered
    assert "AMD Radeon RX 7600 8 GB VRAM (RDNA3)." in rendered
    assert "Alex usa uma AMD Radeon RX 7600 de 8 GB." in rendered

    mid = st.model_id
    assert len(st.transcripts[mid]) == 1
    rec = st.transcripts[mid][0]
    assert len(rec.memo_trace) == 1
    assert rec.memo_trace[0].stage == "grounding"
    assert rec.memo_trace[0].is_dead_end is False
    assert rec.memo_trace[0].response == "AMD Radeon RX 7600 8 GB VRAM (RDNA3)."
    assert "LEAKED_MEMO_THOUGHT" not in rendered
    assert rec.content == "Alex usa uma AMD Radeon RX 7600 de 8 GB."
    assert len(st.histories[mid]) == 2


@pytest.mark.parametrize(
    ("argv", "backend", "enabled"),
    [
        ([], "grounded", True),
        (["--memo"], "grounded", True),
        (["--no-memo"], "grounded", False),
        (["--memo-backend", "neural"], "neural", False),
        (["--memo-backend", "neural", "--memo"], "neural", True),
    ],
)
def test_cli_memory_defaults(argv: list[str], backend: str, enabled: bool) -> None:
    args = build_arg_parser().parse_args(argv)
    assert args.memo_backend == backend
    assert resolve_memo_enabled(args) is enabled


def test_grounded_memory_is_default_and_switchable(tmp_path: Path) -> None:
    out = io.StringIO()
    console = Console(file=out, force_terminal=False, width=250)
    st = ChatState(chats_dir=tmp_path)
    mgr = ModelServerManager(
        external_url="http://127.0.0.1:9999/v1",
        external_memo_url="http://127.0.0.1:9998/v1",
    )
    assert (st.memo_enabled, st.memo_backend, st.memo_mode) == (True, "grounded", "grounded")
    assert "MeMo-v3 neural" in MODELS[0][1]  # published scores are attributed to the neural setup

    def header() -> str:
        buf = io.StringIO()
        Console(file=buf, force_terminal=False, width=400).print(render_header(st, mgr))
        return buf.getvalue()

    assert "mem:grounded" in header() and "memo: grounded" in header()
    handle_command(console, st, mgr, "/memo off")
    assert st.memo_mode == "off"
    assert "mem:off" in header() and "memo: OFF" in header()
    handle_command(console, st, mgr, "/memo")  # bare toggle restores the last backend
    assert st.memo_mode == "grounded"
    handle_command(console, st, mgr, "/memo status")
    assert "backend: grounded" in out.getvalue()
    assert mgr.memo_gguf_active is None

    # A neural request that cannot be satisfied keeps the grounded memory running.
    st.memo_gguf = tmp_path / "missing.gguf"
    handle_command(console, st, mgr, "/memo neural")
    assert st.memo_mode == "grounded"

    st.memo_gguf = tmp_path / "memo.gguf"
    st.memo_gguf.write_bytes(b"GGUF")
    handle_command(console, st, mgr, "/memo neural")
    assert st.memo_mode == "neural"
    handle_command(console, st, mgr, "/memo grounded")
    assert st.memo_mode == "grounded"
    assert mgr.memo_gguf_active is None


def test_run_turn_grounded_uses_one_server_and_hides_tags(tmp_path: Path, monkeypatch) -> None:
    import scripts.chat_tui as chat_tui

    out = io.StringIO()
    console = Console(file=out, force_terminal=False, width=200)
    st = ChatState(chats_dir=tmp_path)
    mgr = ModelServerManager(external_url="http://127.0.0.1:9999/v1")
    monkeypatch.setattr(
        mgr, "ensure_memo", lambda *a, **k: pytest.fail("grounded memory must not start a server")
    )
    replies = [
        "<memo_query>RX 7600 VRAM CUDA</memo_query>",
        "<tool_call>{}</tool_call>",
        "<think>ok</think>A RX 7600 tem 8 GB e nao tem CUDA.",
    ]

    def fake_complete_chat(base_url: str, payload: dict) -> str:
        assert base_url == "http://127.0.0.1:9999/v1", "only the Executive server may be called"
        return replies.pop(0)

    monkeypatch.setattr(chat_tui, "complete_chat", fake_complete_chat)
    run_turn(console, st, mgr, 0, "Minha placa tem CUDA?")

    rec = st.transcripts[st.model_id][0]
    assert rec.memo_backend == "grounded"
    assert rec.memo_trace[0].response.startswith("[hw_alex_pc | ")
    assert rec.memo_trace[0].guard_reason == ""
    assert rec.content == "A RX 7600 tem 8 GB e nao tem CUDA."
    assert "<tool_call>" not in out.getvalue()
    assert replies == []


def test_orch_roster_selection() -> None:
    st = ChatState(mode="orch", roster_name="ood")
    system = st.build_messages("lfm3-base", "oi")[0]["content"]
    assert "frontend_polish" in system and "code_implementer" not in system
