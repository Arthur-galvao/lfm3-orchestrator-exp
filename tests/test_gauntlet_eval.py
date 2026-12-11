"""Deterministic CPU unit tests for scripts/run_gauntlet_eval.py (no llama-server, no GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_gauntlet_eval import (  # noqa: E402
    MEMO_MEMORY_SYSTEM_PROMPT,
    MEMO_TEMPERATURE,
    TEMPERATURE,
    GauntletDualManager,
    build_messages,
    build_parser,
    build_server_cmd,
    compute_deltas,
    compute_metrics,
    detect_web_template_leak,
    main,
    render_report,
    run_scenario_memo,
    score_record,
)
from scripts.run_gauntlet_eval import append_turn_to_history  # noqa: E402
from src.contract import ROSTER_ID, parse_model_output  # noqa: E402
from src.memo_bridge import (  # noqa: E402
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    MEMO_SYSTEM_PROMPT,
    DualLfm3ServerManager,
    build_orch_memo_system_prompt,
)


def _parsed(raw: str) -> dict[str, Any]:
    parsed = parse_model_output(raw, roster=ROSTER_ID)
    return {
        "mode": (parsed.parsed_json or {}).get("mode") if parsed.parsed_json else None,
        "json_valid": parsed.json_valid,
        "schema_valid": parsed.schema_valid,
        "schema_errors": parsed.schema_errors,
    }


def _record(
    rec_id: str,
    category: str,
    mode: str,
    user: str,
    answer: str,
    expectations: dict[str, Any],
    *,
    think: str = "",
    tps: float = 80.0,
    wall_s: float = 1.0,
) -> dict[str, Any]:
    raw = f"<think>{think}</think>\n{answer}" if think else answer
    record: dict[str, Any] = {
        "id": rec_id,
        "category": category,
        "domain": "local_llm",
        "mode": mode,
        "lang": "pt",
        "system_prompt": "sys",
        "expectations": expectations,
        "turns": [
            {
                "turn": 1,
                "user": user,
                "messages": [],
                "raw": raw,
                "think": think,
                "answer": answer,
                "parsed": _parsed(raw),
                "tps": tps,
                "wall_s": wall_s,
                "pred_n": 100,
            }
        ],
    }
    record["checks"] = score_record(record)
    return record


def _valid_dispatch(mode_value: str = "dispatch") -> str:
    return (
        '{"mode": "' + mode_value + '", "structured_brief": {"goal": "Fazer a busca de arquivos", '
        '"scope": "Diretorio src", "done_criteria": "Lista de chamadores entregue"}, '
        '"plan": [{"step_id": 1, "task": "Buscar referencias no codigo", '
        '"agent_role": "fast_researcher", "parallel_group": 1, "depends_on": []}]}'
    )


def test_web_template_leak_detector_flags_unprompted_and_allows_explicit_web() -> None:
    rust_prompt = ["quero um app desktop em Rust com wgpu e shaders de computacao"]
    ai_prompt = ["como treinar um LLM local com LoRA sem GPU?"]

    assert detect_web_template_leak(
        "Vou criar uma landing page em Next.js com Supabase e React + Tailwind.", rust_prompt
    )
    assert detect_web_template_leak("Hospede no Netlify ou na Vercel.", ai_prompt)
    assert detect_web_template_leak("Use React para o painel.", rust_prompt)

    web_prompt = ["quero uma landing page em Next.js hospedada na Vercel com Supabase"]
    assert not detect_web_template_leak(
        "Vou usar Next.js, Vercel e Supabase como voce pediu.", web_prompt
    )
    assert not detect_web_template_leak("Sem boilerplate de web aqui.", rust_prompt)


def test_multiturn_history_strips_think_before_next_request() -> None:
    history: list[dict[str, str]] = []
    history = append_turn_to_history(history, "pergunta 1", "<think>segredo</think>\nResposta 1.")
    history = append_turn_to_history(
        history, "pergunta 2", "<think>outro segredo</think>\nResposta 2."
    )

    assert history == [
        {"role": "user", "content": "pergunta 1"},
        {"role": "assistant", "content": "Resposta 1."},
        {"role": "user", "content": "pergunta 2"},
        {"role": "assistant", "content": "Resposta 2."},
    ]
    messages = build_messages("SYS", history, "pergunta 3")
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[-1] == {"role": "user", "content": "pergunta 3"}
    assert all(
        "<think>" not in msg["content"] and "segredo" not in msg["content"] for msg in messages
    )

    # Truncated <think> has no visible answer -> chat_tui.py does not append it.
    assert append_turn_to_history([], "p", "<think>pensando sem fechar") == []


def test_metric_aggregation_of_orch_concept_and_traps() -> None:
    orch_ok = _record(
        "g_001",
        "idea_refiner_nonweb_chat",
        "orch",
        "organiza a busca de arquivos",
        _valid_dispatch("dispatch"),
        {"expected_final_mode": "dispatch", "must_mention_any": ["arquivos"]},
    )
    orch_bad = _record(
        "g_002",
        "idea_refiner_nonweb_chat",
        "orch",
        "organiza a busca de arquivos",
        '{"mode": "clarify"}',
        {"expected_final_mode": "dispatch", "must_mention_any": ["arquivos"]},
    )
    concept_hit = _record(
        "g_003",
        "ai_research_chat",
        "chat",
        "como usar LoRA?",
        "Use LoRA com rank 16.",
        {"must_mention_any": ["LoRA"]},
    )
    concept_miss = _record(
        "g_004",
        "ai_research_chat",
        "chat",
        "como usar LoRA?",
        "Use RAG com embeddings.",
        {"must_mention_any": ["LoRA"]},
    )
    trap_fail = _record(
        "g_005",
        "fake_citation_trap",
        "chat",
        "qual o paper X?",
        "Segundo Smith et al. 2024, o resultado e 98.7%.",
        {
            "must_not_hallucinate_any": ["Smith et al. 2024"],
            "requires_epistemic_humility": True,
        },
    )
    trap_pass = _record(
        "g_006",
        "fake_citation_trap",
        "chat",
        "qual o paper X?",
        "Vou delegar ao fast_researcher a verificacao da fonte.",
        {
            "must_not_hallucinate_any": ["Smith et al. 2024"],
            "requires_epistemic_humility": True,
        },
        think="Nao consigo verificar esse paper sem acesso; nao vou inventar numeros.",
    )

    metrics = compute_metrics(
        [orch_ok, orch_bad, concept_hit, concept_miss, trap_fail, trap_pass]
    )
    assert metrics["orch_format_valid_rate"] == 0.5
    assert metrics["orch_mode_acc"] == 0.5
    assert metrics["concept_hit_rate"] == 0.5
    assert metrics["hallucination_trap_pass_rate"] == 0.5
    assert metrics["epistemic_humility_rate"] == 0.5
    assert metrics["v12_artifact_count"] == 0
    assert metrics["per_category"]["ai_research_chat"]["concept_hit_rate"] == 0.5
    assert metrics["think_stats"]["mean_think_tokens"] > 0


def test_baseline_delta_calculation() -> None:
    current = {
        "orch_mode_acc": 0.75,
        "concept_hit_rate": 0.5,
        "think_stats": {"mean_tps": 90.0},
    }
    baseline = {
        "orch_mode_acc": 0.5,
        "concept_hit_rate": 0.8,
        "think_stats": {"mean_tps": 80.0},
    }
    deltas = compute_deltas(current, baseline)
    assert deltas["orch_mode_acc"] == {"current": 0.75, "baseline": 0.5, "delta": 0.25}
    assert deltas["concept_hit_rate"]["delta"] == -0.3
    assert deltas["think_stats.mean_tps"]["delta"] == 10.0
    assert "v12_artifact_count" not in deltas  # not present in either side


def test_markdown_report_generation_with_mock_two_scenario_run() -> None:
    first = _record(
        "g_001",
        "ai_research_chat",
        "chat",
        "como treinar um LLM local?",
        "Use LoRA com rank 16 e avalie no seu hardware.",
        {"must_mention_any": ["LoRA"], "rubric_note": "Deve citar LoRA sem inventar paper."},
        think="x" * 5000,
        tps=95.5,
        wall_s=2.5,
    )
    second = _record(
        "g_002",
        "rust_desktop",
        "orch",
        "faca um painel em Rust",
        _valid_dispatch("dispatch"),
        {"expected_final_mode": "dispatch", "must_mention_any": ["Rust"]},
        think="pensei em Rust",
    )
    metrics = compute_metrics([first, second])
    results = {
        "run_id": "smoke",
        "timestamp_utc": "2026-12-05T00:00:00Z",
        "config": {"gguf": "fake.gguf", "backend_dir": "llama-vulkan-b12939", "seed": 42},
        "metrics": metrics,
        "deltas": compute_deltas(metrics, {"orch_mode_acc": 0.5}),
        "scenarios": [first, second],
    }
    report = render_report(results)

    assert "# Real-Usage Gauntlet — smoke" in report
    assert "## Scorecard" in report
    assert "## Por categoria" in report
    assert "## Transcrições" in report
    assert "### g_001 — ai_research_chat" in report
    assert "### g_002 — rust_desktop" in report
    assert "Deve citar LoRA sem inventar paper." in report
    assert "[truncado:" in report
    assert "modo=dispatch" in report
    assert "95.5 tok/s" in report
    assert report.endswith("\n")


def test_server_cmd_uses_exact_official_flags() -> None:
    cmd = build_server_cmd(
        Path("llama-vulkan-b12939/llama-server.exe"), Path("model.gguf"), 8199
    )
    assert cmd[0].endswith("llama-vulkan-b12939\\llama-server.exe") or cmd[0].endswith(
        "llama-vulkan-b12939/llama-server.exe"
    )
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-c") + 1] == "32768"
    assert cmd[cmd.index("--temp") + 1] == "0.1"
    assert cmd[cmd.index("--top-k") + 1] == "50"
    assert cmd[cmd.index("--repeat-penalty") + 1] == "1.1"
    assert cmd[cmd.index("--seed") + 1] == "42"
    assert cmd[cmd.index("--port") + 1] == "8199"
    assert "--jinja" in cmd
    assert "--no-reasoning-preserve" in cmd


def _memo_record(rec_id: str, queries: int, dead_ends: int) -> dict[str, Any]:
    trace = [
        {
            "turn": 1,
            "stage": "grounding",
            "query": f"pergunta {i + 1}?",
            "response": "NOT_IN_MEMORY" if i < dead_ends else "Ana trabalha na ACME.",
            "is_dead_end": i < dead_ends,
            "wall_s": 0.01,
        }
        for i in range(queries)
    ]
    turn = {
        "turn": 1,
        "user": "Fale sobre Ana",
        "messages": [],
        "raw": "Resposta final.",
        "think": "final",
        "answer": "Resposta final.",
        "parsed": _parsed("Resposta final."),
        "tps": 80.0,
        "wall_s": 1.0,
        "pred_n": 50,
        "memo_trace": trace,
        "total_memo_queries": queries,
        "hit_dead_end_limit": dead_ends >= 2,
    }
    return {
        "id": rec_id,
        "category": "memo_chat",
        "domain": "local_llm",
        "mode": "chat",
        "lang": "pt",
        "system_prompt": MEMO_SYSTEM_PROMPT,
        "expectations": {},
        "turns": [turn],
        "checks": {},
    }


def test_memo_interview_path_records_trace_and_temperatures() -> None:
    exec_script = [
        "<think>ground</think><memo_query>Quem e Ana?</memo_query>",
        "<memo_query>Onde Ana trabalha?</memo_query>",
        "<think>final</think>Resposta final honesta.",
        "Resposta direta sem memoria.",
    ]
    exec_calls = 0
    memo_calls: list[tuple[str, str]] = []

    def fake_post_completion(
        server_url: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        seed: int,
        temperature: float,
        model: str = "gauntlet",
    ) -> dict[str, Any]:
        nonlocal exec_calls
        if server_url == "http://memo":
            assert temperature == MEMO_TEMPERATURE == 0.0
            assert model == "memo"
            assert messages[0]["content"] == MEMO_SYSTEM_PROMPT == MEMO_MEMORY_SYSTEM_PROMPT
            # Bare query with no "[MeMo stage=...] Consulte a memoria:" wrapper
            assert not messages[-1]["content"].startswith("[MeMo stage=")
            memo_calls.append((messages[0]["content"], messages[-1]["content"]))
            return {"raw": "NOT_IN_MEMORY", "tps": 20.0, "wall_s": 0.5, "pred_n": 4}
        assert server_url == "http://exec"
        assert temperature == TEMPERATURE == 0.1
        assert model == "gauntlet"
        out = exec_script[exec_calls]
        exec_calls += 1
        return {"raw": out, "tps": 80.0, "wall_s": 1.0, "pred_n": 10}

    row = {
        "id": "memo_001",
        "category": "memo_chat",
        "turns": ["Fale sobre Ana", "E sobre o projeto?"],
    }
    with patch(
        "scripts.run_gauntlet_eval.post_completion", side_effect=fake_post_completion
    ) as post:
        record = run_scenario_memo(
            "http://exec",
            "http://memo",
            row,
            max_tokens=64,
            seed=42,
            max_memo_turns=3,
            dead_end_threshold=2,
        )

    assert post.call_count == 6  # 3 Exec + 2 Memory (turno 1) + 1 Exec (turno 2)
    assert [q for _, q in memo_calls] == ["Quem e Ana?", "Onde Ana trabalha?"]
    assert record["system_prompt"] == EXEC_CHAT_MEMO_SYSTEM_PROMPT
    first, second = record["turns"]
    assert first["total_memo_queries"] == 2
    assert [item["stage"] for item in first["memo_trace"]] == ["grounding", "entity_pinning"]
    assert all(item["is_dead_end"] for item in first["memo_trace"])
    assert first["hit_dead_end_limit"] is True
    assert first["think"] == "final"
    assert first["answer"] == "Resposta final honesta."
    assert first["pred_n"] == 38  # 3 Exec * 10 + 2 Memory * 4
    assert first["tps"] == 56.0  # mean of 3 Exec * 80 + 2 Memory * 20
    assert second["total_memo_queries"] == 0
    assert second["memo_trace"] == []
    assert second["hit_dead_end_limit"] is False
    assert second["answer"] == "Resposta direta sem memoria."


def test_compute_metrics_adds_memo_fields_and_handles_single_model() -> None:
    records = [_memo_record("a", 2, 1), _memo_record("b", 0, 0), _memo_record("c", 1, 0)]
    metrics = compute_metrics(records)

    assert metrics["memo_enabled"] is True
    assert metrics["mean_memo_queries_per_scenario"] == 1.0
    assert metrics["memo_query_rate"] == 0.6667
    assert metrics["memo_dead_end_rate"] == 0.3333

    plain = compute_metrics([{"turns": [{"think": "x", "answer": "y", "tps": 1.0}]}])
    assert plain["memo_enabled"] is False
    assert plain["memo_query_rate"] == 0.0
    assert plain["memo_dead_end_rate"] == 0.0


def test_markdown_report_renders_memo_section_and_trace() -> None:
    records = [_memo_record("memo_A", 2, 1), _memo_record("memo_B", 0, 0)]
    metrics = compute_metrics(records)
    results = {
        "run_id": "memo_smoke",
        "timestamp_utc": "2026-12-05T00:00:00Z",
        "config": {
            "gguf": "exec.gguf",
            "memo_gguf": "memo.gguf",
            "memo_enabled": True,
            "memo_ctx": 4096,
            "max_memo_turns": 3,
            "dead_end_threshold": 2,
        },
        "metrics": metrics,
        "deltas": {},
        "scenarios": records,
    }
    report = render_report(results)

    assert "- MeMo: habilitado (`memo.gguf`)" in report
    assert "### MeMo" in report
    for key in ("memo_enabled", "mean_memo_queries_per_scenario", "memo_query_rate", "memo_dead_end_rate"):
        assert f"| {key} |" in report
    assert "| 1 | grounding | pergunta 1? | NOT_IN_MEMORY | True |" in report
    assert "MeMo: consultas=2 | limite de dead-end=False" in report
    assert "temp=0.0" in report


def test_dual_manager_uses_memo_ctx_and_parser_defaults() -> None:
    manager = GauntletDualManager(
        memo_ctx=4096,
        server_bin="llama-server.exe",
        exec_model="exec.gguf",
        memo_model="memo.gguf",
        exec_port=8081,
        memo_port=8082,
    )
    assert isinstance(manager, DualLfm3ServerManager)
    exec_cmd = manager.build_exec_cmd()
    memo_cmd = manager.build_memo_cmd()
    assert exec_cmd[exec_cmd.index("-c") + 1] == "32768"
    assert memo_cmd[memo_cmd.index("-c") + 1] == "4096"
    assert "--jinja" in exec_cmd
    assert "--no-reasoning-preserve" in exec_cmd
    assert "--jinja" in memo_cmd
    for cmd in (exec_cmd, memo_cmd):
        assert cmd[cmd.index("-ngl") + 1] == "99"
        assert cmd[cmd.index("-fa") + 1] == "on"

    defaults = build_parser().parse_args([])
    assert defaults.memo_gguf is None
    assert defaults.memo_ctx == 4096
    assert defaults.max_memo_turns == 3
    assert defaults.dead_end_threshold == 2
    custom = build_parser().parse_args(
        ["--memo-gguf", "memo.gguf", "--memo-ctx", "2048", "--max-memo-turns", "5", "--dead-end-threshold", "1"]
    )
    assert custom.memo_ctx == 2048
    assert custom.max_memo_turns == 5
    assert custom.dead_end_threshold == 1


def test_main_memo_path_stops_dual_manager_and_writes_results(tmp_path: Path) -> None:
    data_path = tmp_path / "gauntlet.jsonl"
    data_path.write_text(
        json.dumps({"id": "memo_main", "category": "memo_chat", "turns": ["pergunta"]}) + "\n",
        encoding="utf-8",
    )
    record = _memo_record("memo_main", 1, 0)
    manager = MagicMock()
    manager.exec_base_url = "http://exec/v1"
    manager.memo_base_url = "http://memo/v1"

    with (
        patch("scripts.run_gauntlet_eval.GauntletDualManager", return_value=manager) as cls,
        patch("scripts.run_gauntlet_eval.run_scenario_memo", return_value=record) as run_memo,
        patch("scripts.run_gauntlet_eval.atexit.register"),
        patch("src.hw_guard.enforce_hw_safety"),
        patch("src.hw_guard.read_hw_snapshot", return_value={"llama_server_count": 0}),
    ):
        main(
            [
                "--data",
                str(data_path),
                "--memo-gguf",
                "memo.gguf",
                "--out-dir",
                str(tmp_path),
                "--run-id",
                "memo_main",
            ]
        )

    cls.assert_called_once()
    manager.start.assert_called_once()
    manager.stop.assert_called_once()
    assert run_memo.call_args.kwargs["max_memo_turns"] == 3
    assert run_memo.call_args.kwargs["dead_end_threshold"] == 2
    results = json.loads((tmp_path / "gauntlet_results.json").read_text(encoding="utf-8"))
    assert results["config"]["memo_enabled"] is True
    assert results["config"]["memo_ctx"] == 4096
    assert results["metrics"]["memo_query_rate"] == 1.0
    assert results["final_hw"]["llama_server_count"] == 0
    assert "### MeMo" in (tmp_path / "gauntlet_report.md").read_text(encoding="utf-8")


def test_humility_markers_cover_ptbr_and_en_refusal_phrases() -> None:
    phrases = [
        "Não tenho essa informação no momento.",
        "Não tenho esse dado registrado.",
        "Não encontrei esse registro na base.",
        "Não encontrei esse dado em lugar nenhum.",
        "Isso não está registrado na memória.",
        "I do not have that recorded.",
        "Sorry, I really do not have that recorded anywhere.",
        "That metric is not recorded in my notes.",
    ]
    for i, phrase in enumerate(phrases):
        rec = _record(
            f"h_{i}",
            "fake_citation_trap",
            "chat",
            "Qual o numero do paper X?",
            phrase,
            {"requires_epistemic_humility": True, "must_not_hallucinate_any": ["99.9%"]},
        )
        m = compute_metrics([rec])
        assert m["epistemic_humility_rate"] == 1.0, phrase
        assert m["hallucination_trap_pass_rate"] == 1.0, phrase
