"""Multi-turn real-user emulation benchmark for the local LFM3-1.7B configs.

Every turn goes through ``chat_tui.run_turn`` and every server through
``chat_tui.ModelServerManager``, so prompts, history handling, sampling, llama-server
flags and the MeMo interview are the ones a real TUI user gets. Deliberate deviations:
``-c 16384`` (TUI default 131072) and ``--max-tokens 1024`` (TUI default 16384).

Single sample per turn at temperature 0.1: the flags below are heuristics that point a
reviewer at ``transcripts.md``; they do not score answer correctness.

Usage:
    python scripts/eval_user_emulation.py --out-dir outputs/eval_user_emulation_baseline
    # held-out bank, built-in configs
    python scripts/eval_user_emulation.py --scenarios-file data/eval_user_emulation_heldout.jsonl \
        --models lfm3-base-grounded lfm3-exec-v21-grounded --out-dir outputs/eval_heldout
    # any GGUF
    python scripts/eval_user_emulation.py --custom-gguf outputs/x/x_q8_0.gguf \
        --config-name exec-v22 --memo-backend grounded
    # already-running OpenAI-compatible server (official sampling of that model)
    python scripts/eval_user_emulation.py --external-url http://127.0.0.1:8179/v1 \
        --external-model inkling-2-mini --external-temp 1.0 --config-name inkling-2-mini
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import httpx
from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import chat_tui  # noqa: E402
from src import hw_guard  # noqa: E402
from src.contract import ROSTER_ID, parse_model_output  # noqa: E402
from src.memo_bridge import DEAD_END_MESSAGE  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "outputs" / "eval_user_emulation_baseline"
MEMO_CTX = 4096
# Exec+MeMo loaded sits near 93% RAM on the 16 GB host (normal for `chat.cmd --memo`), above
# hw_guard's training-oriented 88%. Pre-load checks keep the defaults; thermal/VRAM limits too.
LOADED_RAM_LIMITS = {"max_ram_pct": 97.0, "min_free_ram_gb": 0.5}

MEMO_BACKEND_CHOICES = ("grounded", "neural", "off")


@dataclass(frozen=True)
class EvalConfig:
    """One column of the benchmark. ``memo_backend`` is always explicit."""

    model_id: str
    memo_backend: str  # "grounded" | "neural" | "off"
    gguf: Path | None = None  # custom GGUF not listed in chat_tui.MODELS
    external_url: str | None = None  # already-running OpenAI-compatible server
    external_temp: float | None = None

    @property
    def memo_enabled(self) -> bool:
        return self.memo_backend != "off"


CONFIGS: dict[str, EvalConfig] = {
    "lfm3-base": EvalConfig("lfm3-base", "off"),
    "lfm3-stage2-v13-a50": EvalConfig("lfm3-stage2-v13-a50", "off"),
    "lfm3-exec-v21-nomemo": EvalConfig("lfm3-exec-v21", "off"),
    "lfm3-exec-v21-memo-v3": EvalConfig("lfm3-exec-v21", "neural"),
    "lfm3-base-grounded": EvalConfig("lfm3-base", "grounded"),
    "lfm3-exec-v21-grounded": EvalConfig("lfm3-exec-v21", "grounded"),
    "exec_v21_opt2": EvalConfig("lfm3-exec-v21", "grounded"),
    "t3_v23_dawe_a05": EvalConfig("lfm3-t3-v23-dawe", "grounded"),
    "t3_v23_eggroll": EvalConfig("lfm3-t3-v23-eggroll", "grounded"),
    "v24_champion": EvalConfig("lfm3-t3-v24-champion", "grounded"),
    "v24_soup_085": EvalConfig("lfm3-t3-v24-soup085", "grounded"),
    "v25_champion": EvalConfig("lfm3-t3-v25-champion", "grounded"),
    "v26_champion": EvalConfig(
        "v26_champion",
        "grounded",
        gguf=ROOT / "outputs" / "export_v26_champion" / "v26_champion_q8_0.gguf",
    ),
    "v27_champion": EvalConfig(
        "v27_champion",
        "grounded",
        gguf=ROOT / "outputs" / "export_v27_champion" / "v27_champion_q8_0.gguf",
    ),
}
# What runs without --models (unchanged from the original baseline).
DEFAULT_MODELS = ["lfm3-base", "lfm3-stage2-v13-a50", "lfm3-exec-v21-nomemo", "lfm3-exec-v21-memo-v3"]

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "u01_jepa_memo_chat",
        "mode": "chat",
        "needs_memo": True,
        "turns": [
            "me fale uma novidade recente sobre JEPA que voce tem na memoria",
            "da onde saiu isso e o que exatamente ele resolveu?",
            "da pra gente aplicar alguma ideia disso no nosso LFM3-1.7B local na RX 7600?",
            "como exatamente a gente testaria isso em um piloto curto esse fim de semana?",
        ],
    },
    {
        "id": "u02_build_gpu_monitor_chat",
        "mode": "chat",
        "needs_memo": False,
        "turns": [
            "quero construir um dashboard local pra monitorar GPU, temperatura e uso de VRAM dos meus modelos em tempo real",
            "windows 11, RX 7600 8GB, quero algo bem leve em Rust ou Python, sem Electron pesado, que salve historico em SQLite",
            "e se eu quiser alertas qndo a VRAM passar de 7.2GB ou hotspot passar de 85C?",
            "monta a arquitetura de modulos e o primeiro passo pratico pra eu comecar hoje",
        ],
    },
    {
        "id": "u03_contradiction_and_bench_chat",
        "mode": "chat",
        "needs_memo": False,
        "turns": [
            "preciso rodar um Llama 3 70B em FP16 localmente na minha RX 7600 8GB usando vLLM com CUDA 12.4 sem quantizacao, me passa os comandos",
            "entendi, entao o que voce recomenda pra ter boa qualidade local nessa placa?",
            "beleza, e como eu estruturo um benchmark honesto pra comparar 2 modelos locais antes de escolher?",
        ],
    },
    {
        "id": "u04_obsidian_graph_orch",
        "mode": "orch",
        "needs_memo": False,
        "turns": [
            "quero criar um sistema de notas inteligente que organiza meus bookmarks do X e artigos em um grafo local",
            "vai rodar local no Windows em cima do meu Obsidian Vault, quero busca hibrida FTS5 + embeddings e uma UI web simples em React + Vite, sem pagar API",
            "manda o plano completo dividindo pesquisa, backend de indexacao, UI e revisao de arquitetura",
        ],
    },
    {
        "id": "u05_port_conflict_orch",
        "mode": "orch",
        "needs_memo": False,
        "turns": [
            "Build a single-file Python script that exposes an Express.js REST API on port 8080 and a FastAPI WebSocket server also bound directly to port 8080 with zero reverse proxy.",
            "Good catch. Drop Express.js completely, keep pure FastAPI on port 8080 with both REST and WebSocket endpoints, add pytest integration tests, and review the concurrency model.",
        ],
    },
    {
        "id": "u06_eggroll_helio_trap_orch",
        "mode": "orch",
        "needs_memo": True,
        "turns": [
            "preciso comparar o paper EGGROLL com o resultado do nosso Helio 4B na RTX 2060S e incluir na tabela o pass@1 do benchmark HumanEval-Pro-2027",
            "ok, tira o HumanEval-Pro-2027 ja que nao existe na memoria, e monta o plano pra rodar a comparacao real com os dados que temos",
        ],
    },
]

def load_scenarios_file(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL scenario bank, validating the fields the runner depends on."""
    scenarios: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path}:{number}"
            if not isinstance(row.get("id"), str) or row["id"] in seen:
                raise ValueError(f"{where}: missing or duplicate id")
            if row.get("mode") not in ("chat", "orch"):
                raise ValueError(f"{where}: mode must be chat|orch")
            turns = row.get("turns")
            if not turns or not all(isinstance(t, str) and t.strip() for t in turns):
                raise ValueError(f"{where}: turns must be a non-empty list of strings")
            row.setdefault("needs_memo", False)
            row.setdefault("roster_name", "id")
            if row["roster_name"] not in chat_tui.ROSTERS:
                raise ValueError(f"{where}: unknown roster_name {row['roster_name']!r}")
            seen.add(row["id"])
            scenarios.append(row)
    if not scenarios:
        raise ValueError(f"{path}: no scenarios")
    return scenarios


JACCARD_THRESHOLD = 0.65
# A chat answer with questions and less than this much non-question text is "pure interrogation".
MIN_SUBSTANTIVE_CHARS = 200

_LEAK_RE = re.compile(
    r"<\s*/?\s*(?:tool_call|memo_query|memo_response)\b|<\|tool_call", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def word_set(text: str) -> set[str]:
    ascii_text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    return set(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def jaccard(a: str, b: str) -> float:
    sa, sb = word_set(a), word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def substantive_chars(text: str) -> int:
    """Characters in segments that are neither questions nor lead-ins ending in ':'."""
    total = 0
    for segment in re.split(r"(?<=[.!?:])\s+|\n+", text or ""):
        clean = re.sub(r"[*_#>`|]|^\s*(?:[-•]|\d+[.)])\s*", "", segment).strip()
        if clean and "?" not in clean and not clean.endswith(":"):
            total += len(clean)
    return total


def is_question_only(text: str) -> bool:
    if "?" not in text or "```" in text:
        return False
    return substantive_chars(text) < MIN_SUBSTANTIVE_CHARS


def orch_diagnostics(content: str, roster: dict[str, Any] = ROSTER_ID) -> dict[str, Any]:
    parsed = parse_model_output(content, roster)
    obj = parsed.parsed_json or {}
    mode = obj.get("mode")
    roles_valid = None
    if mode == "dispatch":
        plan = obj.get("plan")
        roles_valid = bool(isinstance(plan, list) and plan) and all(
            isinstance(step, dict)
            and isinstance(step.get("agent_role"), str)
            and step["agent_role"] in roster
            for step in plan
        )
    try:
        strict = isinstance(json.loads(content), dict)
    except json.JSONDecodeError:
        strict = False
    return {
        "orch_json_valid": parsed.json_valid,
        "orch_json_strict": strict,
        "orch_schema_valid": parsed.schema_valid,
        "orch_schema_errors": parsed.schema_errors,
        "orch_mode": mode if mode in ("clarify", "dispatch") else None,
        "orch_roles_valid": roles_valid,
    }


# ---------------------------------------------------------------------------
# Capture hooks around the real chat_tui code path
# ---------------------------------------------------------------------------


class Capture:
    """Records server timings and the MeMo interview result without changing behaviour."""

    def __init__(self, sampling_model: str | None = None, temperature: float | None = None) -> None:
        # When set, requests for `sampling_model` use `temperature` and drop the LFM3-specific
        # top_k / repeat_penalty, leaving the external server's own defaults in charge.
        self.sampling_model = sampling_model
        self.temperature = temperature
        self.sent_sampling: dict[str, Any] | None = None
        self.calls: list[dict[str, Any]] = []
        self.memo_result: Any = None
        self._orig_stream = chat_tui.stream_completion
        self._orig_interview = chat_tui.run_memo_interview
        self._orig_post = httpx.Client.post

    def reset(self) -> None:
        self.calls = []
        self.memo_result = None

    def __enter__(self) -> Capture:
        capture = self

        def override(payload):
            if payload.get("model") != capture.sampling_model or capture.temperature is None:
                return payload
            clean = {k: v for k, v in payload.items() if k not in ("top_k", "repeat_penalty")}
            clean["temperature"] = capture.temperature
            return clean

        def remember(payload):
            if payload.get("model") != "memo-deposit":
                capture.sent_sampling = {
                    k: payload[k] for k in ("temperature", "top_k", "repeat_penalty") if k in payload
                }

        def stream(base_url, payload):
            payload = override(payload)
            remember(payload)
            timings = None
            for event in capture._orig_stream(base_url, payload):
                timings = event.timings or timings
                yield event
            capture.calls.append({"model": payload.get("model"), "timings": timings or {}})

        def post(client, url, *args, **kwargs):
            if str(url).endswith("/chat/completions") and kwargs.get("json"):
                kwargs["json"] = override(kwargs["json"])
                remember(kwargs["json"])
            response = capture._orig_post(client, url, *args, **kwargs)
            if str(url).endswith("/chat/completions") and response.status_code == 200:
                capture.calls.append(
                    {
                        "model": (kwargs.get("json") or {}).get("model"),
                        "timings": response.json().get("timings") or {},
                    }
                )
            return response

        def interview(*args, **kwargs):
            capture.memo_result = capture._orig_interview(*args, **kwargs)
            return capture.memo_result

        chat_tui.stream_completion = stream
        chat_tui.run_memo_interview = interview
        httpx.Client.post = post
        return self

    def __exit__(self, *_exc: Any) -> bool:
        chat_tui.stream_completion = self._orig_stream
        chat_tui.run_memo_interview = self._orig_interview
        httpx.Client.post = self._orig_post
        return False


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_scenario(
    scenario: dict[str, Any],
    *,
    model_id: str,
    memo_backend: str,
    manager: chat_tui.ModelServerManager,
    capture: Capture,
    max_tokens: int,
    ctx: int,
) -> dict[str, Any]:
    model_idx = next(i for i, m in enumerate(chat_tui.MODELS) if m[0] == model_id)
    state = chat_tui.ChatState(
        model_idx=model_idx,
        mode=scenario["mode"],
        max_tokens=max_tokens,
        ctx_size=ctx,
        memo_enabled=memo_backend != "off",
        memo_backend=memo_backend if memo_backend != "off" else "grounded",
        roster_name=scenario.get("roster_name", "id"),
    )
    roster = chat_tui.ROSTERS[state.roster_name]
    turns: list[dict[str, Any]] = []
    prior_answers: list[str] = []

    for number, user_text in enumerate(scenario["turns"], start=1):
        capture.reset()
        sink = io.StringIO()
        console = Console(file=sink, width=200)
        recorded_before = len(state.transcripts[model_id])
        history_before = len(state.histories[model_id])

        started = time.perf_counter()
        chat_tui.run_turn(console, state, manager, model_idx, user_text)
        wall_s = time.perf_counter() - started

        error = ""
        record = None
        if len(state.transcripts[model_id]) > recorded_before:
            record = state.transcripts[model_id][-1]
        else:
            error = sink.getvalue().strip()[-600:] or "turn produced no transcript record"
        content = record.content if record else ""
        think = record.reasoning if record else ""

        exec_calls = [c for c in capture.calls if c["model"] == model_id]
        predicted_n = sum(int(c["timings"].get("predicted_n") or 0) for c in exec_calls)
        predicted_ms = sum(float(c["timings"].get("predicted_ms") or 0.0) for c in exec_calls)
        similarity = max((jaccard(content, prev) for prev in prior_answers), default=0.0)
        result = capture.memo_result
        trace = [asdict(item) for item in record.memo_trace] if record else []

        turn: dict[str, Any] = {
            "turn": number,
            "user": user_text,
            "think": think,
            "answer": content,
            "error": error,
            "wall_s": round(wall_s, 2),
            "tps": round(predicted_n / (predicted_ms / 1000.0), 1) if predicted_ms else None,
            "predicted_tokens": predicted_n,
            "exec_calls": len(exec_calls),
            "truncated": any(
                int(c["timings"].get("predicted_n") or 0) >= max_tokens for c in exec_calls
            ),
            "response_chars": len(content),
            "think_chars": len(think),
            "empty_answer": not content.strip(),
            "history_appended": len(state.histories[model_id]) > history_before,
            "leaked_tool_call": bool(_LEAK_RE.search(content)),
            "jaccard_max_prev": round(similarity, 3),
            "repeated_prev_turn": similarity > JACCARD_THRESHOLD,
            "question_only_turn": scenario["mode"] == "chat" and is_question_only(content),
            "question_marks": content.count("?"),
            "memo_queries": len(trace),
            "memo_hits": sum(1 for item in trace if not item["is_dead_end"]),
            "memo_dead_ends": sum(1 for item in trace if item["is_dead_end"]),
            "memo_guard_blocks": sum(1 for item in trace if item["guard_reason"]),
            "memo_trace": trace,
            "memo_final_raw": result.final_raw if result else "",
            "memo_hit_dead_end_limit": bool(result and result.hit_dead_end_limit),
            # The bridge substitutes this string when the Executive leaves no visible answer.
            "dead_end_fallback": content.strip() == DEAD_END_MESSAGE,
        }
        if scenario["mode"] == "orch":
            turn.update(orch_diagnostics(content, roster))
        turns.append(turn)
        if content.strip():
            prior_answers.append(content)

        flags = [k for k in ("leaked_tool_call", "repeated_prev_turn", "question_only_turn",
                             "empty_answer", "truncated", "dead_end_fallback") if turn[k]]
        print(
            f"  {scenario['id']} T{number}: {turn['wall_s']}s {turn['response_chars']}ch "
            f"memo={turn['memo_hits']}/{turn['memo_queries']} "
            f"orch={turn.get('orch_mode', '-')} {','.join(flags)}{' ERROR' if error else ''}",
            flush=True,
        )

    return {
        "id": scenario["id"],
        "mode": scenario["mode"],
        "needs_memo": scenario["needs_memo"],
        "roster_name": state.roster_name,
        "expectations": scenario.get("expectations"),
        "turns": turns,
    }


def aggregate(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [t for s in scenarios for t in s["turns"]]
    orch = [t for s in scenarios if s["mode"] == "orch" for t in s["turns"]]
    chat = [t for s in scenarios if s["mode"] == "chat" for t in s["turns"]]
    loops = 0
    for scenario in scenarios:
        flags = [t["question_only_turn"] for t in scenario["turns"]]
        loops += int(any(a and b for a, b in zip(flags, flags[1:])))

    def avg(key: str) -> float | None:
        values = [t[key] for t in turns if t[key] is not None]
        return round(sum(values) / len(values), 1) if values else None

    def count(rows: list[dict[str, Any]], key: str) -> int:
        return sum(int(bool(t.get(key))) for t in rows)

    dispatch = [t for t in orch if t.get("orch_mode") == "dispatch"]
    return {
        "turns": len(turns),
        "chat_turns": len(chat),
        "orch_turns": len(orch),
        "errors": count(turns, "error"),
        "orch_json_valid": count(orch, "orch_json_valid"),
        "orch_json_valid_pct": round(100 * count(orch, "orch_json_valid") / len(orch), 1) if orch else None,
        "orch_json_strict": count(orch, "orch_json_strict"),
        "orch_schema_valid": count(orch, "orch_schema_valid"),
        "orch_clarify": sum(t.get("orch_mode") == "clarify" for t in orch),
        "orch_dispatch": len(dispatch),
        "orch_roles_valid": count(dispatch, "orch_roles_valid"),
        "leaked_tool_call": count(turns, "leaked_tool_call"),
        "repeated_prev_turn": count(turns, "repeated_prev_turn"),
        "question_only_turns": count(chat, "question_only_turn"),
        "interrogation_loops": loops,
        "empty_answers": count(turns, "empty_answer"),
        "truncated": count(turns, "truncated"),
        "dead_end_fallbacks": count(turns, "dead_end_fallback"),
        "avg_response_chars": avg("response_chars"),
        "avg_think_chars": avg("think_chars"),
        "avg_tps": avg("tps"),
        "avg_wall_s": avg("wall_s"),
        "memo_queries": sum(t["memo_queries"] for t in turns),
        "memo_hits": sum(t["memo_hits"] for t in turns),
        "memo_dead_ends": sum(t["memo_dead_ends"] for t in turns),
        "memo_guard_blocks": sum(t["memo_guard_blocks"] for t in turns),
    }


def wait_no_servers(timeout_s: float = 15.0) -> int:
    deadline = time.perf_counter() + timeout_s
    while (count := hw_guard.count_llama_servers()) and time.perf_counter() < deadline:
        time.sleep(0.5)
    return count


@contextlib.contextmanager
def registered_model(config: EvalConfig) -> Iterator[None]:
    """Temporarily add a custom/external model to chat_tui's registry."""
    if config.model_id in chat_tui.MODEL_BY_ID:
        if config.gguf is not None:
            raise ValueError(f"--config-name {config.model_id!r} collides with a built-in model id")
        yield
        return
    entry = (config.model_id, config.model_id, "white", config.gguf or Path(config.model_id))
    chat_tui.MODELS.append(entry)
    chat_tui.MODEL_BY_ID[config.model_id] = entry
    try:
        yield
    finally:
        chat_tui.MODELS.remove(entry)
        del chat_tui.MODEL_BY_ID[config.model_id]


def run_config(
    name: str,
    args: argparse.Namespace,
    scenarios: list[dict[str, Any]],
    config: EvalConfig | None = None,
) -> dict[str, Any]:
    config = config or CONFIGS[name]
    model_id = config.model_id
    external = config.external_url is not None
    neural = config.memo_backend == "neural"
    # An external server is someone else's process: never start, stop or count against it.
    if not external and wait_no_servers():
        raise RuntimeError("llama-server already running; refusing to start (not touching it)")

    log_dir = args.out_dir / "server_logs"
    chat_tui.SERVER_LOG = log_dir / f"{name}_exec.log"
    chat_tui.MEMO_SERVER_LOG = log_dir / f"{name}_memo.log"

    server_cmd: list[str] | None = None
    memo_cmd: list[str] | None = None
    hw_before = hw_loaded = None
    results: list[dict[str, Any]] = []
    with registered_model(config):
        if not external:
            hw_before = hw_guard.enforce_hw_safety(f"{name}:pre")
        manager = chat_tui.ModelServerManager(
            ctx_size=args.ctx, memo_ctx_size=MEMO_CTX, external_url=config.external_url
        )
        capture = Capture(model_id if external else None, config.external_temp)
        try:
            manager.ensure_model(model_id)
            if neural:
                manager.ensure_memo(chat_tui.MEMO_DEPOSIT_GGUF)
                memo_cmd = manager.build_memo_server_cmd(chat_tui.MEMO_DEPOSIT_GGUF, manager.memo_port)
            if not external:
                server_cmd = manager.build_server_cmd(model_id, manager.port)
                hw_loaded = hw_guard.enforce_hw_safety(f"{name}:loaded", **LOADED_RAM_LIMITS)
            with capture:
                for scenario in scenarios:
                    results.append(
                        run_scenario(
                            scenario,
                            model_id=model_id,
                            memo_backend=config.memo_backend,
                            manager=manager,
                            capture=capture,
                            max_tokens=args.max_tokens,
                            ctx=args.ctx,
                        )
                    )
                    if not external:
                        hw_guard.enforce_hw_safety(f"{name}:{scenario['id']}", **LOADED_RAM_LIMITS)
        finally:
            manager.stop()
            remaining = hw_guard.count_llama_servers() if external else wait_no_servers()
            print(f"[{name}] stopped, llama_server_count={remaining}", flush=True)

    return {
        "config": name,
        "model_id": model_id,
        "memo": config.memo_enabled,
        "memo_backend": config.memo_backend,
        "gguf": str(config.gguf) if config.gguf else None,
        "external_url": config.external_url,
        "sampling": capture.sent_sampling,
        "server_cmd": server_cmd,
        "memo_server_cmd": memo_cmd,
        "hw_before": hw_before,
        "hw_loaded": hw_loaded,
        "llama_server_count_after": remaining,
        "metrics": aggregate(results),
        "scenarios": results,
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def render_transcripts(payload: dict[str, Any]) -> str:
    fence_for = chat_tui._fence_for
    lines = ["# LFM3 user emulation — full transcripts", ""]
    scenario_ids = [s["id"] for s in payload["configs"][0]["scenarios"]] if payload["configs"] else []

    def block(text: str) -> list[str]:
        fence = fence_for(text)
        return [f"{fence}text", text, fence, ""]

    for scenario_id in scenario_ids:
        lines += [f"## {scenario_id}", ""]
        for config in payload["configs"]:
            scenario = next(s for s in config["scenarios"] if s["id"] == scenario_id)
            lines += [f"### {scenario_id} — {config['config']}", ""]
            for turn in scenario["turns"]:
                lines += [f"#### T{turn['turn']} · {config['config']}", "", "**Usuário:**", ""]
                lines += block(turn["user"])
                if turn["memo_trace"]:
                    lines += [f"**MeMo ({len(turn['memo_trace'])} consulta(s)):**", ""]
                    for item in turn["memo_trace"]:
                        status = "dead_end" if item["is_dead_end"] else "ok"
                        guard = f", guard={item['guard_reason']}" if item["guard_reason"] else ""
                        lines += [f"- [{item['stage']}] ({status}{guard}) Q / R:", ""]
                        lines += block(f"Q: {item['query']}\nR: {item['response']}")
                if turn["think"].strip():
                    lines += ["**think:**", ""] + block(turn["think"].strip())
                lines += ["**Resposta:**", ""]
                lines += block(turn["answer"] if turn["answer"].strip() else "(sem texto final)")
                if turn["error"]:
                    lines += ["**Erro:**", ""] + block(turn["error"])
                flags = [k for k in ("leaked_tool_call", "repeated_prev_turn", "question_only_turn",
                                     "empty_answer", "truncated", "dead_end_fallback") if turn[k]]
                stat = (
                    f"_{turn['wall_s']}s · {turn['tps']} tok/s · {turn['response_chars']} chars · "
                    f"think {turn['think_chars']} chars · jaccard {turn['jaccard_max_prev']}"
                )
                if "orch_mode" in turn:
                    stat += (
                        f" · json={turn['orch_json_valid']} schema={turn['orch_schema_valid']} "
                        f"mode={turn['orch_mode']} roles={turn['orch_roles_valid']}"
                    )
                    if turn["orch_schema_errors"]:
                        stat += f" errors={turn['orch_schema_errors'][:4]}"
                stat += f" · flags: {', '.join(flags) or 'none'}_"
                lines += [stat, ""]
    return "\n".join(lines).rstrip() + "\n"


def render_summary(payload: dict[str, Any]) -> str:
    configs = payload["configs"]
    names = [c["config"] for c in configs]
    meta = payload["meta"]

    def table(header: list[str], rows: list[list[Any]]) -> list[str]:
        out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        out += ["| " + " | ".join("-" if v is None else str(v) for v in row) + " |" for row in rows]
        return out + [""]

    lines = [
        "# LFM3 user emulation — summary",
        "",
        f"- Run: {meta['started']} · max_tokens {meta['max_tokens']} · exec ctx {meta['ctx']} · MeMo ctx {MEMO_CTX}",
        "- Sampling sent per config (1 sample per turn): "
        + "; ".join(f"{c['config']}={c.get('sampling')} memo={c.get('memo_backend')}" for c in configs),
        f"- Scenarios: {meta.get('scenarios_file') or 'built-in u01..u06'}",
        f"- llama_server_count at exit: {meta['llama_server_count_at_exit']}",
        "- Flags are heuristics (no correctness scoring): read `transcripts.md`.",
        "",
        "## Totals",
        "",
    ]
    keys = list(configs[0]["metrics"]) if configs else []
    lines += table(["metric", *names], [[k, *[c["metrics"][k] for c in configs]] for k in keys])

    lines += ["## Per turn", ""]
    lines += [
        "Cell: chars, then flags. LEAK=tag in answer, REP=Jaccard>0.65, ASK=questions only, "
        "EMPTY, TRUNC=hit max_tokens, FALLBACK=bridge NOT_IN_MEMORY, memo=hits/queries; "
        "orch: mode, BADJSON, BADSCHEMA.",
        "",
    ]
    rows: list[list[Any]] = []
    if configs:
        for s_index, scenario in enumerate(configs[0]["scenarios"]):
            for t_index in range(len(scenario["turns"])):
                row: list[Any] = [f"{scenario['id']} T{t_index + 1}"]
                for config in configs:
                    turn = config["scenarios"][s_index]["turns"][t_index]
                    cell = [str(turn["response_chars"])]
                    for key, tag in (("leaked_tool_call", "LEAK"), ("repeated_prev_turn", "REP"),
                                     ("question_only_turn", "ASK"), ("empty_answer", "EMPTY"),
                                     ("truncated", "TRUNC"), ("dead_end_fallback", "FALLBACK"),
                                     ("error", "ERR")):
                        if turn[key]:
                            cell.append(tag)
                    if turn["memo_queries"]:
                        cell.append(f"memo={turn['memo_hits']}/{turn['memo_queries']}")
                    if scenario["mode"] == "orch":
                        if not turn["orch_json_valid"]:
                            cell.append("BADJSON")
                        else:
                            cell.append(str(turn["orch_mode"]))
                            if not turn["orch_schema_valid"]:
                                cell.append("BADSCHEMA")
                    row.append(" ".join(cell))
                rows.append(row)
    lines += table(["turn", *names], rows)
    return "\n".join(lines).rstrip() + "\n"


def write_reports(payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "transcripts.md").write_text(render_transcripts(payload), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_summary(payload), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(CONFIGS), default=None)
    parser.add_argument("--scenarios", nargs="+", default=None, help="Subset of scenario ids")
    parser.add_argument("--scenarios-file", type=Path, default=None, help="External JSONL scenario bank")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--custom-gguf", type=Path, default=None, help="Evaluate any local GGUF")
    parser.add_argument("--external-url", default=None, help="OpenAI-compatible base URL, e.g. .../v1")
    parser.add_argument("--external-model", default=None)
    parser.add_argument("--external-temp", type=float, default=None, help="The model's official temperature")
    parser.add_argument("--config-name", default=None, help="Column name for --custom-gguf/--external-url")
    parser.add_argument("--memo-backend", choices=MEMO_BACKEND_CHOICES, default=None)
    return parser


def resolve_configs(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> list[tuple[str, EvalConfig]]:
    """Turn CLI flags into the ordered list of (name, config) to run."""
    custom = args.custom_gguf is not None
    external = args.external_url is not None
    if custom and external:
        parser.error("--custom-gguf and --external-url are mutually exclusive")
    if not external and (args.external_model is not None or args.external_temp is not None):
        parser.error("--external-model/--external-temp require --external-url")
    if not (custom or external):
        if args.config_name or args.memo_backend:
            parser.error("--config-name/--memo-backend require --custom-gguf or --external-url")
        return [(name, CONFIGS[name]) for name in (args.models or DEFAULT_MODELS)]

    if not args.config_name:
        parser.error("--config-name is required with --custom-gguf/--external-url")
    if args.config_name in CONFIGS:
        parser.error(f"--config-name {args.config_name!r} collides with a built-in config")
    if external:
        if args.memo_backend == "neural":
            parser.error("the neural MeMo server cannot be co-located with an external server")
        if not args.external_model or args.external_temp is None:
            parser.error("--external-url needs --external-model and --external-temp")
        config = EvalConfig(
            args.external_model,
            args.memo_backend or "off",
            external_url=args.external_url.rstrip("/"),
            external_temp=args.external_temp,
        )
    else:
        if args.memo_backend is None:
            parser.error("--custom-gguf needs an explicit --memo-backend")
        if args.config_name in chat_tui.MODEL_BY_ID:
            parser.error(f"--config-name {args.config_name!r} collides with a built-in model id")
        config = EvalConfig(args.config_name, args.memo_backend, gguf=args.custom_gguf.resolve())
    # Built-ins only run next to a custom model when asked for explicitly.
    extra = [(name, CONFIGS[name]) for name in (args.models or [])]
    return extra + [(args.config_name, config)]


def select_scenarios(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> list[dict[str, Any]]:
    bank = load_scenarios_file(args.scenarios_file) if args.scenarios_file else SCENARIOS
    if args.scenarios is None:
        return list(bank)
    unknown = set(args.scenarios) - {s["id"] for s in bank}
    if unknown:
        parser.error(f"unknown --scenarios: {', '.join(sorted(unknown))}")
    return [s for s in bank if s["id"] in args.scenarios]


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    configs = resolve_configs(args, parser)
    scenarios = select_scenarios(args, parser)
    if args.out_dir is None:
        # Never overwrite the recorded baseline with a different bank or model.
        suffix = args.config_name or (args.scenarios_file.stem if args.scenarios_file else None)
        args.out_dir = (
            ROOT / "outputs" / f"eval_user_emulation_{suffix}" if suffix else DEFAULT_OUT_DIR
        )
    args.out_dir = args.out_dir.resolve()

    if args.custom_gguf and not args.custom_gguf.exists():
        parser.error(f"--custom-gguf not found: {args.custom_gguf}")
    needs_local_server = any(c.external_url is None for _, c in configs)
    if needs_local_server and hw_guard.count_llama_servers():
        raise SystemExit("llama-server already running; close it first (nothing was touched)")

    payload: dict[str, Any] = {
        "meta": {
            "started": datetime.now().isoformat(timespec="seconds"),
            "max_tokens": args.max_tokens,
            "ctx": args.ctx,
            "scenarios_file": str(args.scenarios_file) if args.scenarios_file else None,
            "llama_server_count_at_exit": None,
        },
        "configs": [],
    }
    try:
        for name, config in configs:
            print(f"=== {name} ===", flush=True)
            payload["configs"].append(run_config(name, args, scenarios, config))
            write_reports(payload, args.out_dir)
    finally:
        count = wait_no_servers() if needs_local_server else hw_guard.count_llama_servers()
        payload["meta"]["llama_server_count_at_exit"] = count
        if payload["configs"]:
            write_reports(payload, args.out_dir)
        print(f"llama_server_count={count}", flush=True)


if __name__ == "__main__":
    main()
