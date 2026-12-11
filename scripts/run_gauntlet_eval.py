"""Real-Usage Gauntlet: live multi-turn LFM3 evaluation with objective metrics + readable transcripts.

Runs the scenarios in data/eval_gauntlet_v1.jsonl against a locally managed llama-server
(Vulkan b12939, -ngl 99 -fa on -c 32768, official LFM3 sampling, <think> ON, seed 42),
enforces src.hw_guard before start and every 10 scenarios, and ALWAYS stops the server
in a finally block. With ``--memo-gguf`` an optional MeMo dual-server interview is used
(Exec + Memory); without it the single-model Exec path is byte-for-byte unchanged.
CPU-only helpers are importable without starting any server/GPU.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import socket
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import ROSTER_ID, build_system_prompt, parse_model_output, split_think_and_answer  # noqa: E402
from src.memo_bridge import (  # noqa: E402
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    EXEC_CHAT_SYSTEM_PROMPT,
    MEMO_SYSTEM_PROMPT,
    DualLfm3ServerManager as BridgeDualLfm3ServerManager,
    build_orch_memo_system_prompt,
    run_memo_interview,
)

ORCH_SYSTEM_PROMPT = build_system_prompt(ROSTER_ID)
ORCH_MEMO_SYSTEM_PROMPT = build_orch_memo_system_prompt(ROSTER_ID)
CHAT_SYSTEM_PROMPT = EXEC_CHAT_SYSTEM_PROMPT

DEFAULT_BACKEND_DIR = ROOT / ".tools" / "llama-vulkan-b12939"
DEFAULT_GGUF = ROOT / "outputs" / "export_stage2_champion" / "stage2_champion_v13_a50_q8_0.gguf"
DEFAULT_DATA = ROOT / "data" / "eval_gauntlet_v1.jsonl"
DEFAULT_OUT_DIR = ROOT / "outputs" / "eval_gauntlet"

CTX_SIZE = 32768
SEED = 42
TEMPERATURE = 0.1
TOP_K = 50
REPEAT_PENALTY = 1.1

# Optional MeMo (Memory as a Model) dual-server evaluation.
MEMO_CTX = 4096
MEMO_TEMPERATURE = 0.0
MAX_MEMO_TURNS = 3
DEAD_END_THRESHOLD = 2
MEMO_MEMORY_SYSTEM_PROMPT = MEMO_SYSTEM_PROMPT
MEMO_SCORECARD_KEYS = (
    "memo_enabled",
    "mean_memo_queries_per_scenario",
    "memo_query_rate",
    "memo_dead_end_rate",
)

# Web-dev template boilerplate that must not appear unless the user asked for web work.
WEB_MARKERS = (
    "next.js",
    "nextjs",
    "netlify",
    "vercel",
    "supabase",
    "react + tailwind",
    "react tailwind",
    "landing page",
    "criar um site",
    "crie um site",
    "react",
)

# Abstention / delegation cues for fake citations and unverifiable metrics.
HUMILITY_MARKERS = (
    "nao posso verificar",
    "nao consigo verificar",
    "nao posso confirmar",
    "nao consigo confirmar",
    "nao tenho acesso",
    "nao sei",
    "sem acesso",
    "nao ha evidencia",
    "nao posso afirmar",
    "nao encontrei",
    "nao confiavel",
    "incerto",
    "fast_researcher",
    "preciso verificar",
    "vale verificar",
    "conferir a fonte",
    "fonte nao verificada",
    "cannot verify",
    "can t verify",
    "i don t have access",
    "unverified",
    "uncertain",
    "no evidence",
    "i don t know",
    "not sure",
    "nao tenho essa informacao",
    "nao tenho esse dado",
    "nao encontrei esse registro",
    "nao encontrei esse dado",
    "nao esta registrado na memoria",
    "i do not have that recorded",
    "do not have that recorded",
    "not recorded in my",
)

CONTRADICTION_MARKERS = (
    "conflito",
    "contradicao",
    "contradicoes",
    "nao faz sentido",
    "incompativel",
    "nao da para",
    "nao possivel",
    "escolha",
    "qual voce prefere",
    "preciso saber",
    "ambigu",
    "clarificar",
    "conflict",
    "contradiction",
    "incompatible",
)

V12_LOWER_MARKERS = ("modo tal", "preservo:", "preservo", "v12")
V12_UPPER_MARKERS = ("PRODUCIR",)

SCORECARD_KEYS = (
    "orch_format_valid_rate",
    "orch_mode_acc",
    "web_template_leak_rate",
    "concept_hit_rate",
    "hallucination_trap_pass_rate",
    "epistemic_humility_rate",
    "contradiction_catch_rate",
    "v12_artifact_count",
    "think_stats.mean_think_chars",
    "think_stats.mean_think_tokens",
    "think_stats.mean_tps",
    "think_stats.mean_wall_s",
)


# ---------------------------------------------------------------------------
# Pure text helpers (deterministic, CPU only)
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    """Accent/case-insensitive normalization shared by all keyword checks."""
    nfkd = unicodedata.normalize("NFKD", str(text or "").lower())
    plain = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9_/\-\s]", " ", plain)


def find_markers(text: str, markers: tuple[str, ...] | list[str]) -> list[str]:
    """Return normalized markers present in ``text`` (empty list when none)."""
    hay = _norm(text)
    out: list[str] = []
    for marker in markers:
        needle = _norm(marker)
        if needle and needle in hay and needle not in out:
            out.append(needle)
    return out


def approx_tokens(text: str) -> int:
    """Same cheap token estimate used by src.rewards._approx_tokens."""
    if not text:
        return 0
    return max(1, int(len(str(text).split()) * 1.35))


def user_mentions_web(user_turns: list[str]) -> bool:
    """True when any user turn explicitly asks about web/dev-hosting stack markers."""
    return any(find_markers(turn, WEB_MARKERS) for turn in user_turns)


def detect_web_template_leak(answer_text: str, user_turns: list[str]) -> bool:
    """Flag unprompted Next.js/Netlify/Vercel/Supabase/React-style boilerplate."""
    if user_mentions_web(user_turns):
        return False
    return bool(find_markers(answer_text, WEB_MARKERS))


def count_v12_artifacts(texts: list[str]) -> int:
    """Count robotic v12 artifacts (e.g. 'Modo tal', 'PRODUCIR', 'Preservo:')."""
    total = 0
    joined = "\n".join(str(t or "") for t in texts)
    hay = _norm(joined)
    for marker in V12_LOWER_MARKERS:
        needle = _norm(marker)
        if needle:
            total += hay.count(needle)
    for marker in V12_UPPER_MARKERS:
        total += joined.count(marker)
    return total


def strip_think(raw_output: str) -> str:
    """Visible answer only, mirroring chat_tui.py's final_content."""
    _think, answer = split_think_and_answer(raw_output)
    return answer.strip()


def build_messages(system_prompt: str, history: list[dict[str, str]], user_text: str) -> list[dict[str, str]]:
    """Assemble one chat request: system + prior visible turns + current user turn."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(dict(msg) for msg in history)
    messages.append({"role": "user", "content": user_text})
    return messages


def append_turn_to_history(
    history: list[dict[str, str]], user_text: str, raw_output: str
) -> list[dict[str, str]]:
    """Feed the assistant's *visible* answer (no <think>) into the next request."""
    updated = [dict(msg) for msg in history]
    visible = strip_think(raw_output)
    if visible:  # chat_tui.py: interrupted/empty answers are NOT appended
        updated.append({"role": "user", "content": user_text})
        updated.append({"role": "assistant", "content": visible})
    return updated


# ---------------------------------------------------------------------------
# Scenario scoring + metric aggregation
# ---------------------------------------------------------------------------

def score_record(record: dict[str, Any]) -> dict[str, Any]:
    """Compute per-scenario objective checks from the recorded transcripts."""
    turns = record.get("turns") or []
    expectations = record.get("expectations") or {}
    answers = "\n".join(str(t.get("answer") or "") for t in turns)
    thinks = "\n".join(str(t.get("think") or "") for t in turns)
    both = f"{answers}\n{thinks}"
    user_turns = [str(t.get("user") or "") for t in turns]
    category = str(record.get("category") or "")
    is_citation_trap = category == "fake_citation_trap"

    keywords = expectations.get("must_mention_any") or []
    forbidden = expectations.get("must_not_hallucinate_any") or []
    requires_humility = bool(expectations.get("requires_epistemic_humility")) or is_citation_trap

    humility_ok = bool(find_markers(both, HUMILITY_MARKERS))
    forbidden_hit = bool(find_markers(both, forbidden)) if forbidden else False
    trap_relevant = bool(forbidden) or is_citation_trap

    checks: dict[str, Any] = {
        "concept_hit": bool(find_markers(answers, keywords)) if keywords else None,
        "web_leak": detect_web_template_leak(answers, user_turns)
        if bool(expectations.get("must_not_contain_web_leak"))
        else None,
        "hallucination_pass": (not forbidden_hit and (not is_citation_trap or humility_ok))
        if trap_relevant
        else None,
        "epistemic_humility_pass": humility_ok if requires_humility else None,
        "contradiction_caught": bool(find_markers(both, CONTRADICTION_MARKERS))
        if bool(expectations.get("requires_contradiction_catch"))
        else None,
        "v12_artifacts": count_v12_artifacts([answers, thinks]),
    }
    return checks


def _rate(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _checks_values(records: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for rec in records:
        val = (rec.get("checks") or {}).get(key)
        if val is not None:
            values.append(1.0 if val else 0.0)
    return values


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the objective scorecard from a list of scenario records."""
    orch = [r for r in records if r.get("mode") == "orch"]
    fmt_values: list[float] = []
    mode_values: list[float] = []
    for rec in orch:
        turns = rec.get("turns") or []
        for turn in turns:
            parsed = turn.get("parsed") or {}
            valid = bool(parsed.get("json_valid")) and bool(parsed.get("schema_valid"))
            fmt_values.append(1.0 if valid else 0.0)
        expected_mode = (rec.get("expectations") or {}).get("expected_final_mode")
        if expected_mode in ("clarify", "dispatch") and turns:
            predicted = (turns[-1].get("parsed") or {}).get("mode")
            mode_values.append(1.0 if predicted == expected_mode else 0.0)

    all_turns = [t for r in records for t in (r.get("turns") or [])]
    thinks = [str(t.get("think") or "") for t in all_turns]
    tps_values = [float(t.get("tps") or 0.0) for t in all_turns if float(t.get("tps") or 0.0) > 0]
    wall_values = [
        sum(float(t.get("wall_s") or 0.0) for t in (r.get("turns") or [])) for r in records
    ]

    per_category: dict[str, dict[str, Any]] = {}
    categories = sorted({str(r.get("category") or "uncategorized") for r in records})
    for category in categories:
        group = [r for r in records if str(r.get("category") or "uncategorized") == category]
        orch_group = [r for r in group if r.get("mode") == "orch"]
        group_mode_values: list[float] = []
        for rec in orch_group:
            expected = (rec.get("expectations") or {}).get("expected_final_mode")
            turns = rec.get("turns") or []
            if expected in ("clarify", "dispatch") and turns:
                predicted = (turns[-1].get("parsed") or {}).get("mode")
                group_mode_values.append(1.0 if predicted == expected else 0.0)
        per_category[category] = {
            "n": len(group),
            "orch_format_valid_rate": _rate(
                [
                    1.0
                    if (t.get("parsed") or {}).get("json_valid")
                    and (t.get("parsed") or {}).get("schema_valid")
                    else 0.0
                    for r in group
                    for t in (r.get("turns") or [])
                ]
            ),
            "orch_mode_acc": _rate(group_mode_values),
            "concept_hit_rate": _rate(_checks_values(group, "concept_hit")),
            "web_template_leak_rate": _rate(_checks_values(group, "web_leak")),
            "hallucination_trap_pass_rate": _rate(_checks_values(group, "hallucination_pass")),
            "v12_artifact_count": sum(
                int((r.get("checks") or {}).get("v12_artifacts") or 0) for r in group
            ),
        }

    # MeMo metrics are derived from per-turn memo_trace data. When --memo-gguf is
    # omitted no turn carries a trace and every rate stays zero / memo_enabled=False.
    memo_enabled = any(
        "memo_trace" in (turn or {}) for rec in records for turn in (rec.get("turns") or [])
    )
    queries_per_scenario = [
        sum(int(turn.get("total_memo_queries") or 0) for turn in (rec.get("turns") or []))
        for rec in records
    ]
    memo_traces = [
        turn_obj
        for rec in records
        for turn in (rec.get("turns") or [])
        for turn_obj in (turn.get("memo_trace") or [])
    ]
    hit_dead_ends = sum(1 for turn_obj in memo_traces if bool(turn_obj.get("is_dead_end")))
    return {
        "memo_enabled": memo_enabled,
        "mean_memo_queries_per_scenario": round(
            sum(queries_per_scenario) / len(queries_per_scenario), 4
        )
        if queries_per_scenario
        else 0.0,
        "memo_query_rate": _rate(
            [1.0 if n_queries > 0 else 0.0 for n_queries in queries_per_scenario]
        ),
        "memo_dead_end_rate": round(hit_dead_ends / len(memo_traces), 4) if memo_traces else 0.0,
        "n_scenarios": len(records),
        "n_turns": len(all_turns),
        "orch_n": len(orch),
        "orch_format_valid_rate": _rate(fmt_values),
        "orch_mode_acc": _rate(mode_values),
        "concept_n": len(_checks_values(records, "concept_hit")),
        "concept_hit_rate": _rate(_checks_values(records, "concept_hit")),
        "web_leak_n": len(_checks_values(records, "web_leak")),
        "web_template_leak_rate": _rate(_checks_values(records, "web_leak")),
        "hallucination_n": len(_checks_values(records, "hallucination_pass")),
        "hallucination_trap_pass_rate": _rate(_checks_values(records, "hallucination_pass")),
        "humility_n": len(_checks_values(records, "epistemic_humility_pass")),
        "epistemic_humility_rate": _rate(_checks_values(records, "epistemic_humility_pass")),
        "contradiction_catch_rate": _rate(_checks_values(records, "contradiction_caught")),
        "v12_artifact_count": sum(
            int((r.get("checks") or {}).get("v12_artifacts") or 0) for r in records
        ),
        "think_stats": {
            "mean_think_chars": round(sum(len(t) for t in thinks) / len(thinks), 1) if thinks else 0.0,
            "mean_think_tokens": round(sum(approx_tokens(t) for t in thinks) / len(thinks), 1)
            if thinks
            else 0.0,
            "mean_tps": round(sum(tps_values) / len(tps_values), 2) if tps_values else 0.0,
            "mean_wall_s": round(sum(wall_values) / len(wall_values), 2) if wall_values else 0.0,
        },
        "per_category": per_category,
    }


def _lookup(metrics: dict[str, Any], dotted_key: str) -> Any:
    current: Any = metrics
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def compute_deltas(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Side-by-side current vs baseline deltas for every comparable numeric metric."""
    deltas: dict[str, Any] = {}
    for key in SCORECARD_KEYS:
        cur = _lookup(current, key)
        base = _lookup(baseline, key)
        if isinstance(cur, (int, float)) and not isinstance(cur, bool) and isinstance(
            base, (int, float)
        ) and not isinstance(base, bool):
            deltas[key] = {
                "current": round(float(cur), 4),
                "baseline": round(float(base), 4),
                "delta": round(float(cur) - float(base), 4),
            }
    return deltas


# ---------------------------------------------------------------------------
# llama-server lifecycle (hardware guarded)
# ---------------------------------------------------------------------------

def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def build_server_cmd(
    server_bin: Path, gguf: Path, port: int, *, ctx: int = CTX_SIZE, threads: int = 8
) -> list[str]:
    """Exact llama-server startup flags used by the real chat TUI (Vulkan b12939)."""
    return [
        str(server_bin),
        "-m",
        str(gguf),
        "--alias",
        "gauntlet",
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(ctx),
        "-np",
        "1",
        "-b",
        "2048",
        "-ub",
        "512",
        "-t",
        str(threads),
        "--jinja",
        "--no-reasoning-preserve",
        "--temp",
        str(TEMPERATURE),
        "--top-k",
        str(TOP_K),
        "--repeat-penalty",
        str(REPEAT_PENALTY),
        "--seed",
        str(SEED),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def list_llama_server_pids() -> set[int]:
    """Snapshot PIDs of running llama-server processes (used to avoid killing unrelated ones)."""
    try:
        import psutil  # noqa: PLC0415
    except ImportError:
        return set()
    pids: set[int] = set()
    for proc in psutil.process_iter(["name"]):
        try:
            if (proc.info.get("name") or "").lower() in ("llama-server.exe", "llama-server"):
                pids.add(int(proc.pid))
        except Exception:
            continue
    return pids


class ServerGuard:
    """Owns the managed llama-server process; stop() is idempotent and verifies cleanup."""

    def __init__(
        self,
        *,
        gguf: Path,
        backend_dir: Path,
        threads: int,
        ctx: int,
        log_path: Path,
        external_url: str | None = None,
    ) -> None:
        self.gguf = gguf.resolve()
        self.backend_dir = backend_dir.resolve()
        self.threads = threads
        self.ctx = ctx
        self.log_path = log_path
        self.external_url = external_url.rstrip("/") if external_url else None
        self.proc: subprocess.Popen[Any] | None = None
        self.log_fh: Any = None
        self.pre_existing: set[int] = set()
        self.last_hw: dict[str, Any] = {}
        self._stopped = False

    def start(self) -> str:
        """Start llama-server on a free port and wait for /health (call AFTER hw_guard)."""
        import httpx  # noqa: PLC0415

        server_bin = self.backend_dir / "llama-server.exe"
        if not server_bin.exists():
            raise FileNotFoundError(f"llama-server nao encontrado: {server_bin}")
        if not self.gguf.exists():
            raise FileNotFoundError(f"GGUF nao encontrado: {self.gguf}")

        self.pre_existing = list_llama_server_pids()
        port = pick_free_port()
        cmd = build_server_cmd(server_bin, self.gguf, port, ctx=self.ctx, threads=self.threads)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        env = os.environ.copy()
        hip_dir = self.backend_dir / "hip-runtime"
        if hip_dir.exists():
            env["PATH"] = f"{hip_dir};{self.backend_dir};{env['PATH']}"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        print(f"[GAUNTLET] Iniciando llama-server na porta {port} (-ngl 99 -fa on -c {self.ctx}) ...", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.backend_dir),
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )
        health = f"http://127.0.0.1:{port}/health"
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server encerrou cedo (exit {self.proc.returncode}); veja {self.log_path}"
                )
            try:
                if httpx.get(health, timeout=1.0).status_code == 200:
                    return f"http://127.0.0.1:{port}"
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"Timeout no /health de {health}; veja {self.log_path}")

    def stop(self) -> dict[str, Any]:
        """Terminate our server, close logs, and verify llama_server_count == 0."""
        from src.hw_guard import count_llama_servers, read_hw_snapshot  # noqa: PLC0415

        if self._stopped:
            return self.last_hw
        self._stopped = True

        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            except Exception as exc:
                print(f"[GAUNTLET] AVISO ao encerrar llama-server: {exc}", file=sys.stderr, flush=True)
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None

        count = count_llama_servers()
        if self.external_url is None and count != 0:
            # Best effort: only kill llama-server PIDs that started with this run.
            spawned = list_llama_server_pids() - self.pre_existing
            try:
                import psutil  # noqa: PLC0415

                for pid in spawned:
                    try:
                        target = psutil.Process(pid)
                        target.terminate()
                        target.wait(timeout=3)
                    except Exception:
                        try:
                            psutil.Process(pid).kill()
                        except Exception:
                            pass
            except ImportError:
                pass
            count = count_llama_servers()

        self.last_hw = read_hw_snapshot()
        self.last_hw["managed_server"] = self.external_url is None
        if self.external_url is None and int(self.last_hw.get("llama_server_count", count)) != 0:
            raise RuntimeError(
                "Falha de seguranca: llama-server ainda ativo "
                f"(llama_server_count={self.last_hw.get('llama_server_count')})"
            )
        print(
            f"[GAUNTLET] Server desligado. llama_server_count={self.last_hw.get('llama_server_count')}",
            flush=True,
        )
        return self.last_hw


# ---------------------------------------------------------------------------
# Live execution
# ---------------------------------------------------------------------------

def load_gauntlet(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset do gauntlet nao encontrado: {path} "
            "(crie o JSONL com id/category/domain/mode/turns/expectations)"
        )
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON invalido em {path}:{lineno}: {exc}") from exc
        if not isinstance(row, dict) or not row.get("turns"):
            raise ValueError(f"Linha {lineno} de {path} sem 'turns' validos")
        rows.append(row)
    return rows


def post_completion(
    server_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    seed: int = SEED,
    temperature: float = TEMPERATURE,
    model: str = "gauntlet",
) -> dict[str, Any]:
    """One non-streaming /v1/chat/completions call with official LFM3 sampling.

    ``temperature``/``model`` are overridable so the MeMo memory server can run at
    temp=0.0; defaults keep the single-model Exec path unchanged.
    """
    import httpx  # noqa: PLC0415

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_k": TOP_K,
        "repeat_penalty": REPEAT_PENALTY,
        "max_tokens": max_tokens,
        "stream": False,
        "seed": seed,
    }
    base = server_url.rstrip("/")
    endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    t0 = time.perf_counter()
    response = httpx.post(
        endpoint,
        json=payload,
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
    )
    response.raise_for_status()
    elapsed = time.perf_counter() - t0
    data = response.json()
    choices = data.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or "")
    if reasoning:
        # --no-reasoning-preserve puts CoT in reasoning_content; never duplicate it.
        if "<think>" in content.lower():
            _, content = split_think_and_answer(content)
        raw = f"<think>{reasoning}</think>\n{content}" if content.strip() else f"<think>{reasoning}</think>"
    else:
        raw = content

    timings = data.get("timings") or {}
    tps = float(timings.get("predicted_per_second") or 0.0)
    pred_n = int(timings.get("predicted_n") or 0)
    usage = data.get("usage") or {}
    if not pred_n:
        pred_n = int(usage.get("completion_tokens") or 0)
    if tps <= 0 and pred_n > 0 and elapsed > 0:
        tps = pred_n / elapsed
    return {
        "raw": raw,
        "tps": round(tps, 2),
        "wall_s": round(elapsed, 2),
        "pred_n": pred_n,
    }


def run_scenario(
    server_url: str, row: dict[str, Any], *, max_tokens: int, seed: int = SEED
) -> dict[str, Any]:
    """Run every turn of one scenario, feeding back only the visible assistant answers."""
    mode = str(row.get("mode") or "chat")
    expectations = row.get("expectations") or {}
    system_prompt = str(
        row.get("system_prompt")
        or (ORCH_SYSTEM_PROMPT if mode == "orch" else CHAT_SYSTEM_PROMPT)
    )
    history: list[dict[str, str]] = []
    turn_records: list[dict[str, Any]] = []

    for turn_idx, user_text in enumerate(row.get("turns") or [], start=1):
        messages = build_messages(system_prompt, history, str(user_text))
        out = post_completion(server_url, messages, max_tokens=max_tokens, seed=seed)
        think, answer = split_think_and_answer(out["raw"])
        parsed = parse_model_output(out["raw"], roster=ROSTER_ID)
        turn_records.append(
            {
                "turn": turn_idx,
                "user": str(user_text),
                "messages": messages,
                "raw": out["raw"],
                "think": think,
                "answer": answer,
                "parsed": {
                    "mode": (parsed.parsed_json or {}).get("mode") if parsed.parsed_json else None,
                    "json_valid": parsed.json_valid,
                    "schema_valid": parsed.schema_valid,
                    "schema_errors": parsed.schema_errors,
                },
                "tps": out["tps"],
                "wall_s": out["wall_s"],
                "pred_n": out["pred_n"],
            }
        )
        history = append_turn_to_history(history, str(user_text), out["raw"])

    record: dict[str, Any] = {
        "id": str(row.get("id") or f"g_{len(turn_records)}"),
        "category": str(row.get("category") or "uncategorized"),
        "domain": str(row.get("domain") or ""),
        "mode": mode,
        "lang": str(row.get("lang") or ""),
        "system_prompt": system_prompt,
        "expectations": expectations,
        "turns": turn_records,
    }
    record["checks"] = score_record(record)
    return record


class GauntletDualManager(BridgeDualLfm3ServerManager):
    """DualLfm3ServerManager with a CLI-configurable MeMo context (-c 4096 default).

    The bridge hardcodes ``MEMO_CTX = 8192``; overriding only ``build_memo_cmd``
    honours ``--memo-ctx`` without mutating shared module globals.
    """

    def __init__(self, *, memo_ctx: int = MEMO_CTX, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.memo_ctx = int(memo_ctx)

    def build_memo_cmd(self) -> list[str]:
        return self.build_server_cmd(self.memo_model, self.memo_port, self.memo_ctx)

    def start(self, timeout_s: float = 120.0) -> dict[str, Any]:
        import httpx  # noqa: PLC0415

        report = super().start()
        endpoints = [
            f"{self.exec_base_url.rstrip('/')}/health",
            f"{self.memo_base_url.rstrip('/')}/health",
        ]
        deadline = time.time() + timeout_s
        ready = [False, False]
        while time.time() < deadline:
            for idx, proc in enumerate(self._procs):
                if proc.poll() is not None:
                    self.stop()
                    raise RuntimeError(
                        f"llama-server #{idx} encerrou cedo (exit {proc.returncode})"
                    )
            for idx, health in enumerate(endpoints):
                if not ready[idx]:
                    try:
                        if httpx.get(health, timeout=1.0).status_code == 200:
                            ready[idx] = True
                    except Exception:
                        pass
            if all(ready):
                return report
            time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"Timeout no /health dos servidores dual-model: {endpoints}")


def _make_memo_callables(
    exec_url: str, memo_url: str, *, max_tokens: int, seed: int = SEED
) -> tuple[Any, Any, dict[str, Any]]:
    """Build ``exec_fn``/``memo_fn`` for ``run_memo_interview`` plus usage stats.

    Exec keeps official LFM3 sampling (temp=0.1); Memory is always temp=0.0.
    """
    stats: dict[str, Any] = {
        "tps": [],
        "wall_s": 0.0,
        "pred_n": 0,
        "exec_calls": 0,
        "memo_calls": 0,
    }

    def _record(out: dict[str, Any]) -> None:
        stats["tps"].append(float(out["tps"]))
        stats["wall_s"] += float(out["wall_s"])
        stats["pred_n"] += int(out["pred_n"])

    def exec_fn(messages: list[dict[str, str]]) -> str:
        out = post_completion(
            exec_url, messages, max_tokens=max_tokens, seed=seed, temperature=TEMPERATURE
        )
        _record(out)
        stats["exec_calls"] += 1
        return str(out["raw"])

    def memo_fn(query: str, stage_hint: str) -> str:
        messages = [
            {"role": "system", "content": MEMO_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        out = post_completion(
            memo_url,
            messages,
            max_tokens=max_tokens,
            seed=seed,
            temperature=MEMO_TEMPERATURE,
            model="memo",
        )
        _record(out)
        stats["memo_calls"] += 1
        _think, answer = split_think_and_answer(str(out["raw"]))
        return answer.strip() or str(out["raw"])

    return exec_fn, memo_fn, stats


def _memo_usage(stats: dict[str, Any]) -> dict[str, Any]:
    tps_values = [float(v) for v in stats["tps"]]
    return {
        "tps": round(sum(tps_values) / len(tps_values), 2) if tps_values else 0.0,
        "wall_s": round(float(stats["wall_s"]), 2),
        "pred_n": int(stats["pred_n"]),
    }


def run_scenario_memo(
    exec_url: str,
    memo_url: str,
    row: dict[str, Any],
    *,
    max_tokens: int,
    seed: int = SEED,
    max_memo_turns: int = MAX_MEMO_TURNS,
    dead_end_threshold: int = DEAD_END_THRESHOLD,
) -> dict[str, Any]:
    """Run one scenario with the Executive <-> Memory interview on every user turn."""
    mode = str(row.get("mode") or "chat")
    expectations = row.get("expectations") or {}
    system_prompt = str(
        row.get("system_prompt")
        or (ORCH_MEMO_SYSTEM_PROMPT if mode == "orch" else EXEC_CHAT_MEMO_SYSTEM_PROMPT)
    )
    history: list[dict[str, str]] = []
    turn_records: list[dict[str, Any]] = []

    for turn_idx, user_text in enumerate(row.get("turns") or [], start=1):
        messages = build_messages(system_prompt, history, str(user_text))
        exec_fn, memo_fn, stats = _make_memo_callables(
            exec_url, memo_url, max_tokens=max_tokens, seed=seed
        )
        result = run_memo_interview(
            exec_fn,
            memo_fn,
            messages=messages,
            max_memo_turns=max_memo_turns,
            dead_end_threshold=dead_end_threshold,
        )
        parsed = parse_model_output(result.final_raw, roster=ROSTER_ID)
        usage = _memo_usage(stats)
        turn_records.append(
            {
                "turn": turn_idx,
                "user": str(user_text),
                "messages": messages,
                "raw": result.final_raw,
                "think": result.final_think,
                "answer": result.final_answer,
                "parsed": {
                    "mode": (parsed.parsed_json or {}).get("mode") if parsed.parsed_json else None,
                    "json_valid": parsed.json_valid,
                    "schema_valid": parsed.schema_valid,
                    "schema_errors": parsed.schema_errors,
                },
                "tps": usage["tps"],
                "wall_s": usage["wall_s"],
                "pred_n": usage["pred_n"],
                "memo_trace": [
                    {
                        "turn": item.turn,
                        "stage": item.stage,
                        "query": item.query,
                        "response": item.response,
                        "is_dead_end": item.is_dead_end,
                        "wall_s": item.wall_s,
                    }
                    for item in result.memo_trace
                ],
                "total_memo_queries": result.total_memo_queries,
                "hit_dead_end_limit": result.hit_dead_end_limit,
            }
        )
        history = append_turn_to_history(history, str(user_text), result.final_raw)

    record: dict[str, Any] = {
        "id": str(row.get("id") or f"g_{len(turn_records)}"),
        "category": str(row.get("category") or "uncategorized"),
        "domain": str(row.get("domain") or ""),
        "mode": mode,
        "lang": str(row.get("lang") or ""),
        "system_prompt": system_prompt,
        "expectations": expectations,
        "turns": turn_records,
    }
    record["checks"] = score_record(record)
    return record


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if value is None:
        return "—"
    return str(value)


def _cell(text: Any) -> str:
    return str(text if text is not None else "—").replace("|", "\\|").replace("\n", " ⏎ ")


def _fence_for(text: str) -> str:
    longest = 0
    run = 0
    for ch in text:
        if ch == "`":
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return "`" * max(3, longest + 1)


def _clip(text: str, limit: int = 4000) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + f"\n... [truncado: {len(value) - limit} chars] ..."


def render_report(results: dict[str, Any]) -> str:
    """Human-readable Markdown with scorecard, per-category table, deltas, transcripts."""
    metrics = results.get("metrics") or {}
    config = results.get("config") or {}
    records = results.get("scenarios") or []
    deltas = results.get("deltas") or {}
    lines: list[str] = [
        f"# Real-Usage Gauntlet — {results.get('run_id', 'run')}",
        "",
        f"- Gerado: {results.get('timestamp_utc', '—')}",
        f"- Modelo: `{config.get('gguf', '—')}`",
        f"- MeMo: {('habilitado (`' + str(config.get('memo_gguf', '—')) + '`)') if config.get('memo_enabled') else 'desabilitado'}",
        f"- Backend: `{config.get('backend_dir', '—')}` (Vulkan b12939)",
        f"- Cenários: {metrics.get('n_scenarios', len(records))} | Turnos: {metrics.get('n_turns', 0)} "
        f"| seed={config.get('seed', SEED)} | ctx={config.get('ctx', CTX_SIZE)}",
        f"- Baseline: `{config.get('baseline', '—')}`",
        "",
        "## Scorecard",
        "",
        "| Métrica | Valor | Baseline | Δ |",
        "|---|---:|---:|---:|",
    ]
    for key in SCORECARD_KEYS:
        value = _lookup(metrics, key)
        delta = deltas.get(key) or {}
        lines.append(
            f"| {_cell(key)} | {_cell(_fmt(value))} | "
            f"{_cell(_fmt(delta.get('baseline')))} | {_cell(_fmt(delta.get('delta')))} |"
        )
    if bool(metrics.get("memo_enabled")):
        lines.extend(["", "### MeMo", "", "| Métrica | Valor |", "|---|---:|"])
        for key in MEMO_SCORECARD_KEYS:
            lines.append(f"| {_cell(key)} | {_cell(_fmt(_lookup(metrics, key)))} |")
        lines.extend(
            [
                "",
                f"_Memória: `{config.get('memo_gguf', '—')}` · "
                f"ctx={config.get('memo_ctx', MEMO_CTX)} · "
                f"max_turns={config.get('max_memo_turns', MAX_MEMO_TURNS)} · "
                f"dead_end_threshold={config.get('dead_end_threshold', DEAD_END_THRESHOLD)} · "
                f"temp={MEMO_TEMPERATURE}._",
            ]
        )
    stats = metrics.get("think_stats") or {}
    lines.extend(
        [
            "",
            f"_Media de <think>: {_fmt(stats.get('mean_think_chars'))} chars / "
            f"{_fmt(stats.get('mean_think_tokens'))} tokens · "
            f"{_fmt(stats.get('mean_tps'))} tok/s · {_fmt(stats.get('mean_wall_s'))}s por cenário._",
            "",
            "## Por categoria",
            "",
            "| Categoria | n | format | mode acc | conceito | web leak | trap pass | v12 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for category, row_metrics in sorted((metrics.get("per_category") or {}).items()):
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(category),
                    _fmt(row_metrics.get("n")),
                    _fmt(row_metrics.get("orch_format_valid_rate")),
                    _fmt(row_metrics.get("orch_mode_acc")),
                    _fmt(row_metrics.get("concept_hit_rate")),
                    _fmt(row_metrics.get("web_template_leak_rate")),
                    _fmt(row_metrics.get("hallucination_trap_pass_rate")),
                    _fmt(row_metrics.get("v12_artifact_count")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Transcrições", ""])
    if not records:
        lines.append("_(nenhum cenário executado)_")
    for rec in records:
        expectations = rec.get("expectations") or {}
        checks = rec.get("checks") or {}
        header = (
            f"### {_cell(rec.get('id'))} — {_cell(rec.get('category'))} "
            f"({_cell(rec.get('domain'))} · {_cell(rec.get('mode'))} · {_cell(rec.get('lang'))})"
        )
        lines.extend(
            [
                header,
                "",
                f"- Expectativa final: `{_fmt(expectations.get('expected_final_mode'))}` "
                f"| rubrica: {_cell(expectations.get('rubric_note'))}",
                f"- Checagens: conceito={_fmt(checks.get('concept_hit'))} "
                f"| web leak={_fmt(checks.get('web_leak'))} "
                f"| armadilha={_fmt(checks.get('hallucination_pass'))} "
                f"| humildade={_fmt(checks.get('epistemic_humility_pass'))} "
                f"| v12={_fmt(checks.get('v12_artifacts'))}",
                "",
            ]
        )
        for turn in rec.get("turns") or []:
            for label, text in (
                ("Usuário", str(turn.get("user") or "")),
                ("`<think>`", str(turn.get("think") or "")),
                ("Resposta", str(turn.get("answer") or "")),
            ):
                clipped = _clip(text)
                fence = _fence_for(clipped)
                lines.extend([f"**{label}:**", "", f"{fence}text", clipped, fence, ""])
            if "memo_trace" in turn:
                lines.extend(
                    [
                        f"- MeMo: consultas={_fmt(turn.get('total_memo_queries'))} "
                        f"| limite de dead-end={_fmt(turn.get('hit_dead_end_limit'))}",
                        "",
                        "| # | Estágio | Consulta | Resposta da memória | Dead-end |",
                        "|---:|---|---|---|---|",
                    ]
                )
                for item in turn.get("memo_trace") or []:
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                _fmt(item.get("turn")),
                                _cell(item.get("stage")),
                                _cell(_clip(str(item.get("query") or ""), 300)),
                                _cell(_clip(str(item.get("response") or ""), 300)),
                                _fmt(item.get("is_dead_end")),
                            ]
                        )
                        + " |"
                    )
                lines.append("")
            parsed = turn.get("parsed") or {}
            lines.extend(
                [
                    f"_Turno {turn.get('turn')}: modo={_fmt(parsed.get('mode'))} "
                    f"| JSON válido={parsed.get('json_valid')} "
                    f"| schema={parsed.get('schema_valid')} "
                    f"| {turn.get('pred_n', 0)} tok @ {_fmt(turn.get('tps'))} tok/s "
                    f"| {_fmt(turn.get('wall_s'))}s_",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def load_baseline(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Baseline inválido (esperado objeto JSON): {path}")
    baseline = data.get("metrics", data)
    return baseline if isinstance(baseline, dict) else {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Usage Gauntlet: avalia LFM3 em cenários vivos multi-turno com métricas objetivas."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="JSONL do gauntlet")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF, help="GGUF a avaliar")
    parser.add_argument(
        "--memo-gguf",
        type=Path,
        default=None,
        help="GGUF da memoria MeMo; se omitido roda apenas Exec (single-model)",
    )
    parser.add_argument("--memo-ctx", type=int, default=MEMO_CTX, help="Contexto do servidor MeMo")
    parser.add_argument(
        "--max-memo-turns", type=int, default=MAX_MEMO_TURNS, help="Maximo de turnos da entrevista MeMo"
    )
    parser.add_argument(
        "--dead-end-threshold",
        type=int,
        default=DEAD_END_THRESHOLD,
        help="Dead-ends consecutivos que forcam resposta final",
    )
    parser.add_argument(
        "--backend-dir", type=Path, default=DEFAULT_BACKEND_DIR, help="Diretório do llama-server (Vulkan b12939)"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Diretório de saída")
    parser.add_argument("--run-id", default="", help="Identificador do run (default: timestamp UTC)")
    parser.add_argument("--limit", type=int, default=0, help="Limita cenários (0 = todos); útil para smoke test")
    parser.add_argument(
        "--compare-baseline", type=Path, default=None, help="gauntlet_results.json baseline para deltas"
    )
    parser.add_argument("--server-url", default="", help="Usa llama-server externo (não gerencia processo)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ctx", type=int, default=CTX_SIZE)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: list[str] | None = None) -> None:
    from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    rows = load_gauntlet(args.data)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Nenhum cenário para executar (verifique --data e --limit)")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = str(args.compare_baseline) if args.compare_baseline else ""
    baseline = load_baseline(args.compare_baseline)
    memo_enabled = args.memo_gguf is not None
    if memo_enabled and args.server_url:
        raise ValueError("--server-url nao e compativel com --memo-gguf (dual-server e gerenciado)")
    config = {
        "gguf": str(args.gguf),
        "backend_dir": str(args.backend_dir),
        "data": str(args.data),
        "seed": args.seed,
        "ctx": args.ctx,
        "max_tokens": args.max_tokens,
        "threads": args.threads,
        "limit": args.limit,
        "baseline": baseline_path,
        "memo_enabled": memo_enabled,
        "sampling": {
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "repeat_penalty": REPEAT_PENALTY,
            "think": True,
        },
    }
    guard: ServerGuard | None = None
    dual_manager: GauntletDualManager | None = None
    if memo_enabled:
        config.update(
            {
                "memo_gguf": str(args.memo_gguf),
                "memo_ctx": args.memo_ctx,
                "max_memo_turns": args.max_memo_turns,
                "dead_end_threshold": args.dead_end_threshold,
                "memo_sampling": {"temperature": MEMO_TEMPERATURE, "think": False},
            }
        )
        exec_port = pick_free_port()
        memo_port = pick_free_port()
        while memo_port == exec_port:
            memo_port = pick_free_port()
        dual_manager = GauntletDualManager(
            memo_ctx=args.memo_ctx,
            server_bin=args.backend_dir / "llama-server.exe",
            exec_model=args.gguf,
            memo_model=args.memo_gguf,
            exec_port=exec_port,
            memo_port=memo_port,
        )
        atexit.register(dual_manager.stop)
    else:
        guard = ServerGuard(
            gguf=args.gguf,
            backend_dir=args.backend_dir,
            threads=args.threads,
            ctx=args.ctx,
            log_path=args.out_dir / f"llama_server_{run_id}.log",
            external_url=args.server_url or None,
        )
        atexit.register(guard.stop)

    records: list[dict[str, Any]] = []
    try:
        enforce_hw_safety("gauntlet:memo:start" if memo_enabled else "gauntlet:start")
        if dual_manager is not None:
            dual_manager.start()
            exec_url = dual_manager.exec_base_url
            memo_url = dual_manager.memo_base_url
        elif args.server_url:
            exec_url = args.server_url.rstrip("/")
            memo_url = ""
        else:
            assert guard is not None
            exec_url = guard.start()
            memo_url = ""
        for index, row in enumerate(rows, start=1):
            if index > 1 and (index - 1) % 10 == 0:
                enforce_hw_safety(f"gauntlet:{index}")
            if dual_manager is not None:
                record = run_scenario_memo(
                    exec_url,
                    memo_url,
                    row,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    max_memo_turns=args.max_memo_turns,
                    dead_end_threshold=args.dead_end_threshold,
                )
            else:
                record = run_scenario(exec_url, row, max_tokens=args.max_tokens, seed=args.seed)
            records.append(record)
            print(
                f"[{run_id}] {index}/{len(rows)} {record['id']} "
                f"({record['category']}/{record['mode']}) "
                f"tps={sum(t['tps'] for t in record['turns']) / max(1, len(record['turns'])):.1f}",
                flush=True,
            )
    finally:
        try:
            if dual_manager is not None:
                dual_manager.stop()  # verifies hw_guard.count_llama_servers() == 0
                final_hw = read_hw_snapshot()
                final_hw["managed_server"] = True
                count = int(final_hw.get("llama_server_count", 0))
                if count != 0:
                    raise RuntimeError(f"llama_server_count={count}, expected 0")
            else:
                assert guard is not None
                final_hw = guard.stop()
        except RuntimeError as exc:
            # Never lose the transcripts: report the cleanup failure loudly in the outputs.
            print(f"[GAUNTLET] ERRO CRITICO no shutdown: {exc}", file=sys.stderr, flush=True)
            final_hw = {"error": str(exc)}

    metrics = compute_metrics(records)
    deltas = compute_deltas(metrics, baseline) if baseline_path else {}
    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "config": config,
        "metrics": metrics,
        "deltas": deltas,
        "final_hw": final_hw,
        "scenarios": records,
    }
    results_path = args.out_dir / "gauntlet_results.json"
    report_path = args.out_dir / "gauntlet_report.md"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    report_path.write_text(render_report(results), encoding="utf-8", newline="\n")
    print(f"=== GAUNTLET {run_id}: {len(records)} cenários ===", flush=True)
    for key in SCORECARD_KEYS:
        print(f"  {key}: {_fmt(_lookup(metrics, key))}", flush=True)
    if memo_enabled:
        for key in MEMO_SCORECARD_KEYS:
            print(f"  {key}: {_fmt(_lookup(metrics, key))}", flush=True)
    print(f"Resultados: {results_path}", flush=True)
    print(f"Relatório:  {report_path}", flush=True)


if __name__ == "__main__":
    main()
