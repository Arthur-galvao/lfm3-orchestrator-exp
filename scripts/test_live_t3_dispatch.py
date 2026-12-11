"""Stage 5 live end-to-end T3 dispatch test: local LFM3-1.7B -> OpenCode free worker.

Starts llama-server (b12939, port 8197, ctx 8192) on the T3-v23 + WSP/DAWE GGUF,
asks it (exact T3 orchestrator system prompt from data/v23_t3 training rows, same
as scripts/smoke_t3_v23.py) to delegate an is_prime task, parses the REAL
<tool_call><function=delegate_task> block with
scripts.train_eggroll_absurd.parse_tool_calls, actually runs the extracted brief
on `opencode run -m opencode/hy4-flash-free` (free worker, zero paid quota),
feeds the real worker output back to the local model as a tool-result message,
and saves the full transcript to outputs/stage5_final/live_t3_dispatch_transcript.md.

Notes:
- The default opencode DB on this machine belongs to the T3-hosted v2 server
  (schema without a `session` table for the 1.x CLI), so the worker subprocess
  runs with an isolated XDG_DATA_HOME; the main DB is never touched.
- The worker brief runs with cwd=ROOT and a 120s timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import httpx  # noqa: E402

from scripts.sweep_thinking_effort import (  # noqa: E402
    DEFAULT_BACKEND_DIR,
    build_server_cmd,
    post_chat,
)
from scripts.train_eggroll_absurd import parse_tool_calls  # noqa: E402
from scripts.smoke_t3_v23 import SYSTEM  # noqa: E402
from src.hw_guard import count_llama_servers, enforce_hw_safety  # noqa: E402

GGUF = ROOT / "outputs" / "wsp_dawe_t3_v23_a05" / "lfm3-wsp-dawe-Q8_0.gguf"
OUT = ROOT / "outputs" / "stage5_final" / "live_t3_dispatch_transcript.md"
LOG = ROOT / "outputs" / "stage5_final" / "live_t3_dispatch_server.log"
WORKER_DATA = ROOT / "outputs" / "stage5_final" / "opencode_worker_data"
PORT = 8197
HOST = "127.0.0.1"
CTX = 8192
WORKER_MODEL = "opencode/tinsel-alpha-free"
WORKER_TIMEOUT_S = 120

TURN1_USER = (
    "preciso de uma funcao python is_prime(n) rapida e verificada com 5 casos de "
    "borda (0, 1, 2, 17, 100); delega pro worker gratis do opencode e me traz o resumo"
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _fence(text: str) -> str:
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def _block(title: str, text: str) -> list[str]:
    fence = _fence(text)
    return [f"**{title}:**", "", f"{fence}text", text.rstrip(), fence, ""]


def start_server() -> tuple[subprocess.Popen, object]:
    server_bin = DEFAULT_BACKEND_DIR / "llama-server.exe"
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server nao encontrado: {server_bin}")
    if not GGUF.exists():
        raise FileNotFoundError(f"GGUF nao encontrado: {GGUF}")
    enforce_hw_safety("live_t3_dispatch:start")
    cmd = build_server_cmd(
        server_bin, GGUF, PORT, budget=-1, ctx=CTX, threads=8, seed=42, alias="live-t3-dispatch"
    )
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log_fh = LOG.open("w", encoding="utf-8", errors="replace")
    env = os.environ.copy()
    hip_dir = DEFAULT_BACKEND_DIR / "hip-runtime"
    if hip_dir.exists():
        env["PATH"] = f"{hip_dir};{DEFAULT_BACKEND_DIR};{env['PATH']}"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd, cwd=str(DEFAULT_BACKEND_DIR), stdout=log_fh, stderr=subprocess.STDOUT,
        env=env, creationflags=flags,
    )
    health = f"http://{HOST}:{PORT}/health"
    deadline = time.perf_counter() + 180.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            raise RuntimeError(f"llama-server encerrou cedo (exit {proc.returncode}); veja {LOG}")
        try:
            if httpx.get(health, timeout=1.0).status_code == 200:
                return proc, log_fh
        except Exception:
            pass
        time.sleep(0.25)
    stop_server(proc, log_fh)
    raise TimeoutError(f"Timeout no /health de {health}; veja {LOG}")


def stop_server(proc: subprocess.Popen, log_fh) -> None:  # noqa: ANN001
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    except Exception as exc:
        print(f"[live-t3] AVISO ao encerrar llama-server: {exc}", file=sys.stderr, flush=True)
    finally:
        try:
            log_fh.close()
        except Exception:
            pass


def _resolve_opencode() -> str:
    """Resolve the real opencode.exe, never the .cmd shim.

    On Windows the npm `opencode.cmd` shim spawns opencode.exe as a child;
    subprocess timeouts kill only the shim, leaving opencode.exe orphaned
    while holding the stdout pipe, so communicate() hangs forever.
    """
    direct = shutil.which("opencode.exe")
    if direct:
        return direct
    appdata = os.environ.get("APPDATA", "")
    real_exe = Path(appdata) / "npm" / "node_modules" / "opencode-ai" / "bin" / "opencode.exe"
    if real_exe.exists():
        return str(real_exe)
    return shutil.which("opencode") or "opencode"


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt" and proc.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True, timeout=15,
        )
    if proc.poll() is None:
        proc.kill()


def run_worker(brief: str) -> dict:
    """Run the extracted brief on the free OpenCode worker (isolated data dir)."""
    opencode_cmd = _resolve_opencode()
    WORKER_DATA.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XDG_DATA_HOME"] = str(WORKER_DATA)
    t0 = time.perf_counter()
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        [opencode_cmd, "run", "-m", WORKER_MODEL, brief],
        cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", creationflags=flags,
    )
    try:
        stdout, stderr = proc.communicate(timeout=WORKER_TIMEOUT_S)
        return {
            "cmd": f"{opencode_cmd} run -m {WORKER_MODEL} <brief>",
            "exit_code": proc.returncode,
            "stdout": _ANSI_RE.sub("", stdout or ""),
            "stderr": _ANSI_RE.sub("", stderr or ""),
            "wall_s": round(time.perf_counter() - t0, 2),
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except Exception:
            stdout, stderr = "", ""
        return {
            "cmd": f"{opencode_cmd} run -m {WORKER_MODEL} <brief>",
            "exit_code": None,
            "stdout": _ANSI_RE.sub("", stdout or ""),
            "stderr": _ANSI_RE.sub("", stderr or ""),
            "wall_s": round(time.perf_counter() - t0, 2),
            "timeout": True,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", type=Path, default=GGUF, help="GGUF to serve (default: T3-v23 DAWE)")
    parser.add_argument("--out", type=Path, default=OUT, help="Transcript output .md path")
    parser.add_argument(
        "--worker-model",
        default="opencode/tinsel-alpha-free",
        help="OpenCode worker model (default: opencode/tinsel-alpha-free; zero paid quota)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    global GGUF, OUT, LOG, WORKER_DATA, WORKER_MODEL
    args = build_arg_parser().parse_args(argv)
    GGUF = args.gguf.resolve()
    OUT = args.out.resolve()
    LOG = OUT.parent / "live_t3_dispatch_server.log"
    WORKER_DATA = OUT.parent / "opencode_worker_data"
    WORKER_MODEL = args.worker_model
    if count_llama_servers() != 0:
        raise SystemExit("llama-server already running; refusing to start (not touching it)")

    record: dict = {
        "gguf": str(GGUF), "port": PORT, "ctx": CTX, "worker_model": WORKER_MODEL,
        "turn1_user": TURN1_USER, "error": "",
    }
    proc = None
    log_fh = None
    try:
        proc, log_fh = start_server()
        url = f"http://{HOST}:{PORT}"
        sysmsg = {"role": "system", "content": SYSTEM}

        t1 = post_chat(url, [sysmsg, {"role": "user", "content": TURN1_USER}],
                       max_tokens=1024, seed=123)
        record["turn1"] = {k: t1[k] for k in ("raw", "think", "answer", "wall_s", "pred_n", "tps")}

        calls = parse_tool_calls(t1["answer"] or t1["raw"])
        delegate = next((c for c in calls if c.function_name == "delegate_task"), None)
        record["tool_call_parsed"] = delegate is not None
        record["all_functions"] = [c.function_name for c in calls]
        if delegate is not None:
            record["delegate_raw"] = delegate.raw
            record["delegate_params"] = delegate.parameters
            record["role"] = delegate.parameters.get("role", "")
            brief = (delegate.parameters.get("task") or "").strip() or (
                delegate.parameters.get("title") or ""
            ).strip()
            record["brief_source"] = "task" if (delegate.parameters.get("task") or "").strip() else "title"
        else:
            record["delegate_raw"] = ""
            record["delegate_params"] = {}
            record["role"] = ""
            record["brief_source"] = ""
            brief = ""
        record["brief"] = brief

        if brief:
            record["worker"] = run_worker(brief)
        else:
            record["worker"] = {
                "cmd": "", "exit_code": None, "stdout": "", "stderr": "",
                "wall_s": 0.0, "timeout": False,
            }

        worker_out = (record["worker"]["stdout"] or "").strip()
        if worker_out:
            # The external worker run can take ~100s; if llama-server died in
            # the meantime, restart the same GGUF for Turn-2 synthesis only.
            record["server_restarted_for_turn2"] = proc.poll() is not None
            if record["server_restarted_for_turn2"]:
                try:
                    log_fh.close()
                except Exception:
                    pass
                proc, log_fh = start_server()
            t2 = post_chat(
                url,
                [
                    sysmsg,
                    {"role": "user", "content": TURN1_USER},
                    {"role": "assistant", "content": t1["raw"]},
                    {"role": "tool", "content": worker_out},
                ],
                max_tokens=1024, seed=124,
            )
            record["turn2"] = {k: t2[k] for k in
                               ("raw", "think", "answer", "wall_s", "pred_n", "tps")}
        else:
            record["turn2"] = {"raw": "", "think": "", "answer": "",
                               "wall_s": 0.0, "pred_n": 0, "tps": 0.0}
    except Exception as exc:  # recorded in transcript; server still stopped in finally
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None and log_fh is not None:
            stop_server(proc, log_fh)
        elif proc is not None:
            stop_server(proc, open(os.devnull, "w"))

    record["llama_server_count_after"] = count_llama_servers()

    t1 = record.get("turn1") or {}
    t2 = record.get("turn2") or {}
    worker = record.get("worker") or {}
    checks = {
        "tool_call_parsed": bool(record.get("tool_call_parsed")),
        "brief_nonempty": bool(record.get("brief")),
        "worker_exit_0": worker.get("exit_code") == 0,
        "worker_output_nonempty": bool((worker.get("stdout") or "").strip()),
        "turn2_nonempty": bool((t2.get("answer") or "").strip()),
        "final_mentions_is_prime":
            "is_prime" in ((t2.get("answer") or "") + (t2.get("raw") or "")),
    }
    record["checks"] = checks
    record["pass"] = all(checks.values()) and not record["error"] \
        and record["llama_server_count_after"] == 0

    lines = [
        "# Live End-to-End T3 Dispatch Test — LFM3 orchestrator -> OpenCode free worker",
        "",
        f"- GGUF: `{GGUF}`",
        f"- llama-server: b12939 porta {PORT} ctx {CTX} temp=0.1 (reasoning-budget=-1)",
        f"- System: exact T3 orchestrator prompt from smoke_t3_v23.py / data/v23_t3 rows",
        f"- Worker: `{WORKER_MODEL}` via `opencode run` (timeout {WORKER_TIMEOUT_S}s, "
        "isolated XDG_DATA_HOME — main opencode DB untouched)",
        f"- llama_server_count after: {record['llama_server_count_after']}",
        f"- server_restarted_for_turn2: {record.get('server_restarted_for_turn2')}",
        f"- Verdict: {'PASS' if record['pass'] else 'FAIL'}",
        "",
        "## Checks",
        "",
    ]
    for name, ok in checks.items():
        lines.append(f"- {name}: {'PASS' if ok else 'FAIL'}")
    if record["error"]:
        lines += ["", f"- Error: `{record['error']}`"]
    lines += ["", "## Turn 1", ""]
    lines += _block("User", TURN1_USER)
    lines += _block("Model raw", t1.get("raw", ""))
    lines += [
        f"- latency: {t1.get('wall_s')}s · predicted_tokens: {t1.get('pred_n')} · "
        f"tps: {t1.get('tps')}",
        f"- tool_call_parsed: {record.get('tool_call_parsed')} · functions: "
        f"{record.get('all_functions')}",
        f"- role: `{record.get('role', '')}` · brief_source: `{record.get('brief_source', '')}`",
        "",
    ]
    lines += _block("delegate_task raw XML",
                    record.get("delegate_raw", "") or "(none)")
    lines += ["**delegate_task parameters:**", "",
              "```json", json.dumps(record.get("delegate_params", {}),
                                     ensure_ascii=False, indent=2), "```", ""]
    lines += _block("Extracted brief sent to worker", record.get("brief", "") or "(empty)")
    lines += [
        "## OpenCode free worker (real run)", "",
        f"- cmd: `{worker.get('cmd', '')}`",
        f"- exit_code: {worker.get('exit_code')} · timeout: {worker.get('timeout')} · "
        f"wall_s: {worker.get('wall_s')}",
        "",
    ]
    lines += _block("Worker stdout", worker.get("stdout", "") or "(empty)")
    if (worker.get("stderr") or "").strip():
        lines += _block("Worker stderr", worker["stderr"])
    lines += ["## Turn 2 — final synthesis", ""]
    lines += _block("Tool result fed back (worker stdout)", worker.get("stdout", "") or "(empty)")
    lines += _block("Model raw", t2.get("raw", ""))
    lines += _block("Final answer (answer part)", t2.get("answer", "") or "(empty)")
    lines += [
        f"- latency: {t2.get('wall_s')}s · predicted_tokens: {t2.get('pred_n')} · "
        f"tps: {t2.get('tps')}",
        "",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"tool_call_parsed={record.get('tool_call_parsed')} role={record.get('role', '')!r}")
    print(f"brief_source={record.get('brief_source')} brief_chars={len(record.get('brief', ''))}")
    print(f"opencode_exit_code={worker.get('exit_code')} worker_wall_s={worker.get('wall_s')}")
    print(f"turn1_latency_s={t1.get('wall_s')} turn2_latency_s={t2.get('wall_s')}")
    print(f"llama_server_count={record['llama_server_count_after']}")
    print(f"PASS={record['pass']}")
    print(f"transcript: {OUT}")
    return 0 if record["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
