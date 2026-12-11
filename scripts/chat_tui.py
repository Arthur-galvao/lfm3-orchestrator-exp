"""Self-contained minimal TUI chat harness for the 3 local LFM3-1.7B models.

Starts llama-server.exe on demand for whichever model you select, switches models
cleanly (freeing VRAM), streams full untruncated output with generous context/output
limits, and guarantees llama-server.exe is closed when the TUI exits.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

import httpx
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import ROSTER_ID, ROSTER_OOD, build_system_prompt  # noqa: E402
from src.grounded_memo import get_default_store  # noqa: E402
from src.memo_bridge import (  # noqa: E402
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    EXEC_CHAT_SYSTEM_PROMPT,
    MEMO_SYSTEM_PROMPT,
    MemoInterviewResult,
    MemoTurn,
    build_orch_memo_system_prompt,
    check_dual_lfm3_vram_budget,
    run_memo_interview,
    strip_think_blocks,
)

ORCH_SYSTEM_PROMPT = build_system_prompt(ROSTER_ID)
ORCH_MEMO_SYSTEM_PROMPT = build_orch_memo_system_prompt(ROSTER_ID)
SERVER_BIN = ROOT / ".tools" / "llama-vulkan-b12939" / "llama-server.exe"
SERVER_LOG = ROOT / "logs" / "chat-tui-server.log"
MEMO_SERVER_LOG = ROOT / "logs" / "chat-tui-memo-server.log"
MEMO_DEPOSIT_GGUF = ROOT / "outputs" / "export_memo_deposit_v3" / "memo_deposit_v3_q8_0.gguf"
CHATS_DIR = ROOT / "logs" / "chats"
MEMO_BACKENDS = ("grounded", "neural")
ROSTERS = {"id": ROSTER_ID, "ood": ROSTER_OOD}

# (id, label, color, gguf_path)
MODELS: list[tuple[str, str, str, Path]] = [
    (
        "lfm3-exec-v21",
        "Exec v21 (1.7B #1 Held-Out 5.59/10; ID 0.868, Stress 0.834, Trap 87.5% medidos c/ MeMo-v3 neural)",
        "bright_yellow",
        ROOT / "outputs" / "export_exec_v21" / "exec_v21_sft_q8_0.gguf",
    ),
    (
        "lfm3-exec-v22-evolved",
        "Exec v22 Evolved (Layer-Wise Merge; Held-Out 5.11/10, 0 loops, respostas longas)",
        "bright_green",
        ROOT / "outputs" / "export_exec_v22_evolved" / "exec_v22_evolved_q8_0.gguf",
    ),
    (
        "lfm3-stage2-v13-a50",
        "Stage2 v13_a50 (OOD 0.881 + Multi-turno)",
        "bright_cyan",
        ROOT / "outputs" / "export_stage2_champion" / "stage2_champion_v13_a50_q8_0.gguf",
    ),
    (
        "lfm3-stage2-v13",
        "Stage2 v13 (Critico Multi-turno)",
        "bright_blue",
        ROOT / "outputs" / "export_stage2_v13" / "stage2_v13_q8_0.gguf",
    ),
    (
        "lfm3-stage1-v10-a80",
        "Stage1 v10_a80 (Campeao Stage1 — Stress 0.828)",
        "bright_white",
        ROOT / "outputs" / "export_stage1_champion" / "stage1_champion_v10_a80_q8_0.gguf",
    ),
    (
        "lfm3-v6-gen5",
        "v6 Gen 5 (EGGROLL)",
        "bright_magenta",
        ROOT / "outputs" / "export_eggroll_v6" / "eggroll_v6_gen5_q8_0.gguf",
    ),
    (
        "lfm3-soup-a25",
        "soup_a25 (Anterior)",
        "cyan",
        ROOT / "outputs" / "export_champion" / "champion_q8_0.gguf",
    ),
    (
        "lfm3-base",
        "Base Vanilla",
        "green",
        ROOT / "outputs" / "export_base" / "lfm3_base_q8_0.gguf",
    ),
    (
        "lfm3-t3-v23-dawe",
        "T3-v23 + WSP/DAWE alpha=0.5 (5/6 semantic smoke)",
        "red",
        ROOT / "outputs" / "wsp_dawe_t3_v23_a05" / "lfm3-wsp-dawe-Q8_0.gguf",
    ),
    (
        "lfm3-t3-v23-eggroll",
        "T3-v23 + DAWE + Cosine EGGROLL",
        "magenta",
        ROOT / "outputs" / "export_t3_v23_eggroll" / "t3_v23_eggroll_q8_0.gguf",
    ),
    (
        "lfm3-t3-v24-champion",
        "T3-v24 Champion",
        "bright_red",
        ROOT / "outputs" / "export_v24_champion" / "v24_champion_q8_0.gguf",
    ),
    (
        "lfm3-t3-v24-soup085",
        "T3-v24 Soup 0.85",
        "bright_magenta",
        ROOT / "outputs" / "v24_soup" / "v24_soup_best_q8_0.gguf",
    ),
    (
        "lfm3-t3-v25-champion",
        "T3-v25 Champion",
        "bright_yellow",
        ROOT / "outputs" / "export_v25_champion" / "v25_champion_q8_0.gguf",
    ),
    (
        "lfm3-t3-v26-orch",
        "T3-v26 Orch Specialist (soup 0.65; #1 1.7B Orch 6.63/6.22 blind)",
        "bright_green",
        ROOT / "outputs" / "export_v26_champion" / "v26_champion_q8_0.gguf",
    ),
]

MODEL_BY_ID: dict[str, tuple[str, str, str, Path]] = {m[0]: m for m in MODELS}

MODEL_ALIASES: dict[str, int] = {
    "1": 0,
    "v21": 0,
    "exec": 0,
    "exec_v21": 0,
    "champ": 0,
    "lfm3-exec-v21": 0,
    "2": 1,
    "v22": 1,
    "evolved": 1,
    "exec_v22": 1,
    "lfm3-exec-v22-evolved": 1,
    "3": 2,
    "stage2": 2,
    "v13a50": 2,
    "v13_a50": 2,
    "lfm3-stage2-v13-a50": 2,
    "4": 3,
    "v13": 3,
    "lfm3-stage2-v13": 3,
    "5": 4,
    "stage1": 4,
    "v10a80": 4,
    "v10_a80": 4,
    "lfm3-stage1-v10-a80": 4,
    "6": 5,
    "v6": 5,
    "gen5": 5,
    "lfm3-v6-gen5": 5,
    "7": 6,
    "soup": 6,
    "soup_a25": 6,
    "lfm3-soup-a25": 6,
    "8": 7,
    "base": 7,
    "lfm3-base": 7,
    "9": 8,
    "v23dawe": 8,
    "dawe": 8,
    "lfm3-t3-v23-dawe": 8,
    "10": 9,
    "v23eggroll": 9,
    "eggroll": 9,
    "lfm3-t3-v23-eggroll": 9,
    "11": 10,
    "v24": 10,
    "v24champion": 10,
    "v24_champion": 10,
    "lfm3-t3-v24-champion": 10,
    "12": 11,
    "v24soup085": 11,
    "v24_soup_085": 11,
    "v24soup": 11,
    "lfm3-t3-v24-soup085": 11,
    "13": 12,
    "v25": 12,
    "v25champion": 12,
    "v25_champion": 12,
    "lfm3-t3-v25-champion": 12,
    "14": 13,
    "v26": 13,
    "v26orch": 13,
    "v26_orch": 13,
    "v26_soup_065": 13,
    "lfm3-t3-v26-orch": 13,
}


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _create_kill_on_close_job() -> int | None:
    """Create a Windows Job Object that kills child processes if Python exits/closes."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        JobObjectExtendedLimitInformation = 9

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_proc_to_job(job: int | None, proc: subprocess.Popen) -> None:
    if os.name != "nt" or not job:
        return
    try:
        ctypes.windll.kernel32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle)))
    except Exception:
        pass


class ModelServerManager:
    """Manages local llama-server.exe process(es) (Exec + optional MeMo) bound to this TUI."""

    def __init__(
        self,
        *,
        server_bin: Path = SERVER_BIN,
        ctx_size: int = 131072,
        memo_ctx_size: int = 4096,
        threads: int = 8,
        host: str = "127.0.0.1",
        external_url: str | None = None,
        external_memo_url: str | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.ctx_size = ctx_size
        self.memo_ctx_size = memo_ctx_size
        self.threads = threads
        self.host = host
        self.external_url = external_url.rstrip("/") if external_url else None
        self.external_memo_url = external_memo_url.rstrip("/") if external_memo_url else None
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.active_model_id: str | None = None
        self._log_fh = None
        self.memo_proc: subprocess.Popen | None = None
        self.memo_port: int | None = None
        self.memo_gguf_active: Path | None = None
        self._memo_log_fh = None
        self._job = (
            _create_kill_on_close_job()
            if not (self.external_url and self.external_memo_url)
            else None
        )

    @property
    def base_url(self) -> str:
        if self.external_url:
            return self.external_url
        if not self.port:
            raise RuntimeError("Nenhum modelo carregado ainda.")
        return f"http://{self.host}:{self.port}/v1"

    @property
    def memo_base_url(self) -> str:
        if self.external_memo_url:
            return self.external_memo_url
        if not self.memo_port:
            raise RuntimeError("Servidor MeMo nao esta carregado.")
        return f"http://{self.host}:{self.memo_port}/v1"

    def build_server_cmd(self, model_id: str, port: int) -> list[str]:
        _, _, _, gguf_path = MODEL_BY_ID[model_id]
        return [
            str(self.server_bin),
            "-m",
            str(gguf_path),
            "--alias",
            model_id,
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(self.ctx_size),
            "-np",
            "1",
            "-b",
            "2048",
            "-ub",
            "512",
            "-t",
            str(self.threads),
            "--jinja",
            "--no-reasoning-preserve",
            "--temp",
            "0.1",
            "--top-k",
            "50",
            "--repeat-penalty",
            "1.1",
            "--host",
            self.host,
            "--port",
            str(port),
        ]

    def build_memo_server_cmd(self, gguf_path: Path, port: int) -> list[str]:
        """Build lightweight MeMo llama-server command (-ngl 99 -fa on -c 4096 -np 1, temp=0.0)."""
        return [
            str(self.server_bin),
            "-m",
            str(gguf_path),
            "--alias",
            "memo-deposit",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(self.memo_ctx_size),
            "-np",
            "1",
            "-t",
            str(self.threads),
            "--jinja",
            "--temp",
            "0.0",
            "--host",
            self.host,
            "--port",
            str(port),
        ]

    def is_running(self, model_id: str | None = None) -> bool:
        if self.external_url:
            return True
        if self.proc is None or self.proc.poll() is not None:
            return False
        if model_id is not None and self.active_model_id != model_id:
            return False
        return True

    def is_memo_running(self) -> bool:
        if self.external_memo_url:
            return True
        return self.memo_proc is not None and self.memo_proc.poll() is None

    def ensure_model(self, model_id: str, console: Console | None = None) -> str:
        """Start llama-server for model_id (stopping any previous Exec model first)."""
        if self.external_url:
            self.active_model_id = model_id
            return self.external_url

        if self.is_running(model_id):
            return self.base_url

        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server nao encontrado: {self.server_bin}")
        _, label, color, gguf_path = MODEL_BY_ID[model_id]
        if not gguf_path.exists():
            raise FileNotFoundError(f"GGUF nao encontrado: {gguf_path}")

        self.stop_exec()

        port = pick_free_port(self.host)
        cmd = self.build_server_cmd(model_id, port)
        SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(SERVER_LOG, "w", encoding="utf-8", errors="replace")

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_bin.parent),
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        _assign_proc_to_job(self._job, self.proc)
        self.port = port
        self.active_model_id = model_id

        health_url = f"http://{self.host}:{port}/health"
        deadline = time.perf_counter() + 60.0

        def _wait_loop() -> None:
            while time.perf_counter() < deadline:
                if self.proc is None or self.proc.poll() is not None:
                    rc = self.proc.returncode if self.proc else -1
                    self.stop_exec()
                    raise RuntimeError(
                        f"llama-server encerrou inesperadamente (exit {rc}). Veja {SERVER_LOG}"
                    )
                try:
                    r = httpx.get(health_url, timeout=1.5)
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(0.25)
            self.stop_exec()
            raise TimeoutError(f"Timeout aguardando {model_id} ficar pronto. Veja {SERVER_LOG}")

        if console is not None:
            ctx_k = self.ctx_size // 1024
            with console.status(
                f"[{color}]Carregando {model_id} ({label}, ctx {ctx_k}K) na RX 7600...[/{color}]",
                spinner="dots",
            ):
                _wait_loop()
        else:
            _wait_loop()

        return self.base_url

    def ensure_memo(self, gguf_path: Path, console: Console | None = None) -> str:
        """Start secondary MeMo llama-server after checking dual-LFM3 VRAM budget."""
        if self.external_memo_url:
            self.memo_gguf_active = gguf_path
            return self.external_memo_url

        if self.is_memo_running() and self.memo_gguf_active == gguf_path:
            return self.memo_base_url

        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server nao encontrado: {self.server_bin}")
        if not gguf_path.exists():
            raise FileNotFoundError(f"GGUF MeMo nao encontrado: {gguf_path}")

        # Stop any existing Exec/MeMo servers briefly so check_dual_lfm3_vram_budget
        # observes llama_server_count == 0 and measures total free VRAM accurately.
        prev_model = self.active_model_id if self.is_running() and not self.external_url else None
        self.stop_memo()
        if prev_model is not None:
            self.stop_exec()

        check_dual_lfm3_vram_budget()

        port = pick_free_port(self.host)
        cmd = self.build_memo_server_cmd(gguf_path, port)
        MEMO_SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        self._memo_log_fh = open(MEMO_SERVER_LOG, "w", encoding="utf-8", errors="replace")

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW

        self.memo_proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_bin.parent),
            stdout=self._memo_log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        _assign_proc_to_job(self._job, self.memo_proc)
        self.memo_port = port
        self.memo_gguf_active = gguf_path

        health_url = f"http://{self.host}:{port}/health"
        deadline = time.perf_counter() + 60.0

        def _wait_loop() -> None:
            while time.perf_counter() < deadline:
                if self.memo_proc is None or self.memo_proc.poll() is not None:
                    rc = self.memo_proc.returncode if self.memo_proc else -1
                    self.stop_memo()
                    raise RuntimeError(
                        f"MeMo llama-server encerrou inesperadamente (exit {rc}). Veja {MEMO_SERVER_LOG}"
                    )
                try:
                    r = httpx.get(health_url, timeout=1.5)
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(0.25)
            self.stop_memo()
            raise TimeoutError(f"Timeout aguardando MeMo ficar pronto. Veja {MEMO_SERVER_LOG}")

        if console is not None:
            with console.status(
                f"[cyan]Carregando MeMo Deposit ({gguf_path.name}, ctx {self.memo_ctx_size}) na RX 7600...[/cyan]",
                spinner="dots",
            ):
                _wait_loop()
        else:
            _wait_loop()

        if prev_model is not None:
            self.ensure_model(prev_model, console=console)

        return self.memo_base_url

    def _terminate_proc(self, proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def stop_exec(self) -> None:
        """Stop only the primary Executive llama-server process."""
        proc = self.proc
        self.proc = None
        self.port = None
        self.active_model_id = None
        self._terminate_proc(proc)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def stop_memo(self) -> None:
        """Stop only the secondary MeMo llama-server process."""
        proc = self.memo_proc
        self.memo_proc = None
        self.memo_port = None
        self.memo_gguf_active = None
        self._terminate_proc(proc)
        if self._memo_log_fh is not None:
            try:
                self._memo_log_fh.close()
            except Exception:
                pass
            self._memo_log_fh = None

    def stop(self) -> None:
        """Stop all active llama-server processes (Exec + MeMo) and free VRAM."""
        self.stop_exec()
        self.stop_memo()


@dataclass
class StreamEvent:
    reasoning: str = ""
    content: str = ""
    timings: dict | None = None
    done: bool = False


@dataclass
class TurnRecord:
    timestamp: str
    mode: str
    user: str
    reasoning: str
    content: str
    stat: str
    interrupted: bool = False
    memo_trace: list[MemoTurn] = field(default_factory=list)
    memo_backend: str = "neural"


@dataclass
class ChatState:
    model_idx: int = 0
    mode: str = "chat"  # "chat" (0 sys prompt) | "orch" (~500t orchestrator prompt)
    show_think: bool = True
    max_tokens: int = 16384
    ctx_size: int = 131072
    memo_enabled: bool = True
    memo_backend: str = "grounded"  # "grounded" (FTS5, no extra server) | "neural" (MeMo GGUF)
    memo_gguf: Path = MEMO_DEPOSIT_GGUF
    roster_name: str = "id"  # orch roster: "id" | "ood"
    chats_dir: Path = CHATS_DIR
    histories: dict[str, list[dict[str, str]]] = field(
        default_factory=lambda: {m[0]: [] for m in MODELS}
    )
    transcripts: dict[str, list[TurnRecord]] = field(
        default_factory=lambda: {m[0]: [] for m in MODELS}
    )
    last_stats: dict[str, str] = field(default_factory=dict)

    @property
    def current_model(self) -> tuple[str, str, str, Path]:
        return MODELS[self.model_idx]

    @property
    def model_id(self) -> str:
        return MODELS[self.model_idx][0]

    @property
    def memo_mode(self) -> str:
        """Active memory mode: "grounded", "neural" or "off"."""
        return self.memo_backend if self.memo_enabled else "off"

    def build_messages(self, model_id: str, user_text: str) -> list[dict[str, str]]:
        if self.mode != "orch":
            sys_prompt = EXEC_CHAT_SYSTEM_PROMPT
        elif self.roster_name == "id":
            sys_prompt = ORCH_SYSTEM_PROMPT
        else:
            sys_prompt = build_system_prompt(ROSTERS[self.roster_name])
        msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        msgs.extend(self.histories[model_id])
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def build_payload(self, model_id: str, user_text: str) -> dict:
        return {
            "model": model_id,
            "messages": self.build_messages(model_id, user_text),
            "temperature": 0.1,
            "top_k": 50,
            "repeat_penalty": 1.1,
            "max_tokens": self.max_tokens,
            "stream": True,
        }


def _fence_for(text: str) -> str:
    """Return a backtick fence guaranteed not to collide with content inside text."""
    longest = 0
    run = 0
    for ch in text:
        if ch == "`":
            run += 1
            if run > longest:
                longest = run
        else:
            run = 0
    return "`" * max(3, longest + 1)


def _turns_for_model(state: ChatState, model_id: str) -> list[TurnRecord]:
    turns = list(state.transcripts.get(model_id) or [])
    if turns:
        return turns
    hist = state.histories.get(model_id) or []
    if not hist:
        return []
    synthesized: list[TurnRecord] = []
    i = 0
    while i < len(hist):
        msg = hist[i]
        if msg.get("role") == "user":
            user_c = msg.get("content", "")
            asst_c = ""
            if i + 1 < len(hist) and hist[i + 1].get("role") == "assistant":
                asst_c = hist[i + 1].get("content", "")
                i += 2
            else:
                i += 1
            synthesized.append(
                TurnRecord(
                    timestamp="",
                    mode=state.mode,
                    user=user_c,
                    reasoning="",
                    content=asst_c,
                    stat="",
                )
            )
        else:
            i += 1
    return synthesized


def save_conversation(
    state: ChatState,
    *,
    reason: str,
    model_ids: list[str] | None = None,
) -> Path | None:
    """Save recorded turns for the selected models as a readable Markdown file."""
    target_ids = model_ids if model_ids is not None else [m[0] for m in MODELS]
    sections: list[tuple[str, list[TurnRecord]]] = []
    for mid in target_ids:
        turns = _turns_for_model(state, mid)
        if turns:
            sections.append((mid, turns))

    if not sections:
        return None

    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    scope = sections[0][0] if len(sections) == 1 else "session"
    safe_reason = "".join(c if c.isalnum() or c in {"-", "_"} else "-" for c in reason)

    state.chats_dir.mkdir(parents=True, exist_ok=True)
    path = state.chats_dir / f"{stamp}_{scope}_{safe_reason}.md"
    suffix = 2
    while path.exists():
        path = state.chats_dir / f"{stamp}_{scope}_{safe_reason}_{suffix}.md"
        suffix += 1

    lines: list[str] = [
        f"# LFM3 Chat TUI — {now.strftime('%Y-%m-%d %H:%M:%S')} ({reason})",
        "",
        f"- **Modelos:** {', '.join(mid for mid, _ in sections)}",
        f"- **Contexto:** {state.ctx_size} ({state.ctx_size // 1024}K) | **max_tokens:** {state.max_tokens}",
        "",
    ]

    for mid, turns in sections:
        label = MODEL_BY_ID[mid][1] if mid in MODEL_BY_ID else mid
        lines.append(f"## {mid} — {label}")
        lines.append("")
        for idx, turn in enumerate(turns, start=1):
            meta = f"modo `{turn.mode}`"
            if turn.timestamp:
                meta += f" · {turn.timestamp}"
            if turn.interrupted:
                meta += " · interrompido"
            lines.append(f"### Turno {idx} ({meta})")
            lines.append("")
            lines.append("**Usuário:**")
            lines.append("")
            lines.append(turn.user)
            lines.append("")
            if turn.memo_trace:
                source = "Memória grounded" if turn.memo_backend == "grounded" else "MeMo Deposit"
                lines.append(f"**{source} ({len(turn.memo_trace)} consulta(s)):**")
                lines.append("")
                for mt in turn.memo_trace:
                    status_tag = "dead_end" if mt.is_dead_end else "ok"
                    lines.append(
                        f"- **[{mt.stage}]** ({status_tag}, {mt.wall_s:.2f}s) "
                        f"`Q:` {mt.query}"
                    )
                    lines.append(f"  - `R:` {mt.response}")
                lines.append("")
            reasoning_clean = turn.reasoning.strip()
            if reasoning_clean:
                fence = _fence_for(reasoning_clean)
                lines.append("**`<think>`:**")
                lines.append("")
                lines.append(f"{fence}text")
                lines.append(reasoning_clean)
                lines.append(fence)
                lines.append("")
            lines.append("**Resposta:**")
            lines.append("")
            lines.append(turn.content.strip() if turn.content.strip() else "_(sem texto final)_")
            lines.append("")
            if turn.stat:
                lines.append(f"_Stats: {turn.stat}_")
                lines.append("")

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return path


def parse_sse_line(line: str) -> StreamEvent | None:
    """Parse one OpenAI-compatible SSE line from llama-server."""
    s = line.strip()
    if not s or not s.startswith("data:"):
        return None
    raw = s[5:].strip()
    if raw == "[DONE]":
        return StreamEvent(done=True)
    try:
        chunk = json.loads(raw)
    except json.JSONDecodeError:
        return None

    timings = chunk.get("timings")
    choices = chunk.get("choices") or []
    if not choices:
        return StreamEvent(timings=timings) if timings else None

    delta = choices[0].get("delta") or {}
    reasoning = delta.get("reasoning_content") or ""
    content = delta.get("content") or ""
    if not reasoning and not content and not timings:
        return None
    return StreamEvent(reasoning=reasoning, content=content, timings=timings)


class InlineThinkSplitter:
    """Fallback splitter if a server emits <think>...</think> inside content."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        self._buf += text
        out_think: list[str] = []
        out_content: list[str] = []

        while self._buf:
            if self._in_think:
                end = self._buf.find("</think>")
                if end != -1:
                    out_think.append(self._buf[:end])
                    self._buf = self._buf[end + len("</think>") :]
                    self._in_think = False
                else:
                    keep = min(len(self._buf), len("</think>") - 1)
                    if len(self._buf) > keep:
                        out_think.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    break
            else:
                start = self._buf.find("<think>")
                if start != -1:
                    if start > 0:
                        out_content.append(self._buf[:start])
                    self._buf = self._buf[start + len("<think>") :]
                    self._in_think = True
                else:
                    keep = min(len(self._buf), len("<think>") - 1)
                    if len(self._buf) > keep:
                        out_content.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    break

        return "".join(out_think), "".join(out_content)

    def flush(self) -> tuple[str, str]:
        rem = self._buf
        self._buf = ""
        if self._in_think:
            return rem, ""
        return "", rem


def stream_completion(base_url: str, payload: dict) -> Iterator[StreamEvent]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": "Bearer local"}
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status_code}: {body[:400]}")
            for line in resp.iter_lines():
                ev = parse_sse_line(line)
                if ev is not None:
                    yield ev
                    if ev.done:
                        break


def complete_chat(base_url: str, payload: dict) -> str:
    """Non-streaming OpenAI-compatible chat completion for MeMo interview turns."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": "Bearer local"}
    with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n{content}".strip()
    return content


def render_memo_panel(memo_trace: list[MemoTurn], backend: str = "neural") -> Panel:
    """Render MeMo 3-stage interview queries & responses in a dim cyan Rich panel."""
    source = "Memoria grounded" if backend == "grounded" else "MeMo Deposit"
    if not memo_trace:
        body = Text(f"Nenhuma consulta de memoria neste turno ({source}).", style="dim cyan")
    else:
        body = Text()
        for idx, mt in enumerate(memo_trace, start=1):
            if idx > 1:
                body.append("\n")
            status = "dead_end" if mt.is_dead_end else "ok"
            status_style = "bold yellow" if mt.is_dead_end else "dim cyan"
            body.append(f"[{idx}] {mt.stage} ", style="bold cyan")
            body.append(f"({status}, {mt.wall_s:.2f}s)\n", style=status_style)
            body.append("  Q: ", style="bold dim cyan")
            body.append(f"{mt.query}\n", style="cyan")
            body.append("  R: ", style="bold dim cyan")
            body.append(f"{mt.response}", style="dim white")
    return Panel(
        body,
        title=f"[dim cyan]{source} — 3-stage interview[/dim cyan]",
        border_style="dim cyan",
        box=box.ROUNDED,
    )


def render_header(state: ChatState, manager: ModelServerManager) -> Panel:
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(justify="right")

    tabs = Text()
    for idx, (mid, _, color, _) in enumerate(MODELS):
        turns = len(state.histories[mid]) // 2
        loaded_mark = "*" if manager.active_model_id == mid and manager.is_running(mid) else ""
        memory_mark = f" · mem:{state.memo_mode}" if idx == 0 else ""
        badge = f" [{idx + 1}] {mid}{loaded_mark}{memory_mark} ({turns}t) "
        if idx == state.model_idx:
            tabs.append(badge, style=f"bold black on {color}")
        else:
            tabs.append(badge, style="dim")
        tabs.append(" ")

    mode_label = "CHAT puro" if state.mode == "chat" else "ORCH (~500t)"
    think_label = "ON" if state.show_think else "OFF"
    ctx_k = state.ctx_size // 1024
    right = Text()
    right.append(f"modo: {mode_label}", style="bold yellow" if state.mode == "orch" else "bold white")
    right.append(" | ", style="dim")
    right.append(f"ctx: {ctx_k}K", style="green")
    right.append(" | ", style="dim")
    right.append(f"max: {state.max_tokens}", style="dim")
    right.append(" | ", style="dim")
    right.append(f"think: {think_label}", style="cyan" if state.show_think else "dim")
    right.append(" | ", style="dim")
    memo_label = state.memo_backend if state.memo_enabled else "OFF"
    right.append(f"memo: {memo_label}", style="bold cyan" if state.memo_enabled else "dim")

    grid.add_row(tabs, right)

    hint = Text(
        "Comandos: /1..7 trocar modelo | /all | /mode | /think | /memo [grounded|neural|off|status] | /max <n> | /unload | /save | /clear | /quit",
        style="dim",
    )
    return Panel(
        Group(grid, hint),
        title="[bold]LFM3-1.7B Chat TUI (Auto-GPU)[/bold]",
        border_style="bright_blue",
        box=box.ROUNDED,
    )


def choose_initial_model(console: Console) -> int | None:
    """Ask which model to load on startup (0 VRAM used until chosen)."""
    table = Table(box=box.ROUNDED, border_style="bright_blue", show_header=True)
    table.add_column("#", style="bold", width=3, justify="center")
    table.add_column("Modelo", style="bold")
    table.add_column("Descricao")
    for idx, (mid, label, color, _) in enumerate(MODELS):
        table.add_row(str(idx + 1), f"[{color}]{mid}[/{color}]", label)

    console.print(Panel(table, title="[bold]Escolha o modelo para carregar na RX 7600[/bold]", border_style="bright_blue"))
    while True:
        try:
            raw = console.input("[bold]Modelo [1/2/3] (Enter = 1, q = sair):[/bold] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw == "":
            return 0
        if raw in {"q", "quit", "exit", "sair"}:
            return None
        if raw in MODEL_ALIASES:
            return MODEL_ALIASES[raw]
        console.print("[yellow]Opcao invalida. Digite 1, 2 ou 3.[/yellow]")


def _build_memo_messages(state: ChatState, model_id: str, user_text: str) -> list[dict[str, str]]:
    if state.mode != "orch":
        sys_prompt = EXEC_CHAT_MEMO_SYSTEM_PROMPT
    elif state.roster_name == "id":
        sys_prompt = ORCH_MEMO_SYSTEM_PROMPT
    else:
        sys_prompt = build_orch_memo_system_prompt(ROSTERS[state.roster_name])
    if state.memo_backend == "grounded":
        recalled = get_default_store().query(user_text, stage_hint="grounding", top_k=2)
        if recalled and recalled != "NOT_IN_MEMORY":
            sys_prompt = (
                f"{sys_prompt}\n\n"
                "[Verified Local Memory (use ONLY if relevant to the user's question; "
                "never invent details beyond this)]:\n"
                f"{recalled}"
            )
    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    msgs.extend(state.histories[model_id])
    msgs.append({"role": "user", "content": user_text})
    return msgs


def _make_memo_fn(backend: str, memo_base_url: str = "") -> Callable[[str, str], str]:
    """``memo_fn(query, stage_hint)`` for the selected backend, always free of <think>."""
    if backend == "grounded":
        return get_default_store().query

    def _neural(query: str, stage_hint: str) -> str:
        raw = complete_chat(
            memo_base_url,
            {
                "model": "memo-deposit",
                "messages": [
                    {"role": "system", "content": MEMO_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                "temperature": 0.0,
                "max_tokens": 512,
                "stream": False,
            },
        )
        return strip_think_blocks(raw)

    return _neural


def _run_memo_turn(
    console: Console,
    state: ChatState,
    manager: ModelServerManager,
    model_idx: int,
    user_text: str,
) -> None:
    model_id, label, color, _ = MODELS[model_idx]

    try:
        exec_base_url = manager.ensure_model(model_id, console=console)
        memo_base_url = ""
        if state.memo_backend == "neural":
            memo_base_url = manager.ensure_memo(state.memo_gguf, console=console)
        memo_fn = _make_memo_fn(state.memo_backend, memo_base_url)
    except Exception as exc:
        console.print(f"[bold red]Falha ao iniciar modo MeMo ({model_id}): {exc}[/bold red]")
        return

    memo_messages = _build_memo_messages(state, model_id, user_text)
    t0 = time.perf_counter()

    def _exec_fn(messages: list[dict[str, str]]) -> str:
        return complete_chat(
            exec_base_url,
            {
                "model": model_id,
                "messages": messages,
                "temperature": 0.1,
                "top_k": 50,
                "repeat_penalty": 1.1,
                "max_tokens": state.max_tokens,
                "stream": False,
            },
        )

    console.print()
    console.print(
        Rule(
            f"[bold {color}]{model_id}[/bold {color}] [dim]{label} · mem:{state.memo_backend}[/dim]",
            style=color,
            align="left",
        )
    )

    try:
        with console.status("[dim]pensando (entrevista de memoria)...[/dim]", spinner="dots"):
            result: MemoInterviewResult = run_memo_interview(
                _exec_fn,
                memo_fn,
                messages=memo_messages,
                max_memo_turns=3,
                dead_end_threshold=2,
                # Grounded text is verbatim card content; the guard targets neural confabulation.
                enable_lexicon_guard=state.memo_backend == "neural",
            )
    except KeyboardInterrupt:
        console.print("\n[dim yellow](entrevista MeMo interrompida)[/dim yellow]")
        return
    except Exception as exc:
        console.print(f"\n[bold red]Erro no modo MeMo ({model_id}): {exc}[/bold red]")
        return

    console.print(render_memo_panel(result.memo_trace, state.memo_backend))

    if state.show_think and result.final_think.strip():
        console.print("[dim italic]<think>[/dim italic]")
        console.print(
            result.final_think.strip(),
            style="dim italic",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        console.print("[dim italic]</think>[/dim italic]\n")

    final_content = result.final_answer.strip()
    if final_content:
        console.print(final_content, markup=False, highlight=False, soft_wrap=True)
    else:
        console.print("[dim yellow](sem texto final)[/dim yellow]")

    dt = time.perf_counter() - t0
    stat = f"MeMo {state.memo_backend} {result.total_memo_queries}q | {dt:.2f}s"
    if result.hit_dead_end_limit:
        stat += " (dead_end limit)"
    console.print(Rule(f"[dim]{stat}[/dim]", style="bright_black", align="right"))

    state.last_stats[model_id] = stat
    state.transcripts[model_id].append(
        TurnRecord(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            mode=state.mode,
            user=user_text,
            reasoning=result.final_think,
            content=final_content,
            stat=stat,
            interrupted=False,
            memo_trace=list(result.memo_trace),
            memo_backend=state.memo_backend,
        )
    )
    if final_content:
        state.histories[model_id].append({"role": "user", "content": user_text})
        state.histories[model_id].append({"role": "assistant", "content": final_content})


def run_turn(console: Console, state: ChatState, manager: ModelServerManager, model_idx: int, user_text: str) -> None:
    if state.memo_enabled:
        _run_memo_turn(console, state, manager, model_idx, user_text)
        return

    model_id, label, color, _ = MODELS[model_idx]

    try:
        base_url = manager.ensure_model(model_id, console=console)
    except Exception as exc:
        console.print(f"[bold red]Falha ao iniciar {model_id}: {exc}[/bold red]")
        return

    payload = state.build_payload(model_id, user_text)
    reasoning_acc = ""
    content_acc = ""
    splitter = InlineThinkSplitter()
    timings: dict | None = None
    t0 = time.perf_counter()
    interrupted = False

    started_think = False
    started_content = False

    console.print()
    console.print(Rule(f"[bold {color}]{model_id}[/bold {color}] [dim]{label}[/dim]", style=color, align="left"))

    try:
        for ev in stream_completion(base_url, payload):
            if ev.timings:
                timings = ev.timings

            t_chunk = ev.reasoning
            c_chunk = ""
            if ev.content:
                t_inline, c_chunk = splitter.feed(ev.content)
                t_chunk += t_inline

            if t_chunk:
                reasoning_acc += t_chunk
                if state.show_think:
                    if not started_think:
                        console.print("[dim italic]<think>[/dim italic]")
                        started_think = True
                    console.print(t_chunk, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True)

            if c_chunk:
                content_acc += c_chunk
                if not started_content:
                    if started_think:
                        console.print("\n[dim italic]</think>[/dim italic]\n")
                    started_content = True
                console.print(c_chunk, end="", markup=False, highlight=False, soft_wrap=True)
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        console.print(f"\n[bold red]Erro ao chamar {model_id}: {exc}[/bold red]")
        return

    t_rem, c_rem = splitter.flush()
    if t_rem:
        reasoning_acc += t_rem
        if state.show_think:
            if not started_think:
                console.print("[dim italic]<think>[/dim italic]")
                started_think = True
            console.print(t_rem, end="", style="dim italic", markup=False, highlight=False, soft_wrap=True)
    if c_rem:
        content_acc += c_rem
        if not started_content:
            if started_think:
                console.print("\n[dim italic]</think>[/dim italic]\n")
            started_content = True
        console.print(c_rem, end="", markup=False, highlight=False, soft_wrap=True)

    if started_think and not started_content:
        console.print("\n[dim italic]</think>[/dim italic]")
        console.print("[dim yellow](sem texto final — tente /max maior ou outro prompt)[/dim yellow]")
    elif started_content:
        console.print()

    dt = time.perf_counter() - t0
    if timings and timings.get("predicted_per_second"):
        tok_s = float(timings["predicted_per_second"])
        pred_n = int(timings.get("predicted_n") or 0)
        prompt_n = int(timings.get("prompt_n") or 0)
        stat = f"{pred_n} tok @ {tok_s:.1f} tok/s | prompt {prompt_n}t | {dt:.2f}s"
    else:
        stat = f"{dt:.2f}s"
    if interrupted:
        stat += " (interrompido)"

    console.print(Rule(f"[dim]{stat}[/dim]", style="bright_black", align="right"))

    state.last_stats[model_id] = stat
    final_content = content_acc.strip()
    state.transcripts[model_id].append(
        TurnRecord(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            mode=state.mode,
            user=user_text,
            reasoning=reasoning_acc,
            content=final_content,
            stat=stat,
            interrupted=interrupted,
        )
    )
    if final_content and not interrupted:
        state.histories[model_id].append({"role": "user", "content": user_text})
        state.histories[model_id].append({"role": "assistant", "content": final_content})


def _save_and_report(
    console: Console,
    state: ChatState,
    *,
    reason: str,
    model_ids: list[str] | None = None,
    clear_after: bool = False,
) -> Path | None:
    saved = save_conversation(state, reason=reason, model_ids=model_ids)
    if clear_after:
        targets = model_ids if model_ids is not None else list(state.histories.keys())
        for mid in targets:
            state.histories[mid].clear()
            state.transcripts[mid].clear()
    if saved is not None:
        console.print(f"[green]Conversa salva em:[/green] {saved}")
    return saved


def handle_command(
    console: Console,
    state: ChatState,
    manager: ModelServerManager,
    raw: str,
) -> tuple[bool, str | None]:
    """Handle slash commands. Returns (should_exit, optional_all_prompt)."""
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/quit", "/exit", "/q"}:
        _save_and_report(console, state, reason="quit", clear_after=True)
        manager.stop()
        return True, None
    if cmd.startswith("/") and cmd[1:] in MODEL_ALIASES:
        state.model_idx = MODEL_ALIASES[cmd[1:]]
        mid, label, color, _ = state.current_model
        try:
            manager.ensure_model(mid, console=console)
            console.print(f"[{color}]Modelo ativo na GPU -> {mid} ({label})[/{color}]")
        except Exception as exc:
            console.print(f"[bold red]Erro ao carregar {mid}: {exc}[/bold red]")
        return False, None
    if cmd in {"/m", "/model"}:
        key = arg.lower()
        if key in MODEL_ALIASES:
            state.model_idx = MODEL_ALIASES[key]
            mid, label, color, _ = state.current_model
            try:
                manager.ensure_model(mid, console=console)
                console.print(f"[{color}]Modelo ativo na GPU -> {mid} ({label})[/{color}]")
            except Exception as exc:
                console.print(f"[bold red]Erro ao carregar {mid}: {exc}[/bold red]")
        else:
            console.print("[yellow]Use: /1 (v6-gen5), /2 (soup-a25), /3 (base)[/yellow]")
        return False, None
    if cmd == "/unload":
        manager.stop()
        console.print("[dim]Modelo descarregado da GPU (VRAM livre).[/dim]")
        return False, None
    if cmd == "/mode":
        if arg.lower() in {"chat", "orch"}:
            state.mode = arg.lower()
        else:
            state.mode = "orch" if state.mode == "chat" else "chat"
        desc = "CHAT puro (sem system prompt)" if state.mode == "chat" else "ORCH (system prompt curto ~500t)"
        console.print(f"[bold yellow]Modo -> {desc}[/bold yellow]")
        return False, None
    if cmd == "/think":
        state.show_think = not state.show_think
        console.print(f"[cyan]<think> -> {'ON' if state.show_think else 'OFF'}[/cyan]")
        return False, None
    if cmd == "/memo":
        sub = arg.lower()
        if sub == "":
            sub = "off" if state.memo_enabled else "on"
        if sub == "on":
            sub = state.memo_backend
        if sub == "grounded":
            try:
                cards = len(get_default_store().cards)
            except Exception as exc:
                console.print(f"[bold red]Nao foi possivel carregar a memoria grounded: {exc}[/bold red]")
                return False, None
            manager.stop_memo()
            state.memo_backend = "grounded"
            state.memo_enabled = True
            console.print(f"[cyan]Memoria -> ON (grounded, {cards} cards, sem servidor extra)[/cyan]")
            return False, None
        if sub == "neural":
            if not state.memo_gguf.exists():
                console.print(
                    f"[yellow]MeMo Deposit GGUF ainda nao foi exportado em:[/yellow] {state.memo_gguf}\n"
                    f"[dim]Memoria permanece {state.memo_mode.upper()}. "
                    "Exporte o GGUF ou passe --memo-gguf <caminho>.[/dim]"
                )
                return False, None
            try:
                manager.ensure_memo(state.memo_gguf, console=console)
            except Exception as exc:
                console.print(f"[bold red]Nao foi possivel iniciar MeMo Deposit: {exc}[/bold red]")
                console.print(f"[dim]Memoria permanece {state.memo_mode.upper()}.[/dim]")
                return False, None
            state.memo_backend = "neural"
            state.memo_enabled = True
            console.print(f"[cyan]MeMo Deposit -> ON (neural, {state.memo_gguf.name})[/cyan]")
            return False, None
        if sub == "off":
            manager.stop_memo()
            state.memo_enabled = False
            console.print("[dim]Memoria -> OFF.[/dim]")
            return False, None
        if sub == "status":
            if state.memo_backend == "neural":
                exists_lbl = "presente" if state.memo_gguf.exists() else "nao exportado"
                srv_lbl = "ativo" if manager.is_memo_running() else "parado"
                detail = f"servidor: {srv_lbl} | GGUF ({exists_lbl}): {state.memo_gguf}"
            else:
                detail = "FTS5 local em processo, sem servidor extra"
            console.print(
                f"[cyan]Memoria:[/cyan] {'ON' if state.memo_enabled else 'OFF'} | "
                f"backend: {state.memo_backend} | {detail}"
            )
            return False, None
        console.print("[yellow]Use: /memo [grounded|neural|off|status][/yellow]")
        return False, None
    if cmd == "/max":
        if arg.isdigit() and int(arg) >= 64:
            state.max_tokens = int(arg)
            console.print(f"[cyan]max_tokens -> {state.max_tokens}[/cyan]")
        else:
            console.print(f"[yellow]Atual: {state.max_tokens}. Use: /max <numero >= 64> (ex: /max 16384)[/yellow]")
        return False, None
    if cmd == "/save":
        saved = _save_and_report(console, state, reason="manual", clear_after=False)
        if saved is None:
            console.print("[dim]Nada para salvar ainda.[/dim]")
        return False, None
    if cmd == "/clear":
        if arg.lower() == "all":
            _save_and_report(console, state, reason="clear-all", clear_after=True)
            console.print("[dim]Historico limpo nos 3 modelos.[/dim]")
        else:
            _save_and_report(console, state, reason="clear", model_ids=[state.model_id], clear_after=True)
            console.print(f"[dim]Historico limpo em {state.model_id}.[/dim]")
        return False, None
    if cmd == "/all":
        if not arg:
            console.print("[yellow]Use: /all <mensagem> para enviar aos 3 modelos.[/yellow]")
            return False, None
        return False, arg
    if cmd == "/help":
        console.print(render_header(state, manager))
        return False, None

    console.print(f"[yellow]Comando desconhecido: {cmd} (digite /help)[/yellow]")
    return False, None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="", help="Optional external server URL (disables auto-managed llama-server)")
    parser.add_argument("--model", default="", help="Initial model: 1|2|3|v6|soup|base (omit to pick interactively)")
    parser.add_argument("--mode", choices=["chat", "orch"], default="chat")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--ctx", type=int, default=131072, help="Context size for auto-managed llama-server (default 131072)")
    parser.add_argument("--max-tokens", type=int, default=16384, help="Max output tokens per reply (default 16384)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--once", default="", help="Send one prompt non-interactively and exit")
    parser.add_argument("--all", action="store_true", dest="run_all", help="With --once, query all 3 models")
    parser.add_argument(
        "--memo-backend",
        choices=MEMO_BACKENDS,
        default="grounded",
        help="grounded: local FTS5 retriever, ON by default; neural: MeMo GGUF on a second server",
    )
    memo_switch = parser.add_mutually_exclusive_group()
    memo_switch.add_argument("--memo", action="store_true", help="Enable memory (needed for --memo-backend neural)")
    memo_switch.add_argument("--no-memo", action="store_true", help="Start with memory disabled")
    parser.add_argument(
        "--memo-gguf",
        default="",
        help=f"Override MeMo deposit GGUF path (default: {MEMO_DEPOSIT_GGUF})",
    )
    return parser


def resolve_memo_enabled(args: argparse.Namespace) -> bool:
    """Grounded memory is free, so it is on unless disabled; neural needs an explicit --memo."""
    if args.no_memo:
        return False
    return args.memo_backend == "grounded" or args.memo


def main() -> None:
    args = build_arg_parser().parse_args()
    memo_requested = resolve_memo_enabled(args)
    # The neural backend only turns on after its server starts (via /memo neural below).
    start_neural = memo_requested and args.memo_backend == "neural"
    start_enabled = memo_requested and args.memo_backend == "grounded"

    memo_gguf_path = Path(args.memo_gguf) if args.memo_gguf else MEMO_DEPOSIT_GGUF

    console = Console()
    manager = ModelServerManager(
        ctx_size=args.ctx,
        threads=args.threads,
        external_url=args.url or None,
    )
    atexit.register(manager.stop)
    interactive_state: ChatState | None = None

    def _on_signal(_signum, _frame) -> None:
        if interactive_state is not None:
            try:
                _save_and_report(console, interactive_state, reason="quit", clear_after=True)
            except Exception:
                pass
        manager.stop()
        sys.exit(0)

    for sig_name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    try:
        if args.once:
            idx = MODEL_ALIASES.get(args.model.lower(), 0) if args.model else 0
            state = ChatState(
                model_idx=idx,
                mode=args.mode,
                show_think=not args.no_think,
                max_tokens=args.max_tokens,
                ctx_size=args.ctx,
                memo_gguf=memo_gguf_path,
                memo_enabled=start_enabled,
                memo_backend=args.memo_backend,
            )
            if start_neural:
                handle_command(console, state, manager, "/memo neural")
            if args.run_all:
                for i in range(len(MODELS)):
                    run_turn(console, state, manager, i, args.once)
            else:
                run_turn(console, state, manager, state.model_idx, args.once)
            return

        console.clear()
        if args.model:
            idx = MODEL_ALIASES.get(args.model.lower(), 0)
        else:
            picked = choose_initial_model(console)
            if picked is None:
                console.print("[dim]Saindo.[/dim]")
                return
            idx = picked

        state = ChatState(
            model_idx=idx,
            mode=args.mode,
            show_think=not args.no_think,
            max_tokens=args.max_tokens,
            ctx_size=args.ctx,
            memo_gguf=memo_gguf_path,
            memo_enabled=start_enabled,
            memo_backend=args.memo_backend,
        )
        interactive_state = state

        # Load the chosen model right away so first message is instant.
        manager.ensure_model(state.model_id, console=console)
        if start_neural:
            handle_command(console, state, manager, "/memo neural")
        console.clear()
        console.print(render_header(state, manager))

        while True:
            mid, _, color, _ = state.current_model
            turns = len(state.histories[mid]) // 2
            prompt_prefix = f"\n[bold {color}]{mid}[/bold {color}] [dim]({state.mode}, {turns}t)[/dim] [bold]>[/bold] "
            try:
                user_text = console.input(prompt_prefix).strip()
            except (EOFError, KeyboardInterrupt):
                _save_and_report(console, state, reason="quit", clear_after=True)
                console.print("\n[dim]Encerrando modelo e saindo...[/dim]")
                break

            if not user_text:
                continue

            if user_text.startswith("/"):
                should_exit, all_prompt = handle_command(console, state, manager, user_text)
                if should_exit:
                    console.print("[dim]Encerrando modelo e saindo...[/dim]")
                    break
                if all_prompt:
                    console.print(Rule(f"[bold]Comparando os 3 ({state.mode})[/bold]", style="dim"))
                    for i in range(len(MODELS)):
                        run_turn(console, state, manager, i, all_prompt)
                    state.model_idx = len(MODELS) - 1
                    console.print(f"[dim]Modelo ativo na GPU: {state.model_id} (use /1, /2 ou /3 para trocar).[/dim]")
                continue

            run_turn(console, state, manager, state.model_idx, user_text)
    finally:
        if interactive_state is not None:
            try:
                _save_and_report(console, interactive_state, reason="quit", clear_after=True)
            except Exception:
                pass
        manager.stop()


if __name__ == "__main__":
    main()
