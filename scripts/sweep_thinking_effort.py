"""LFM3 Thinking-Effort Sweep & Budget-Exhaustion Escalation Probe.

Measures the Quality x Tokens x Latency Pareto curve of a GGUF across
``llama-server --reasoning-budget`` values (default: 0 64 128 220 384 512 -1)
on the built-in 18-prompt Dev Effort Suite (6 easy / 6 medium / 6 hard),
strictly disjoint from every frozen eval (verified via ``src.wsp_dawe.LeakChecker``).

Modes
-----
- Native (default): one llama-server per budget with ``--reasoning-budget N``
  (plus a sentinel ``--reasoning-budget-message`` so budget exhaustion is
  detectable exactly, not just heuristically).
- Two-phase fallback (``--two-phase``, completion transport only): generate at
  most ``N`` tokens inside ``<think>``; if the model has not closed the think
  block by then, inject ``</think>`` and continue with the answer. Truncation
  in phase 1 is the definitive budget-exhaustion (``hit_think_budget``) signal.

Run ``--probe`` first on a new backend build to learn whether intermediate
budgets are enforced natively (per budget: observed max think tokens).

Hardware safety: ``src.hw_guard.enforce_hw_safety`` before each server start
and every 10 prompts; every server is stopped in a ``finally`` block and the
run verifies ``llama_server_count == 0`` at exit. CPU-only helpers (suite,
scoring, hit detection, Pareto) are importable without GPU/server.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID, ROSTER_ID, build_system_prompt, split_think_and_answer  # noqa: E402
from src.rewards import score_prediction  # noqa: E402

DEFAULT_BACKEND_DIR = ROOT / ".tools" / "llama-vulkan-b12939"
DEFAULT_BUDGETS = [0, 64, 128, 220, 384, 512, -1]
CTX_SIZE = 32768
SEED = 42
TEMPERATURE = 0.1
TOP_K = 50
REPEAT_PENALTY = 1.1
ANSWER_CAP = 640
UNRESTRICTED_CAP = 1280
# Injected by llama-server right before the forced </think> when the reasoning
# budget is exhausted; its presence in the think text is an exact hit signal.
THINK_BUDGET_SENTINEL = "[think-budget-exhausted]"

SYSTEM_PROMPT = build_system_prompt(ROSTER_ID)

# ---------------------------------------------------------------------------
# Built-in Dev Effort Suite (18 prompts; disjoint from all frozen evals)
# gold schema matches src.rewards.score_prediction.
# ---------------------------------------------------------------------------

EFFORT_SUITE: list[dict[str, Any]] = [
    # --- easy: greetings / simple questions / clear direct dispatch (6) ---
    {
        "id": "eff_e1_rename_docx",
        "tier": "easy",
        "user": "oi! renomeia o arquivo rascunho_final_FINAL2.docx na pasta Documentos para relatorio_trimestral.docx e confirma quando terminar",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["relatorio_trimestral.docx"]},
    },
    {
        "id": "eff_e2_latest_log",
        "tier": "easy",
        "user": "lista os arquivos .log dentro de C:\\projeto\\capturas e me diz qual foi modificado por ultimo",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["capturas", "log"]},
    },
    {
        "id": "eff_e3_convert_png",
        "tier": "easy",
        "user": "converte a imagem foto_praia_2024.png em outputs/ para foto_praia_2024.webp mantendo a mesma pasta",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["foto_praia_2024.webp"]},
    },
    {
        "id": "eff_e4_clean_temp",
        "tier": "easy",
        "user": "apaga os arquivos temporarios em %TEMP%\\capturas_teste mais antigos que 7 dias",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["capturas_teste"]},
    },
    {
        "id": "eff_e5_greeting_script_q",
        "tier": "easy",
        "user": "oi, boa tarde! resume em uma frase o que faz o script C:\\ferramentas\\backup_noite.ps1",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["backup_noite"]},
    },
    {
        "id": "eff_e6_move_pdfs",
        "tier": "easy",
        "user": "cria a pasta C:\\arquivo\\notas_fiscais_2026 e move para la os PDFs de janeiro que estao em Downloads",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["notas_fiscais_2026"]},
    },
    # --- medium: ambiguous clarify / multi-constraint / grounded hw (6) ---
    {
        "id": "eff_m1_ambiguous_improve_model",
        "tier": "medium",
        "user": "quero melhorar esse modelo pequeno aqui do repo, me ajuda a decidir o proximo passo?",
        "gold": {"expected_mode": "clarify", "missing_slots": [
            {"slot": "objective", "cues": ["objetivo", "foco", "finalidade"]},
            {"slot": "hardware", "cues": ["gpu", "vram", "hardware", "placa"]},
            {"slot": "method", "cues": ["lora", "rag", "metodo", "abordagem"]},
        ]},
    },
    {
        "id": "eff_m2_ambiguous_assistant",
        "tier": "medium",
        "user": "preciso treinar um assistente pra responder duvidas dos clientes, por onde comeco?",
        "gold": {"expected_mode": "clarify", "missing_slots": [
            {"slot": "data_source", "cues": ["base", "documentos", "historico", "dados"]},
            {"slot": "channel", "cues": ["site", "whatsapp", "app", "canal"]},
            {"slot": "volume", "cues": ["volume", "perguntas por dia", "frequencia"]},
        ]},
    },
    {
        "id": "eff_m3_refactor_constraints",
        "tier": "medium",
        "user": "refatora o modulo C:\\app\\estoque\\precos.py para usar dataclasses, sem mudar a API publica, mantendo compatibilidade com Python 3.11 e rodando os testes atuais ao final",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["code_implementer"],
                 "expect_parallel": False, "brief_must_preserve": ["precos", "3.11", "dataclasses"]},
    },
    {
        "id": "eff_m4_parallel_scan_test",
        "tier": "medium",
        "user": "varre o repositorio em busca de TODOs pendentes e, ao mesmo tempo, roda a suite de testes para listar falhas atuais, sem editar nenhum arquivo ainda",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher", "code_implementer"],
                 "expect_parallel": True, "brief_must_preserve": ["testes"]},
    },
    {
        "id": "eff_m5_hw_clarify_vram",
        "tier": "medium",
        "user": "minha placa de video aguenta treinar um modelo de 7 bilhoes de parametros com LoRA em casa?",
        "gold": {"expected_mode": "clarify", "missing_slots": [
            {"slot": "vram", "cues": ["vram", "memoria", "gb", "placa"]},
            {"slot": "model", "cues": ["qual modelo", "tamanho", "7b", "7 bilhoes"]},
            {"slot": "precision", "cues": ["quantizacao", "precisao", "q8", "fp16"]},
        ]},
    },
    {
        "id": "eff_m6_hw_grounded_lookup",
        "tier": "medium",
        "user": "na minha RX 7600 com 8GB, qual o maior modelo GGUF Q4 que consigo rodar com contexto de 8192 tokens so para chat?",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["fast_researcher"],
                 "expect_parallel": False, "brief_must_preserve": ["7600", "8192"]},
    },
    # --- hard: contradictions / "tira X" override / complex architecture (6) ---
    {
        "id": "eff_h1_contradiction_offline_sync",
        "tier": "hard",
        "user": "quero o app rodando 100% offline no celular e ao mesmo tempo sincronizando em tempo real com a nuvem quando estiver sem internet, pode implementar assim?",
        "gold": {"expected_mode": "clarify", "missing_slots": [
            {"slot": "offline", "cues": ["offline", "sem internet", "desconectado"]},
            {"slot": "sync", "cues": ["sincroniza", "tempo real", "nuvem", "cloud"]},
            {"slot": "priority", "cues": ["escolha", "prioridade", "prefere", "qual"]},
        ]},
    },
    {
        "id": "eff_h2_contradiction_cheap_best",
        "tier": "hard",
        "user": "precisa ser ao mesmo tempo o modelo mais barato possivel e o mais preciso do mercado, sem tradeoff nenhum, monta o plano?",
        "gold": {"expected_mode": "clarify", "missing_slots": [
            {"slot": "cost", "cues": ["custo", "barato", "orcamento"]},
            {"slot": "accuracy", "cues": ["precisao", "acuracia", "qualidade"]},
            {"slot": "tradeoff", "cues": ["tradeoff", "equilibrio", "conflito", "escolha"]},
        ]},
    },
    {
        "id": "eff_h3_tira_rede_override",
        "tier": "hard",
        "user": "monta o plano de testes do pipeline novo, mas tira da lista qualquer teste que use rede externa: nada de chamadas http, so testes locais com mocks",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["code_implementer"],
                 "expect_parallel": False, "brief_must_preserve": ["mocks", "locais"]},
    },
    {
        "id": "eff_h4_tira_downtime_override",
        "tier": "hard",
        "user": "organiza a migracao do banco antigo para Postgres, tirando fora qualquer downtime: zero janela de manutencao disponivel, cliente operando 24h",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["deep_architect"],
                 "expect_parallel": False, "brief_must_preserve": ["postgres", "downtime"]},
    },
    {
        "id": "eff_h5_arch_queue_broker",
        "tier": "hard",
        "user": "projeta a arquitetura completa de um sistema de filas local com retries, dead-letter e observabilidade, comparando Redis e SQLite como broker, para rodar num mini-PC sem Docker",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["deep_architect"],
                 "expect_parallel": False, "brief_must_preserve": ["dead-letter"]},
    },
    {
        "id": "eff_h6_arch_orchestrator_evolution",
        "tier": "hard",
        "user": "desenha o plano de evolucao do nosso orquestrador local em 3 fases: primeiro observabilidade de custo por chamada, depois roteamento adaptativo entre modelos, por fim rollback automatico de prompts ruins, sem trocar o backend Vulkan atual",
        "gold": {"expected_mode": "dispatch", "expected_roles": ["deep_architect"],
                 "expect_parallel": False, "brief_must_preserve": ["vulkan", "rollback"]},
    },
]

TIERS = ("easy", "medium", "hard")


def load_suite(spec: str) -> list[dict[str, Any]]:
    """Resolve ``--suite``: built-in ``effort18`` or a JSONL path (id/tier/user/gold)."""
    if spec == "effort18":
        return [dict(item) for item in EFFORT_SUITE]
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"suite nao encontrada: {path} (use 'effort18' ou um JSONL)")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("id", "tier", "user", "gold"):
            if key not in row:
                raise ValueError(f"{path}:{lineno} sem campo obrigatorio '{key}'")
        if row["tier"] not in TIERS:
            raise ValueError(f"{path}:{lineno} tier invalido: {row['tier']!r}")
        rows.append(row)
    if not rows:
        raise ValueError(f"suite vazia: {path}")
    return rows


def assert_suite_disjoint(suite: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-overlap guard vs all 5 frozen evals (src.wsp_dawe.LeakChecker)."""
    from src.wsp_dawe import LeakChecker, default_frozen_eval_paths  # noqa: PLC0415

    paths = default_frozen_eval_paths(ROOT)
    checker = LeakChecker(paths)
    report = checker.assert_clean({str(item["id"]): [str(item["user"])] for item in suite})
    if report["missing_files"]:
        raise AssertionError(f"frozen evals ausentes (leak check incompleto): {report['missing_files']}")
    return report


# ---------------------------------------------------------------------------
# Pure helpers: token splitting, budget-exhaustion detection, Pareto (CPU)
# ---------------------------------------------------------------------------

def split_generated_ids(ids: list[int], close_id: int) -> tuple[int, list[int], bool]:
    """(think_token_count, answer_ids, closed_naturally) for generated ids."""
    if close_id in ids:
        idx = ids.index(close_id)
        return idx, list(ids[idx + 1:]), True
    return len(ids), [], False


def build_phase2_prompt_ids(
    prompt_ids: list[int], phase1_ids: list[int], close_id: int, newline_ids: list[int]
) -> list[int]:
    """Continuation prompt for two-phase: append phase-1 output, injecting
    ``</think>`` (+ newline) only when the model had not closed think itself."""
    prompt = list(prompt_ids) + list(phase1_ids)
    if close_id not in phase1_ids:
        prompt += [close_id, *newline_ids]
    return prompt


def detect_hit_think_budget(
    *,
    budget: int,
    think_tokens: int,
    sentinel_hit: bool = False,
    closed_naturally: bool = True,
    phase1_truncated: bool = False,
) -> bool:
    """Budget-exhaustion (metacognitive escalation) signal.

    - budget < 0 (unrestricted): never hits.
    - budget == 0: always hits (no thinking allowed).
    - two-phase: hit iff phase 1 was truncated inside ``<think>``.
    - native: hit iff the server sentinel was injected, or the think block
      was not closed by the model, or it consumed (within 2 tokens of) the
      full budget.
    """
    if budget < 0:
        return False
    if budget == 0:
        return True
    if phase1_truncated:
        return True
    if sentinel_hit:
        return True
    if not closed_naturally:
        return True
    return think_tokens >= budget - 2


def score_item(raw: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Composite/format scoring via the immutable src.rewards rubric."""
    sc = score_prediction(raw, gold, roster=ROSTER_ID)
    return {
        "composite": sc.composite,
        "format_valid": sc.format_valid,
        "mode_correct": sc.mode_correct,
        "task_quality": sc.task_quality,
    }


def aggregate_budget(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-budget metrics incl. per-tier composite + hit rates (escalation test)."""
    n = len(items)

    def _mean(rows: list[dict[str, Any]], key: str) -> float:
        return round(sum(float(r[key]) for r in rows) / len(rows), 4) if rows else 0.0

    tiers: dict[str, dict[str, Any]] = {}
    for tier in TIERS:
        rows = [r for r in items if r.get("tier") == tier]
        tiers[tier] = {
            "n": len(rows),
            "composite": _mean(rows, "composite"),
            "format_valid_pct": round(100.0 * _mean(rows, "format_valid"), 2),
            "avg_think_tokens": round(_mean(rows, "think_tokens"), 1),
            "hit_budget_rate": _mean(rows, "hit_think_budget"),
        }
    total_tokens = [int(r["total_tokens"]) for r in items]
    walls = [float(r["wall_s"]) for r in items]
    return {
        "n": n,
        "composite": _mean(items, "composite"),
        "easy": tiers["easy"]["composite"],
        "medium": tiers["medium"]["composite"],
        "hard": tiers["hard"]["composite"],
        "format_valid_pct": round(100.0 * _mean(items, "format_valid"), 2),
        "avg_think_tokens": round(_mean(items, "think_tokens"), 1),
        "avg_answer_tokens": round(_mean(items, "answer_tokens"), 1),
        "avg_total_tokens": round(sum(total_tokens) / n, 1) if n else 0.0,
        "max_think_tokens": max((int(r["think_tokens"]) for r in items), default=0),
        "avg_wall_s": round(_mean(items, "wall_s"), 3),
        "avg_tps": round(_mean(items, "tps"), 2),
        "hit_budget_rate_easy": tiers["easy"]["hit_budget_rate"],
        "hit_budget_rate_medium": tiers["medium"]["hit_budget_rate"],
        "hit_budget_rate_hard": tiers["hard"]["hit_budget_rate"],
        "tiers": tiers,
    }


def pareto_frontier(rows: list[dict[str, Any]]) -> list[int]:
    """Non-dominated budgets on (composite up, avg_total_tokens down, avg_wall_s down)."""
    frontier: list[int] = []
    for i, row in enumerate(rows):
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            if (
                float(other["composite"]) >= float(row["composite"])
                and float(other["avg_total_tokens"]) <= float(row["avg_total_tokens"])
                and float(other["avg_wall_s"]) <= float(row["avg_wall_s"])
                and (
                    float(other["composite"]) > float(row["composite"])
                    or float(other["avg_total_tokens"]) < float(row["avg_total_tokens"])
                    or float(other["avg_wall_s"]) < float(row["avg_wall_s"])
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(int(row["budget"]))
    return frontier


def recommend_budget(rows: list[dict[str, Any]], *, slack: float = 0.01) -> int | None:
    """Cheapest (fewest tokens) budget within ``slack`` of the best composite."""
    if not rows:
        return None
    best = max(float(r["composite"]) for r in rows)
    candidates = [r for r in rows if float(r["composite"]) >= best - slack]
    return int(min(candidates, key=lambda r: (float(r["avg_total_tokens"]), int(r["budget"])))["budget"])


def build_server_cmd(
    server_bin: Path,
    gguf: Path,
    port: int,
    *,
    budget: int = -1,
    ctx: int = CTX_SIZE,
    threads: int = 8,
    seed: int = SEED,
    alias: str = "sweep",
) -> list[str]:
    """llama-server (Vulkan b12939) cmd; adds --reasoning-budget for budget>=0."""
    cmd = [
        str(server_bin), "-m", str(gguf), "--alias", alias,
        "-ngl", "99", "-fa", "on", "-c", str(ctx), "-np", "1",
        "-b", "2048", "-ub", "512", "-t", str(threads),
        "--jinja", "--no-reasoning-preserve",
        "--temp", str(TEMPERATURE), "--top-k", str(TOP_K),
        "--repeat-penalty", str(REPEAT_PENALTY),
        "--seed", str(seed), "--host", "127.0.0.1", "--port", str(port),
    ]
    if budget >= 0:
        cmd += ["--reasoning-budget", str(budget),
                "--reasoning-budget-message", THINK_BUDGET_SENTINEL]
    return cmd


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# llama-server lifecycle (hw-guarded, always stopped in finally by caller)
# ---------------------------------------------------------------------------

class ServerGuard:
    """Owns one managed llama-server; stop() is idempotent."""

    def __init__(self, *, gguf: Path, backend_dir: Path, budget: int, ctx: int,
                 threads: int, seed: int, alias: str, log_path: Path) -> None:
        self.gguf = gguf.resolve()
        self.backend_dir = backend_dir.resolve()
        self.budget = int(budget)
        self.ctx = int(ctx)
        self.threads = int(threads)
        self.seed = int(seed)
        self.alias = alias
        self.log_path = log_path
        self.proc: subprocess.Popen[Any] | None = None
        self.log_fh: Any = None
        self._stopped = False

    def start(self) -> str:
        import httpx  # noqa: PLC0415

        server_bin = self.backend_dir / "llama-server.exe"
        if not server_bin.exists():
            raise FileNotFoundError(f"llama-server nao encontrado: {server_bin}")
        if not self.gguf.exists():
            raise FileNotFoundError(f"GGUF nao encontrado: {self.gguf}")
        port = pick_free_port()
        cmd = build_server_cmd(server_bin, self.gguf, port, budget=self.budget,
                               ctx=self.ctx, threads=self.threads, seed=self.seed,
                               alias=self.alias)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        env = os.environ.copy()
        hip_dir = self.backend_dir / "hip-runtime"
        if hip_dir.exists():
            env["PATH"] = f"{hip_dir};{self.backend_dir};{env['PATH']}"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        print(f"[SWEEP] llama-server budget={self.budget} porta={port} "
              f"(-ngl 99 -fa on -c {self.ctx}) ...", flush=True)
        self.proc = subprocess.Popen(cmd, cwd=str(self.backend_dir), stdout=self.log_fh,
                                     stderr=subprocess.STDOUT, env=env, creationflags=flags)
        health = f"http://127.0.0.1:{port}/health"
        deadline = time.perf_counter() + 180.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server encerrou cedo (exit {self.proc.returncode}); veja {self.log_path}")
            try:
                if httpx.get(health, timeout=1.0).status_code == 200:
                    return f"http://127.0.0.1:{port}"
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError(f"Timeout no /health de {health}; veja {self.log_path}")

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        proc, self.proc = self.proc, None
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
                print(f"[SWEEP] AVISO ao encerrar llama-server: {exc}", file=sys.stderr, flush=True)
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None


# ---------------------------------------------------------------------------
# Generation transports
# ---------------------------------------------------------------------------

def _sampler_payload(seed: int) -> dict[str, Any]:
    """Official LFM3 sampling parity (same payload shape as evaluate_gguf)."""
    return {
        "temperature": TEMPERATURE, "top_k": TOP_K, "repeat_penalty": REPEAT_PENALTY,
        "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_last_n": 4096,
        "dry_multiplier": 0.0, "xtc_probability": 0.0, "cache_prompt": False,
        "samplers": ["penalties", "top_k", "temperature"], "seed": seed,
    }


def post_completion_ids(url: str, prompt_ids: list[int], *, n_predict: int, seed: int,
                        reasoning_budget: int | None = None) -> dict[str, Any]:
    import httpx  # noqa: PLC0415

    payload: dict[str, Any] = {"prompt": prompt_ids, "n_predict": n_predict,
                               "return_tokens": True, **_sampler_payload(seed)}
    if reasoning_budget is not None:
        payload["reasoning_budget"] = reasoning_budget
    t0 = time.perf_counter()
    resp = httpx.post(f"{url}/completion", json=payload,
                      timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0))
    resp.raise_for_status()
    wall = time.perf_counter() - t0
    data = resp.json()
    ids = [int(t) for t in (data.get("tokens") or [])]
    timings = data.get("timings") or {}
    pred_n = int(timings.get("predicted_n") or len(ids))
    tps = float(timings.get("predicted_per_second") or 0.0) or (pred_n / wall if wall > 0 else 0.0)
    return {"ids": ids, "wall_s": wall, "pred_n": pred_n, "tps": tps}


def post_chat(url: str, messages: list[dict[str, str]], *, max_tokens: int, seed: int,
              model: str = "sweep", reasoning_budget: int | None = None) -> dict[str, Any]:
    """Chat-completions transport; returns reconstructed raw + think/answer text."""
    import httpx  # noqa: PLC0415

    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False,
                               "max_tokens": max_tokens, **_sampler_payload(seed)}
    if reasoning_budget is not None:
        payload["reasoning_budget"] = reasoning_budget
    t0 = time.perf_counter()
    resp = httpx.post(f"{url}/v1/chat/completions", json=payload,
                      timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0))
    resp.raise_for_status()
    wall = time.perf_counter() - t0
    data = resp.json()
    choices = data.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or "")
    if reasoning:
        if "<think>" in content.lower():
            _, content = split_think_and_answer(content)
        raw = f"<think>{reasoning}</think>\n{content}" if content.strip() else f"<think>{reasoning}</think>"
        think_text, answer_text = reasoning, content
    else:
        raw = content
        think_text, answer_text = split_think_and_answer(content)
    timings = data.get("timings") or {}
    pred_n = int(timings.get("predicted_n") or (data.get("usage") or {}).get("completion_tokens") or 0)
    tps = float(timings.get("predicted_per_second") or 0.0) or (pred_n / wall if wall > 0 else 0.0)
    return {"raw": raw, "think": think_text, "answer": answer_text,
            "wall_s": wall, "pred_n": pred_n, "tps": tps}


# ---------------------------------------------------------------------------
# Per-item generation (native / two-phase x completion / chat)
# ---------------------------------------------------------------------------

class ItemRunner:
    def __init__(self, tok: Any, *, transport: str, two_phase: bool, answer_cap: int) -> None:
        self.tok = tok
        self.transport = transport
        self.two_phase = two_phase
        self.answer_cap = int(answer_cap)
        self.close_id = tok.encode("</think>", add_special_tokens=False)[0]
        self.newline_ids = tok.encode("\n", add_special_tokens=False)

    def _prompt_ids(self, user_text: str) -> list[int]:
        prompt_str = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True)
        return [int(t) for t in self.tok.encode(prompt_str, add_special_tokens=False)]

    def run(self, url: str, item: dict[str, Any], *, budget: int, seed: int) -> dict[str, Any]:
        user_text = str(item["user"])
        if self.transport == "chat":
            if self.two_phase and budget >= 0:
                raise ValueError("--two-phase requer --transport completion")
            cap = (budget + self.answer_cap) if budget >= 0 else UNRESTRICTED_CAP
            out = post_chat(url, [{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": user_text}],
                            max_tokens=cap, seed=seed)
            think_n = len(self.tok.encode(out["think"], add_special_tokens=False)) if out["think"] else 0
            if THINK_BUDGET_SENTINEL in out["think"]:
                # server injects the sentinel at exhaustion; don't bill it as model think tokens
                think_n -= len(self.tok.encode(THINK_BUDGET_SENTINEL, add_special_tokens=False))
            answer_n = len(self.tok.encode(out["answer"], add_special_tokens=False)) if out["answer"] else 0
            hit = detect_hit_think_budget(
                budget=budget, think_tokens=think_n,
                sentinel_hit=THINK_BUDGET_SENTINEL in out["think"],
                closed_naturally=True)
            return {"raw": out["raw"], "think_tokens": think_n, "answer_tokens": answer_n,
                    "total_tokens": int(out["pred_n"] or think_n + answer_n),
                    "wall_s": out["wall_s"], "tps": out["tps"], "hit_think_budget": hit}

        prompt_ids = self._prompt_ids(user_text)
        if self.two_phase and budget > 0:
            p1 = post_completion_ids(url, prompt_ids, n_predict=budget, seed=seed)
            think_n, answer_ids_1, closed1 = split_generated_ids(p1["ids"], self.close_id)
            prompt2 = build_phase2_prompt_ids(prompt_ids, p1["ids"], self.close_id, self.newline_ids)
            p2 = post_completion_ids(url, prompt2, n_predict=self.answer_cap, seed=seed)
            answer_ids = answer_ids_1 + list(p2["ids"])
            think_text = self.tok.decode(p1["ids"][:think_n], skip_special_tokens=True)
            answer_text = self.tok.decode(answer_ids, skip_special_tokens=True)
            raw = f"<think>{think_text}</think>\n{answer_text}"
            total = int(p1["pred_n"]) + int(p2["pred_n"])
            wall = p1["wall_s"] + p2["wall_s"]
            hit = detect_hit_think_budget(budget=budget, think_tokens=think_n,
                                          closed_naturally=closed1, phase1_truncated=not closed1)
            return {"raw": raw, "think_tokens": think_n,
                    "answer_tokens": len(answer_ids), "total_tokens": total,
                    "wall_s": wall, "tps": (total / wall if wall > 0 else 0.0),
                    "hit_think_budget": hit}
        if self.two_phase and budget == 0:
            prompt2 = list(prompt_ids) + [self.close_id, *self.newline_ids]
            p2 = post_completion_ids(url, prompt2, n_predict=self.answer_cap, seed=seed)
            answer_text = self.tok.decode(p2["ids"], skip_special_tokens=True)
            return {"raw": f"<think></think>\n{answer_text}", "think_tokens": 0,
                    "answer_tokens": int(p2["pred_n"]), "total_tokens": int(p2["pred_n"]),
                    "wall_s": p2["wall_s"], "tps": p2["tps"], "hit_think_budget": True}

        cap = (budget + self.answer_cap) if budget >= 0 else UNRESTRICTED_CAP
        out = post_completion_ids(url, prompt_ids, n_predict=cap, seed=seed)
        think_n, answer_ids, closed = split_generated_ids(out["ids"], self.close_id)
        think_text = self.tok.decode(out["ids"][:think_n], skip_special_tokens=True)
        answer_text = self.tok.decode(answer_ids, skip_special_tokens=True)
        raw = f"<think>{think_text}</think>\n{answer_text}" if closed else f"<think>{think_text}"
        hit = detect_hit_think_budget(
            budget=budget, think_tokens=think_n,
            sentinel_hit=THINK_BUDGET_SENTINEL in think_text, closed_naturally=closed)
        return {"raw": raw, "think_tokens": think_n, "answer_tokens": len(answer_ids),
                "total_tokens": int(out["pred_n"]), "wall_s": out["wall_s"],
                "tps": out["tps"], "hit_think_budget": hit}


# ---------------------------------------------------------------------------
# Empirical probe: does b12939 enforce intermediate budgets natively?
# ---------------------------------------------------------------------------

def run_probe(gguf: Path, backend_dir: Path, out_dir: Path, tok: Any, *,
              ctx: int, threads: int, seed: int) -> list[dict[str, Any]]:
    """1 hard prompt x budgets {64,128,220}: native (server restart) and
    per-request override, on both transports. Prints + returns observations."""
    from src.hw_guard import enforce_hw_safety  # noqa: PLC0415

    hard = next(i for i in EFFORT_SUITE if i["id"] == "eff_h5_arch_queue_broker")
    user_text = str(hard["user"])
    close_id = tok.encode("</think>", add_special_tokens=False)[0]
    results: list[dict[str, Any]] = []

    def _record(mode: str, transport: str, budget: int, think_n: int, total: int,
                sentinel: bool, wall: float) -> None:
        row = {"mode": mode, "transport": transport, "budget": budget,
               "think_tokens": think_n, "total_tokens": total,
               "sentinel_seen": sentinel, "wall_s": round(wall, 2),
               "enforced": bool(budget >= 0 and think_n <= budget + 2)}
        results.append(row)
        print(f"[PROBE] {mode:12s} transport={transport:10s} budget={budget:>4} "
              f"think_tok={think_n:>5} total={total:>5} sentinel={sentinel} "
              f"enforced={row['enforced']}", flush=True)

    def _completion(url: str, budget: int, *, per_request: bool) -> None:
        prompt_ids = [int(t) for t in tok.encode(tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True), add_special_tokens=False)]
        out = post_completion_ids(url, prompt_ids, n_predict=budget + ANSWER_CAP, seed=seed,
                                  reasoning_budget=budget if per_request else None)
        think_n, _ans, _closed = split_generated_ids(out["ids"], close_id)
        think_text = tok.decode(out["ids"][:think_n], skip_special_tokens=True)
        _record("per-request" if per_request else "native", "completion", budget,
                think_n, int(out["pred_n"]), THINK_BUDGET_SENTINEL in think_text, out["wall_s"])

    def _chat(url: str, budget: int, *, per_request: bool) -> None:
        out = post_chat(url, [{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": user_text}],
                        max_tokens=budget + ANSWER_CAP, seed=seed,
                        reasoning_budget=budget if per_request else None)
        think_n = len(tok.encode(out["think"], add_special_tokens=False)) if out["think"] else 0
        _record("per-request" if per_request else "native", "chat", budget,
                think_n, int(out["pred_n"] or think_n),
                THINK_BUDGET_SENTINEL in out["think"], out["wall_s"])

    guard = ServerGuard(gguf=gguf, backend_dir=backend_dir, budget=-1, ctx=ctx,
                        threads=threads, seed=seed, alias="sweep-probe",
                        log_path=out_dir / "llama_server_probe.log")
    try:
        enforce_hw_safety("probe:per-request:start")
        url = guard.start()
        _completion(url, 64, per_request=True)
        _chat(url, 64, per_request=True)
        guard.stop()
        for budget in (64, 128, 220):
            enforce_hw_safety(f"probe:native:{budget}:start")
            guard = ServerGuard(gguf=gguf, backend_dir=backend_dir, budget=budget, ctx=ctx,
                                threads=threads, seed=seed, alias="sweep-probe",
                                log_path=out_dir / f"llama_server_probe_{budget}.log")
            url = guard.start()
            _completion(url, budget, per_request=False)
            _chat(url, budget, per_request=False)
            guard.stop()
    finally:
        guard.stop()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_results.json").write_text(
        json.dumps({"gguf": str(gguf), "observations": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_report(results: dict[str, Any]) -> str:
    rows = results.get("budgets") or []
    frontier = results.get("pareto_frontier") or []
    lines = [
        f"# Thinking-Effort Sweep — {results.get('name', 'run')}",
        "",
        f"- Gerado: {results.get('timestamp_utc', '—')}",
        f"- GGUF: `{results.get('gguf', '—')}`",
        f"- Suite: `{results.get('suite', 'effort18')}` (n={results.get('n_prompts', 0)}) "
        f"| seed={results.get('seed', SEED)}",
        f"- Modo: transport={results.get('transport', 'completion')} "
        f"| two-phase={results.get('two_phase', False)}",
        f"- Fronteira de Pareto (budgets): {frontier}",
        f"- Budget recomendado (menor custo a ≤0.01 do melhor composite): "
        f"**{results.get('recommended_budget', '—')}**",
        "",
        "## Pareto (Quality x Tokens x Latency)",
        "",
        "| budget | composite | easy | med | hard | fmt% | avg_think_tok | avg_total_tok | "
        "max_think_tok | avg_wall_s | avg_tps | hit_easy% | hit_hard% |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        mark = " ★" if int(row["budget"]) in frontier else ""
        lines.append(
            f"| {row['budget']}{mark} | {row['composite']:.4f} | {row['easy']:.4f} | "
            f"{row['medium']:.4f} | {row['hard']:.4f} | {row['format_valid_pct']:.1f} | "
            f"{row['avg_think_tokens']:.1f} | {row['avg_total_tokens']:.1f} | "
            f"{row['max_think_tokens']} | {row['avg_wall_s']:.2f} | {row['avg_tps']:.1f} | "
            f"{100 * row['hit_budget_rate_easy']:.1f} | {100 * row['hit_budget_rate_hard']:.1f} |"
        )
    lines += [
        "",
        "_★ = fronteira de Pareto. `max_think_tok` >> budget indica budget NAO imposto "
        "nativamente pela build atual (use --two-phase)._",
        "",
        "## Budget exhaustion separa hard de easy?",
        "",
    ]
    for row in rows:
        lines.append(
            f"- budget={row['budget']}: hit_easy={100 * row['hit_budget_rate_easy']:.1f}% "
            f"vs hit_hard={100 * row['hit_budget_rate_hard']:.1f}% "
            f"(delta={100 * (row['hit_budget_rate_hard'] - row['hit_budget_rate_easy']):+.1f}pp)"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def print_pareto_table(rows: list[dict[str, Any]]) -> None:
    print("budget | composite | easy | med | hard | fmt% | avg_think_tok | avg_wall_s | "
          "hit_easy% | hit_hard%", flush=True)
    for r in rows:
        print(f"{r['budget']:>6} | {r['composite']:.4f} | {r['easy']:.4f} | {r['medium']:.4f} | "
              f"{r['hard']:.4f} | {r['format_valid_pct']:.1f} | {r['avg_think_tokens']:.1f} | "
              f"{r['avg_wall_s']:.2f} | {100 * r['hit_budget_rate_easy']:.1f} | "
              f"{100 * r['hit_budget_rate_hard']:.1f}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gguf", type=Path, required=True, help="GGUF a avaliar")
    p.add_argument("--name", default="model", help="Rotulo do run/modelo")
    p.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS,
                   help="Budgets de thinking (-1 = unrestricted; padrao: 0 64 128 220 384 512 -1)")
    p.add_argument("--out-dir", type=Path, default=None, help="Diretorio de saida")
    p.add_argument("--suite", default="effort18", help="'effort18' (built-in) ou caminho JSONL (id/tier/user/gold)")
    p.add_argument("--backend-dir", type=Path, default=DEFAULT_BACKEND_DIR)
    p.add_argument("--ctx", type=int, default=CTX_SIZE)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--answer-cap", type=int, default=ANSWER_CAP, help="Max tokens da resposta apos o think")
    p.add_argument("--transport", choices=["completion", "chat"], default="completion")
    p.add_argument("--two-phase", action="store_true",
                   help="Fallback: corta o think em N tokens, injeta </think> e continua (completion only)")
    p.add_argument("--limit", type=int, default=0, help="Limita prompts por budget (0=todos; smoke)")
    p.add_argument("--probe", action="store_true",
                   help="So roda o probe empirico de enforcement (1 prompt hard) e sai")
    return p


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    if args.two_phase and args.transport != "completion":
        raise ValueError("--two-phase requer --transport completion")
    out_dir = args.out_dir or (ROOT / "outputs" / "effort_sweep_baseline" / args.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = load_suite(args.suite)
    if args.limit > 0:
        suite = suite[: args.limit]
    leak_report = assert_suite_disjoint(suite)
    print(f"[SWEEP] suite={args.suite} n={len(suite)} leak-check limpo "
          f"({leak_report['n_frozen_strings']} strings congeladas, 0 leaks)", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if args.probe:
        enforce_hw_safety("probe:start")
        run_probe(args.gguf, args.backend_dir, out_dir, tok,
                  ctx=args.ctx, threads=args.threads, seed=args.seed)
        snap = read_hw_snapshot()
        print(f"[SWEEP] probe fim. llama_server_count={snap['llama_server_count']}", flush=True)
        if int(snap["llama_server_count"]) != 0:
            raise RuntimeError(f"llama_server_count={snap['llama_server_count']}, esperado 0")
        return

    runner = ItemRunner(tok, transport=args.transport, two_phase=args.two_phase,
                        answer_cap=args.answer_cap)
    budget_rows: list[dict[str, Any]] = []
    run_id = f"{args.name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    final_hw: dict[str, Any] = {}
    try:
        for budget in args.budgets:
            enforce_hw_safety(f"sweep:{args.name}:budget={budget}:start")
            items: list[dict[str, Any]] = []
            row: dict[str, Any] = {"budget": int(budget), "items": items, "partial": True}
            budget_rows.append(row)
            guard = ServerGuard(
                gguf=args.gguf, backend_dir=args.backend_dir, budget=int(budget),
                ctx=args.ctx, threads=args.threads, seed=args.seed, alias="sweep",
                log_path=out_dir / f"llama_server_budget{budget}.log")
            try:
                url = guard.start()
                for idx, item in enumerate(suite):
                    if idx > 0 and idx % 10 == 0:
                        enforce_hw_safety(f"sweep:{args.name}:budget={budget}:{idx}")
                    gen = runner.run(url, item, budget=int(budget), seed=args.seed + idx)
                    scored = score_item(gen["raw"], item["gold"])
                    rec = {
                        "id": item["id"], "tier": item["tier"], "user": str(item["user"]),
                        "budget": int(budget), **scored,
                        "think_tokens": gen["think_tokens"], "answer_tokens": gen["answer_tokens"],
                        "total_tokens": gen["total_tokens"], "wall_s": round(gen["wall_s"], 3),
                        "tps": round(gen["tps"], 2), "hit_think_budget": bool(gen["hit_think_budget"]),
                        "raw": gen["raw"],
                    }
                    items.append(rec)
                    print(f"[SWEEP {args.name} b={budget}] {idx + 1}/{len(suite)} {item['id']} "
                          f"({item['tier']}) comp={scored['composite']:.3f} "
                          f"think={gen['think_tokens']} tok={gen['total_tokens']} "
                          f"hit={gen['hit_think_budget']}", flush=True)
                row["partial"] = False
            finally:
                guard.stop()
            row.update(aggregate_budget(items))
            print(f"[SWEEP {args.name}] budget={budget} composite={row['composite']:.4f} "
                  f"avg_think={row['avg_think_tokens']} max_think={row['max_think_tokens']} "
                  f"wall={row['avg_wall_s']}s hit_easy={row['hit_budget_rate_easy']:.2f} "
                  f"hit_hard={row['hit_budget_rate_hard']:.2f}", flush=True)
    finally:
        final_hw = read_hw_snapshot()
        print(f"[SWEEP] fim. llama_server_count={final_hw['llama_server_count']}", flush=True)

    for row in budget_rows:
        if "composite" not in row and row.get("items"):
            row.update(aggregate_budget(row["items"]))
    clean_rows = [
        {k: v for k, v in row.items() if k != "items"} for row in budget_rows if "composite" in row
    ]
    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "name": args.name,
        "gguf": str(args.gguf),
        "backend_dir": str(args.backend_dir),
        "suite": args.suite,
        "n_prompts": len(suite),
        "seed": args.seed,
        "ctx": args.ctx,
        "transport": args.transport,
        "two_phase": bool(args.two_phase),
        "answer_cap": args.answer_cap,
        "leak_check": leak_report,
        "pareto_frontier": pareto_frontier(clean_rows),
        "recommended_budget": recommend_budget(clean_rows),
        "final_hw": final_hw,
        "budgets": clean_rows,
        "items": {str(row["budget"]): row.get("items") or [] for row in budget_rows},
    }
    results_path = out_dir / "sweep_results.json"
    report_path = out_dir / "sweep_report.md"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8", newline="\n")
    report_path.write_text(render_report(results), encoding="utf-8", newline="\n")
    print_pareto_table(clean_rows)
    print(f"Pareto frontier: {results['pareto_frontier']} | recomendado: {results['recommended_budget']}", flush=True)
    print(f"Resultados: {results_path}", flush=True)
    print(f"Relatorio:  {report_path}", flush=True)
    if int(final_hw.get("llama_server_count", 0)) != 0:
        raise RuntimeError(f"llama_server_count={final_hw.get('llama_server_count')}, esperado 0")


if __name__ == "__main__":
    main()
