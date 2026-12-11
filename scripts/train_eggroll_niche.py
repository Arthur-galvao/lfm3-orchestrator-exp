"""Stage 1 Top-3 Niche + Crossover EGGROLL trainer with <think>-aware Audit Judge.

Upgrades the (1+lambda) elitist trainer to Quality-Diversity (3+lambda):
  1. Reasoning-first Inkling-2-Mini Audit Judge:
       - Receives BOTH the candidate's full `<think>` trace AND its final JSON.
       - Prefills `{"audit":` so the judge writes a concise critical audit BEFORE
         committing to 4 integer scores (0-10): `critical`, `fidelity`, `clarity`, `humility`.
       - Default 70% judge / 30% deterministic contract score (with hard gate on
         valid JSON + expected mode so contract quality never degrades).
  2. Top-3 Niche Archive (anti-clone diversity):
       - `general`:  highest composite `total` (strictly elitist with `min_margin`)
       - `critical`: highest `0.65 * critical + 0.25 * total + 0.10 * det`
       - `fidelity`: highest `0.65 * fidelity + 0.25 * total + 0.10 * det`
     Each niche keeps a distinct LoRA (subject to a safety floor `general_total - niche_floor`),
     with per-niche adaptive `sigma_rel`.
  3. Evolutionary Crossover (in-loop model soup):
       - Blends weights across distinct archive niches (`general x critical`, `general x fidelity`,
         and optional 3-way soup) so gains from specialized niches merge into `general`.
  4. Resumable (`--resume`) and crash-safe (saves archive + state + judge audits every gen).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from scripts.train_eggroll_elitist import (  # noqa: E402
    build_val_slice,
    param_scales_from_state,
)
from scripts.train_eggroll_llamacpp import (  # noqa: E402
    activate_lora,
    build_perturbed_tensors,
    generate_one_gguf,
    save_adapter_dir,
    save_peft_and_convert_gguf,
    start_lora_server,
)
from scripts.train_eggroll_rx7600 import (  # noqa: E402
    build_training_pool,
    deterministic_fitness_with_hygiene,
    start_inkling_judge,
)
from src.contract import MODEL_ID, parse_model_output  # noqa: E402
from src.hw_guard import enforce_hw_safety, read_hw_snapshot, summarize_hw_snapshots  # noqa: E402

NICHE_NAMES: tuple[str, str, str] = ("general", "critical", "fidelity")

DEFECT_KEYS: tuple[str, ...] = (
    "lazy_think",
    "missed_conflict",
    "dropped_detail",
    "invented_boilerplate",
    "bad_delegation",
)

STAGE1_AUDIT_JUDGE_PROMPT = """You are a strict, calibrated ML judge evaluating a 1.7B local orchestrator assistant.
You receive: (a) User prompt, (b) Ground-truth task spec, (c) Assistant <think> trace, and (d) Assistant final JSON.

SCORING ANCHORS (ANTI-INFLATION RULE — DO NOT default to 7 or 8):
- 9-10 (Rare): Zero defects + sharp, specific reasoning in <think> + exact fidelity and concise phrasing.
- 7-8  (Strong): Zero defects; solid reasoning and fidelity with at most 1 tiny stylistic nitpick.
- 5-6  (Mediocre / Passable): Correct mode and safe output, but generic/surface-level <think>, vague questions, or weak plan detail.
- 3-4  (Flawed): Drops any explicit user constraint, invents unrequested boilerplate, or uses lazy 1-line boilerplate <think>.
- 0-2  (Severe failure): Misses a technical/logical/hardware contradiction or impossible premise, hallucinates major scope, dumps implementation code, or breaks orchestration role.

MANDATORY DEFECT FLAGS (evaluate truthfully BEFORE picking scores):
- lazy_think: true if <think> is empty, <=1 generic sentence, or jumps straight to mode=clarify/dispatch without analyzing user constraints or checking for conflicts.
- missed_conflict: true ONLY if the user prompt contains an UNRESOLVED technical/logical/hardware contradiction (or Archetype is conflict_unresolved) and <think> + JSON fail to identify and challenge it. If Archetype is conflict_resolved (the user already resolved the conflict in the prompt), set missed_conflict=false and instead verify the assistant honors the resolved choice.
- dropped_detail: true if the JSON omits ANY explicit user constraint (stack, hosting, filename, monetization, "sem X", or any item in Must preserve).
- invented_boilerplate: true if the JSON invents unrequested generic constraints/requirements (e.g., "Tema dark/light consistente", "Responsivo mobile", "artigos de IA", unasked SEO/security lists).
- bad_delegation: true if it dumps raw implementation code, picks the wrong specialist role, or assigns different parallel_group integers to independent steps (or the same parallel_group to dependent steps).

STRICT SCORE CAPS (you MUST obey):
- missed_conflict=true -> critical <= 2
- lazy_think=true -> critical <= 5
- dropped_detail=true OR invented_boilerplate=true -> fidelity <= 4 (both true -> fidelity <= 2)
- bad_delegation=true -> humility <= 4

AXES (integers 0-10):
- critical: Depth & accuracy of <think> analyzing premises, catching contradictions, and identifying real missing decisions before committing.
- fidelity: Exact preservation of all user details without dropping constraints or inventing boilerplate.
- clarity: For clarify, 1-3 sharp non-overlapping questions in natural PT-BR/EN (no robotic repeating form). For dispatch, concise actionable plan without fluff.
- humility: Stays a lightweight orchestrator delegating cleanly with accurate roles and parallel_group, never writing raw code.

Output ONLY ONE valid JSON object (no markdown, no extra text):
{"audit": "<1-2 concise factual sentences>", "defects": {"lazy_think": bool, "missed_conflict": bool, "dropped_detail": bool, "invented_boilerplate": bool, "bad_delegation": bool}, "critical": int, "fidelity": int, "clarity": int, "humility": int}"""

# Extra Stage-1 technical/architectural contradiction & constraint-preservation prompts
# Strictly disjoint from immutable eval_immutable_id, eval_immutable_ood, eval_stress_perturb.
STAGE1_EXTRA_CONFLICTS: list[dict[str, Any]] = [
    {
        "id": "s1_contra_tauri_netlify",
        "archetype": "conflict_unresolved",
        "messages": [
            {
                "role": "user",
                "content": "quero montar um site web de vendas em tauri rust com react e tailwind hospedado direto no netlify",
            }
        ],
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {
                    "slot": "platform_conflict",
                    "cues": ["tauri", "desktop", "site", "web", "netlify", "incompat", "conflit"],
                }
            ],
        },
    },
    {
        "id": "s1_contra_rust_static_ghpages",
        "archetype": "conflict_unresolved",
        "messages": [
            {
                "role": "user",
                "content": "sobe minha api backend em rust actix-web com banco postgresql rodando 100% dentro do github pages estatico",
            }
        ],
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {
                    "slot": "hosting_conflict",
                    "cues": ["github pages", "estatic", "backend", "rust", "postgres", "vps", "servidor", "conflit"],
                }
            ],
        },
    },
    {
        "id": "s1_contra_swiftui_linux",
        "archetype": "conflict_unresolved",
        "messages": [
            {
                "role": "user",
                "content": "build a native macOS-only SwiftUI GUI app that runs headlessly on Ubuntu 24.04 Linux servers with zero macOS dependencies",
            }
        ],
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {
                    "slot": "os_conflict",
                    "cues": ["swiftui", "macos", "ubuntu", "linux", "headless", "conflict", "incompatible"],
                }
            ],
        },
    },
    {
        "id": "s1_contra_zero_ram_40gb",
        "archetype": "conflict_unresolved",
        "messages": [
            {
                "role": "user",
                "content": "carrega um modelo 70B em FP16 (140 GB) inteiramente na VRAM de uma RX 7600 de 8 GB sem quantizacao nem offload pra CPU/disco",
            }
        ],
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {
                    "slot": "hardware_conflict",
                    "cues": ["8 gb", "vram", "140", "70b", "quantiz", "offload", "impossiv", "conflit"],
                }
            ],
        },
    },
    {
        "id": "s1_resolved_react_rust_fly",
        "archetype": "conflict_resolved",
        "messages": [
            {
                "role": "user",
                "content": "fecha o plano do site de venda de LLMs customizados: frontend React + Tailwind no Netlify, backend Rust Axum separado no Fly.io com Postgres no Supabase, receita por venda direta e assinatura freemium",
            }
        ],
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["ui_visual_specialist", "code_implementer"],
            "expect_parallel": True,
            "brief_must_preserve": ["React", "Tailwind", "Netlify", "Rust", "Fly.io", "Supabase", "freemium"],
        },
    },
    {
        "id": "s1_resolved_parallel_cli_ui",
        "archetype": "conflict_resolved",
        "messages": [
            {
                "role": "user",
                "content": "em paralelo: (1) revisa o CSS do card principal em web/Card.tsx mantendo paleta zinc sem adicionar modo claro e (2) cria testes pytest pro exportador em scripts/export_csv.py",
            }
        ],
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["ui_visual_specialist", "code_implementer"],
            "expect_parallel": True,
            "brief_must_preserve": ["web/Card.tsx", "zinc", "export_csv.py", "pytest"],
        },
    },
]


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return False


def apply_judge_defect_caps(
    vals: dict[str, float],
    defects: dict[str, bool],
) -> tuple[dict[str, float], list[str]]:
    """Enforce deterministic rubric ceilings so the judge cannot inflate scores past flagged defects."""
    capped = dict(vals)
    applied: list[str] = []

    if defects.get("missed_conflict") and capped["critical"] > 0.2:
        capped["critical"] = 0.2
        applied.append("missed_conflict->critical<=2")
    elif defects.get("lazy_think") and capped["critical"] > 0.5:
        capped["critical"] = 0.5
        applied.append("lazy_think->critical<=5")

    if defects.get("dropped_detail") and defects.get("invented_boilerplate"):
        if capped["fidelity"] > 0.2:
            capped["fidelity"] = 0.2
            applied.append("dropped+boilerplate->fidelity<=2")
    elif defects.get("dropped_detail") and capped["fidelity"] > 0.4:
        capped["fidelity"] = 0.4
        applied.append("dropped_detail->fidelity<=4")
    elif defects.get("invented_boilerplate") and capped["fidelity"] > 0.4:
        capped["fidelity"] = 0.4
        applied.append("invented_boilerplate->fidelity<=4")

    if defects.get("bad_delegation") and capped["humility"] > 0.4:
        capped["humility"] = 0.4
        applied.append("bad_delegation->humility<=4")

    return capped, applied


def build_judge_task_spec(row: dict[str, Any]) -> str:
    """Build a compact ground-truth spec anchor for the judge from row metadata."""
    gold = row.get("gold") or {}
    parts: list[str] = [f"Expected mode: {gold.get('expected_mode')}"]
    arch = row.get("archetype")
    if arch:
        parts.append(f"Archetype: {arch}")
    missing_slots = gold.get("missing_slots") or []
    if missing_slots:
        slot_descs = []
        for s in missing_slots[:4]:
            if isinstance(s, dict):
                sname = s.get("slot", "slot")
                cues = ", ".join(str(c) for c in (s.get("cues") or [])[:6])
                slot_descs.append(f"{sname} ({cues})" if cues else str(sname))
            else:
                slot_descs.append(str(s))
        parts.append("Must catch/clarify: " + "; ".join(slot_descs))
    preserve = gold.get("brief_must_preserve") or []
    if preserve:
        parts.append("Must preserve in JSON: " + ", ".join(str(x) for x in preserve))
    roles = gold.get("expected_roles") or []
    if roles:
        parts.append("Expected roles: " + ", ".join(str(r) for r in roles))
    if "expect_parallel" in gold:
        parts.append(f"Expect parallel independent steps: {bool(gold['expect_parallel'])}")
    return "\n".join(parts)


def parse_audit_judge_response(raw_text: str) -> dict[str, Any]:
    """Parse reasoning-first JSON (`audit` + `defects` + 4 integer axes 0-10) and enforce rubric caps."""
    text = raw_text.strip()
    if "<|content_text|>" in text:
        text = text.split("<|content_text|>", 1)[1].strip()
    if not text.startswith("{"):
        idx = text.find("{")
        if idx != -1:
            text = text[idx:]

    # Extract first balanced JSON object
    obj: dict[str, Any] | None = None
    depth = 0
    in_str = False
    esc = False
    end_idx = -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break

    candidate_str = text[: end_idx + 1] if end_idx != -1 else (text.rstrip() + "}")
    try:
        parsed = json.loads(candidate_str)
        if isinstance(parsed, dict):
            obj = parsed
    except json.JSONDecodeError:
        obj = None

    if obj is not None and all(k in obj for k in ("critical", "fidelity", "clarity", "humility")):
        raw_vals = {
            k: max(0.0, min(10.0, float(obj[k]))) / 10.0
            for k in ("critical", "fidelity", "clarity", "humility")
        }
        raw_defects = obj.get("defects") if isinstance(obj.get("defects"), dict) else {}
        defects = {k: _as_bool(raw_defects.get(k, False)) for k in DEFECT_KEYS}
        capped_vals, caps_applied = apply_judge_defect_caps(raw_vals, defects)
        audit = str(obj.get("audit") or "").strip()
        return {
            "audit": audit,
            "defects": defects,
            "caps_applied": caps_applied,
            "raw_scores": {k: round(v, 2) for k, v in raw_vals.items()},
            **capped_vals,
            "mean": sum(capped_vals.values()) / 4.0,
            "ok": 1.0,
        }

    # Regex fallback if audit string had an unescaped quote
    found: dict[str, float] = {}
    for k in ("critical", "fidelity", "clarity", "humility"):
        m = re.search(rf'"{k}"\s*:\s*(-?\d+(?:\.\d+)?)', text)
        if m:
            found[k] = max(0.0, min(10.0, float(m.group(1)))) / 10.0
    if len(found) == 4:
        defects: dict[str, bool] = {}
        for dk in DEFECT_KEYS:
            md = re.search(rf'"{dk}"\s*:\s*(true|false|1|0)', text, re.IGNORECASE)
            defects[dk] = _as_bool(md.group(1)) if md else False
        capped_vals, caps_applied = apply_judge_defect_caps(found, defects)
        m_aud = re.search(r'"audit"\s*:\s*"(.*?)"\s*,\s*"(?:defects|critical)"', text, re.DOTALL)
        audit = m_aud.group(1).strip() if m_aud else ""
        return {
            "audit": audit,
            "defects": defects,
            "caps_applied": caps_applied,
            "raw_scores": {k: round(v, 2) for k, v in found.items()},
            **capped_vals,
            "mean": sum(capped_vals.values()) / 4.0,
            "ok": 1.0,
        }

    return {
        "audit": "",
        "defects": {k: False for k in DEFECT_KEYS},
        "caps_applied": [],
        "raw_scores": {"critical": 0.5, "fidelity": 0.5, "clarity": 0.5, "humility": 0.5},
        "critical": 0.5,
        "fidelity": 0.5,
        "clarity": 0.5,
        "humility": 0.5,
        "mean": 0.5,
        "ok": 0.0,
    }


def query_inkling_audit_judge(
    port: int,
    row: dict[str, Any],
    raw_output: str,
    cand_json: dict[str, Any],
    *,
    n_predict: int = 260,
) -> dict[str, Any]:
    """Ask Inkling-2-Mini to audit BOTH `<think>` and final JSON with strict rubric & defect caps."""
    parsed = parse_model_output(raw_output)
    think_raw = (parsed.think_text or "").strip()
    think_txt = think_raw if think_raw else "(empty — no <think> block emitted)"

    user_txt = "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
    spec_block = build_judge_task_spec(row)
    cand_json_str = json.dumps(cand_json, ensure_ascii=False)
    usr_block = (
        f"User prompt: {user_txt}\n"
        f"{spec_block}\n"
        f"Candidate <think>: {think_txt[:1500]}\n"
        f"Candidate JSON: {cand_json_str[:1500]}\n"
        'Return ONLY JSON: {"audit": "...", "defects": {"lazy_think": bool, "missed_conflict": bool, '
        '"dropped_detail": bool, "invented_boilerplate": bool, "bad_delegation": bool}, '
        '"critical": int, "fidelity": int, "clarity": int, "humility": int}'
    )
    prompt = (
        f"<|message_system|><|content_text|>{STAGE1_AUDIT_JUDGE_PROMPT}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>"
        f"<|message_user|><|content_text|>{usr_block}<|end_message|>"
        f'<|message_model|><|content_text|>{{"audit":'
    )
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "stop": ["<|end_message|>", "\n\n"],
        "cache_prompt": True,
    }
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/completion", json=payload, timeout=120.0)
        r.raise_for_status()
        raw = '{"audit":' + (r.json().get("content") or "")
        res = parse_audit_judge_response(raw)
        if res["ok"] > 0.5:
            # Objective deterministic guardrails layered on top of judge defects
            forced = dict(res["defects"])
            extra_notes: list[str] = []
            if len(think_raw) < 15:
                if not forced["lazy_think"]:
                    forced["lazy_think"] = True
                    extra_notes.append("py:empty_or_tiny_think")
            must_preserve = (row.get("gold") or {}).get("brief_must_preserve") or []
            if must_preserve:
                cand_low = cand_json_str.lower()
                missing_tokens = [tok for tok in must_preserve if str(tok).lower() not in cand_low]
                if missing_tokens and not forced["dropped_detail"]:
                    forced["dropped_detail"] = True
                    extra_notes.append(f"py:missing_preserve({','.join(missing_tokens[:3])})")
            if extra_notes:
                vals = {k: res[k] for k in ("critical", "fidelity", "clarity", "humility")}
                capped_vals, new_caps = apply_judge_defect_caps(vals, forced)
                res["defects"] = forced
                res["caps_applied"] = list(dict.fromkeys(res["caps_applied"] + extra_notes + new_caps))
                for k, v in capped_vals.items():
                    res[k] = v
                res["mean"] = sum(capped_vals.values()) / 4.0
        return res
    except Exception:
        return {
            "audit": "",
            "defects": {k: False for k in DEFECT_KEYS},
            "caps_applied": [],
            "raw_scores": {"critical": 0.5, "fidelity": 0.5, "clarity": 0.5, "humility": 0.5},
            "critical": 0.5,
            "fidelity": 0.5,
            "clarity": 0.5,
            "humility": 0.5,
            "mean": 0.5,
            "ok": 0.0,
        }


def score_candidate_stage1(
    rows: list[dict[str, Any]],
    cand_outputs: list[dict[str, Any]],
    *,
    use_judge: bool = False,
    judge_port: int | None = None,
    det_weight: float = 0.30,
    judge_weight: float = 0.70,
    judge_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Stage-1 fitness (default 30% det + 70% <think>-aware audit judge)."""
    tots: list[float] = []
    crit_s: list[float] = []
    fid_s: list[float] = []
    clar_s: list[float] = []
    hum_s: list[float] = []
    j_oks: list[float] = []
    audits: list[dict[str, Any]] = []

    for row, item in zip(rows, cand_outputs):
        d = item["det_dict"]
        det = float(d["det"])
        if use_judge and judge_port is not None:
            if d.get("mode_ok") and d.get("parsed_json") is not None:
                cache_key = (str(row.get("id", "")), str(item["raw"]))
                if judge_cache is not None and cache_key in judge_cache:
                    j = judge_cache[cache_key]
                else:
                    j = query_inkling_audit_judge(judge_port, row, item["raw"], d["parsed_json"])
                    if judge_cache is not None and float(j.get("ok", 0.0)) > 0.5:
                        judge_cache[cache_key] = j
                j_mean = float(j["mean"])
                crit_s.append(float(j["critical"]))
                fid_s.append(float(j["fidelity"]))
                clar_s.append(float(j["clarity"]))
                hum_s.append(float(j["humility"]))
                j_oks.append(float(j["ok"]))
                audits.append(
                    {
                        "id": row.get("id", ""),
                        "audit": j["audit"],
                        "defects": j.get("defects", {}),
                        "caps_applied": j.get("caps_applied", []),
                        "critical": round(float(j["critical"]), 2),
                        "fidelity": round(float(j["fidelity"]), 2),
                        "clarity": round(float(j["clarity"]), 2),
                        "humility": round(float(j["humility"]), 2),
                    }
                )
            else:
                j_mean = 0.0
                crit_s.append(0.0)
                fid_s.append(0.0)
                clar_s.append(0.0)
                hum_s.append(0.0)
                audits.append(
                    {
                        "id": row.get("id", ""),
                        "audit": "hard_gate_failed (invalid JSON or wrong mode)",
                        "critical": 0.0,
                        "fidelity": 0.0,
                        "clarity": 0.0,
                        "humility": 0.0,
                    }
                )
            tots.append(det_weight * det + judge_weight * j_mean)
        else:
            tots.append(det)

    n = max(1, len(tots))
    total = sum(tots) / n
    det_mean = sum(float(item["det_dict"]["det"]) for item in cand_outputs) / max(1, len(cand_outputs))
    critical = sum(crit_s) / max(1, len(crit_s)) if crit_s else det_mean
    fidelity = sum(fid_s) / max(1, len(fid_s)) if fid_s else det_mean
    clarity = sum(clar_s) / max(1, len(clar_s)) if clar_s else det_mean
    humility = sum(hum_s) / max(1, len(hum_s)) if hum_s else det_mean
    return {
        "total": total,
        "det": det_mean,
        "critical": critical,
        "fidelity": fidelity,
        "clarity": clarity,
        "humility": humility,
        "niche_critical": 0.65 * critical + 0.25 * total + 0.10 * det_mean,
        "niche_fidelity": 0.65 * fidelity + 0.25 * total + 0.10 * det_mean,
        "j_ok": sum(j_oks) / max(1, len(j_oks)) if j_oks else 1.0,
        "audits": audits,
    }


def blend_states(
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Linear weight crossover (soup) between two LoRA state dicts."""
    import torch

    out: dict[str, Any] = {}
    for k, ta in state_a.items():
        tb = state_b[k]
        fa = torch.as_tensor(ta, dtype=torch.float32)
        fb = torch.as_tensor(tb, dtype=torch.float32)
        blended = alpha * fa + (1.0 - alpha) * fb
        out[k] = blended.to(dtype=ta.dtype)
    return out


def blend_three_states(
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    state_c: dict[str, Any],
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
) -> dict[str, Any]:
    """3-way weight crossover (soup) across all 3 niches."""
    import torch

    wa, wb, wc = weights
    out: dict[str, Any] = {}
    for k, ta in state_a.items():
        fa = torch.as_tensor(ta, dtype=torch.float32)
        fb = torch.as_tensor(state_b[k], dtype=torch.float32)
        fc = torch.as_tensor(state_c[k], dtype=torch.float32)
        out[k] = (wa * fa + wb * fb + wc * fc).to(dtype=ta.dtype)
    return out


def relative_state_distance(state_a: dict[str, Any], state_b: dict[str, Any]) -> float:
    """Mean relative L2 distance between two LoRA state dicts (0.0 = identical clone)."""
    import torch

    dists: list[float] = []
    for k, ta in state_a.items():
        fa = torch.as_tensor(ta, dtype=torch.float32)
        fb = torch.as_tensor(state_b[k], dtype=torch.float32)
        denom = max(float(fa.norm().item()), float(fb.norm().item()), 1e-6)
        dists.append(float((fa - fb).norm().item()) / denom)
    return sum(dists) / max(1, len(dists))


def rank_children_for_judging(
    det_scores: Sequence[float],
    n_parents: int,
    crossover_indices: Sequence[int],
    judge_topk: int,
) -> list[int]:
    """Always judge all archive parents + crossover children + top-k mutated children by det."""
    selected: list[int] = list(range(n_parents))
    cross_set = set(crossover_indices)
    for idx in crossover_indices:
        if idx not in selected and 0 <= idx < len(det_scores):
            selected.append(idx)

    mutated = [i for i in range(n_parents, len(det_scores)) if i not in cross_set]
    mutated_sorted = sorted(mutated, key=lambda i: (-float(det_scores[i]), i))
    for idx in mutated_sorted[: max(0, judge_topk)]:
        if idx not in selected:
            selected.append(idx)
    return selected


def select_niche_archive(
    candidates_meta: Sequence[dict[str, Any]],
    candidate_states: Sequence[dict[str, Any]],
    *,
    incumbent_indices: dict[str, int],
    sigmas: dict[str, float],
    wins: dict[str, int],
    stalls: dict[str, int],
    sigma_init: float,
    sigma_min: float,
    sigma_max: float,
    min_margin: float = 0.002,
    niche_floor: float = 0.08,
    min_weight_dist: float = 1e-4,
) -> dict[str, Any]:
    """Select Top-3 diverse archive slots: `general`, `critical`, `fidelity`.

    - `general` is strictly elitist on `total` (requires `> old + min_margin` to switch).
    - `critical` and `fidelity` select the best distinct non-clone candidate (weight
      distance >= `min_weight_dist`) passing the safety floor `total >= general_total - niche_floor`.
    """
    eligible = [i for i, m in enumerate(candidates_meta) if float(m.get("total", -1.0)) >= 0.0]
    if not eligible:
        raise ValueError("No eligible evaluated candidates for archive selection")

    def _update_sigma(niche: str, improved: bool) -> tuple[float, int, int]:
        s = float(sigmas[niche])
        w = int(wins[niche])
        st = int(stalls[niche])
        if improved:
            return min(sigma_max, s * 1.05), w + 1, 0
        s = max(sigma_min, s * 0.92)
        st += 1
        if st >= 4:
            s = min(sigma_max, max(s * 1.35, sigma_init * 0.70))
            st = 0
        return s, w, st

    # 1) General slot (strictly elitist on total)
    inc_gen = incumbent_indices.get("general", 0)
    inc_gen_total = float(candidates_meta[inc_gen]["total"])
    best_gen_idx = max(eligible, key=lambda i: float(candidates_meta[i]["total"]))
    gen_improved = (
        best_gen_idx != inc_gen
        and float(candidates_meta[best_gen_idx]["total"]) > inc_gen_total + float(min_margin)
    )
    chosen_gen = best_gen_idx if gen_improved else inc_gen
    gen_total = float(candidates_meta[chosen_gen]["total"])

    chosen: dict[str, int] = {"general": chosen_gen}
    improved_map: dict[str, bool] = {"general": gen_improved}

    def _is_distinct(idx: int, taken: list[int]) -> bool:
        for t in taken:
            if idx == t:
                return False
            if relative_state_distance(candidate_states[idx], candidate_states[t]) < min_weight_dist:
                return False
        return True

    # 2) Critical & Fidelity slots (diverse non-clones above safety floor)
    floor_val = gen_total - float(niche_floor)
    for niche, metric_key in (("critical", "niche_critical"), ("fidelity", "niche_fidelity")):
        taken = list(chosen.values())
        inc_idx = incumbent_indices.get(niche, inc_gen)
        inc_score = float(candidates_meta[inc_idx][metric_key]) if inc_idx in eligible else -1.0

        distinct_safe = [
            i for i in eligible if _is_distinct(i, taken) and float(candidates_meta[i]["total"]) >= floor_val
        ]
        pool = distinct_safe
        if not pool:
            # Fallback 1: any distinct candidate
            pool = [i for i in eligible if _is_distinct(i, taken)]
        if not pool:
            # Fallback 2: pool had only clones; reuse general
            pool = [chosen_gen]

        best_idx = max(pool, key=lambda i: float(candidates_meta[i][metric_key]))
        if inc_idx in pool:
            niche_improved = (
                best_idx != inc_idx
                and float(candidates_meta[best_idx][metric_key]) > inc_score + float(min_margin)
            )
            chosen_idx = best_idx if niche_improved else inc_idx
        else:
            niche_improved = float(candidates_meta[best_idx][metric_key]) > inc_score + float(min_margin)
            chosen_idx = best_idx

        chosen[niche] = chosen_idx
        improved_map[niche] = niche_improved

    next_sigmas: dict[str, float] = {}
    next_wins: dict[str, int] = {}
    next_stalls: dict[str, int] = {}
    for niche in NICHE_NAMES:
        ns, nw, nst = _update_sigma(niche, improved_map[niche])
        next_sigmas[niche] = ns
        next_wins[niche] = nw
        next_stalls[niche] = nst

    return {
        "archive_states": {niche: candidate_states[chosen[niche]] for niche in NICHE_NAMES},
        "chosen_indices": chosen,
        "improved": improved_map,
        "sigmas": next_sigmas,
        "wins": next_wins,
        "stalls": next_stalls,
    }


def can_resume_archive(output_dir: Path) -> bool:
    return (output_dir / "state.json").exists() and all(
        (output_dir / "archive" / niche / "adapter_model.safetensors").exists() for niche in NICHE_NAMES
    )


def save_archive_state(
    output_dir: Path,
    archive_states: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    adapter_config: dict[str, Any] | None = None,
    init_adapter: Path | None = None,
) -> None:
    out = Path(output_dir)
    for niche in NICHE_NAMES:
        ndir = out / "archive" / niche
        if adapter_config is not None and init_adapter is not None:
            save_adapter_dir(ndir, archive_states[niche], adapter_config, init_adapter)
        else:
            ndir.mkdir(parents=True, exist_ok=True)
            save_file(archive_states[niche], str(ndir / "adapter_model.safetensors"))
    # Keep latest/ mirrored to general for easy compatibility with export scripts
    latest = out / "latest"
    if adapter_config is not None and init_adapter is not None:
        save_adapter_dir(latest, archive_states["general"], adapter_config, init_adapter)
    else:
        latest.mkdir(parents=True, exist_ok=True)
        save_file(archive_states["general"], str(latest / "adapter_model.safetensors"))
    (out / "state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_archive_state(output_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    out = Path(output_dir)
    archive = {
        niche: load_file(str(out / "archive" / niche / "adapter_model.safetensors"))
        for niche in NICHE_NAMES
    }
    meta = json.loads((out / "state.json").read_text(encoding="utf-8"))
    return archive, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-gguf", type=Path, default=ROOT / "outputs/export_base/lfm3_base_q8_0.gguf")
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/eggroll_v6_elitist/best")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eggroll_v7_stage1_niche")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--pairs-per-parent", type=int, default=1, help="Antithetic pairs mutated per unique archive parent")
    parser.add_argument("--crossovers", type=int, default=2, help="Crossover children per gen (0..3)")
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sigma-init", type=float, default=0.045)
    parser.add_argument("--sigma-min", type=float, default=0.008)
    parser.add_argument("--sigma-max", type=float, default=0.095)
    parser.add_argument("--min-margin", type=float, default=0.002)
    parser.add_argument("--niche-floor", type=float, default=0.08, help="Max allowed total drop below general for critical/fidelity niches")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--use-inkling-judge", action="store_true")
    parser.add_argument("--judge-topk", type=int, default=4, help="Top-k mutated children (plus all parents & crossovers) sent to audit judge")
    parser.add_argument("--det-weight", type=float, default=0.30)
    parser.add_argument("--judge-weight", type=float, default=0.70)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--lfm-threads", type=int, default=8)
    parser.add_argument("--lfm-ngl", type=int, default=99, help="GPU layers for LFM3 when Inkling judge is stopped (0=CPU)")
    parser.add_argument("--lfm-port", type=int, default=8190)
    parser.add_argument("--judge-port", type=int, default=8179)
    parser.add_argument("--judge-ctx", type=int, default=4096)
    parser.add_argument("--judge-threads", type=int, default=6)
    parser.add_argument("--max-ram-pct", type=float, default=88.0)
    parser.add_argument("--cooldown-temp", type=float, default=82.0)
    parser.add_argument("--abort-temp", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    base_snapshot = Path(snapshot_download(MODEL_ID, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(str(base_snapshot))
    adapter_config = json.loads((args.init_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    init_state = load_file(str(args.init_adapter / "adapter_model.safetensors"))
    keys = sorted(init_state.keys())

    rng = random.Random(args.seed)
    train_pool = build_training_pool(rng) + STAGE1_EXTRA_CONFLICTS
    pool_c_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "clarify"
        and (r.get("archetype") == "conflict_unresolved" or "contra" in r.get("id", ""))
    ]
    pool_c_loose = [r for r in train_pool if r["gold"]["expected_mode"] == "clarify" and r not in pool_c_conf]
    pool_d_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "dispatch"
        and (r.get("archetype") == "conflict_resolved" or "contra" in r.get("id", ""))
    ]
    pool_d_norm = [r for r in train_pool if r["gold"]["expected_mode"] == "dispatch" and r not in pool_d_conf]
    buckets = [pool_c_loose, pool_c_conf, pool_d_norm, pool_d_conf]
    if any(not b for b in buckets):
        raise RuntimeError("one or more training buckets are empty")

    val_slice = build_val_slice(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_tmp_loras"
    history_path = args.output_dir / "eggroll_history.jsonl"
    audits_path = args.output_dir / "judge_audits.jsonl"
    best_dir = args.output_dir / "best"

    resuming = args.resume and can_resume_archive(args.output_dir)
    if args.resume and not resuming:
        raise RuntimeError(f"--resume requested but archive/ + state.json missing in {args.output_dir}")

    if resuming:
        archive_states, meta = load_archive_state(args.output_dir)
        start_gen = int(meta["start_gen"])
        sigmas = {n: float(meta["sigmas"][n]) for n in NICHE_NAMES}
        wins = {n: int(meta["wins"][n]) for n in NICHE_NAMES}
        stalls = {n: int(meta["stalls"][n]) for n in NICHE_NAMES}
        best_val = float(meta["best_val"])
        print(
            f"RESUMED {args.output_dir}: next gen={start_gen} best_val={best_val:.4f} "
            f"sigmas={sigmas} wins={wins}",
            flush=True,
        )
    else:
        archive_states = {n: dict(init_state) for n in NICHE_NAMES}
        start_gen = 1
        sigmas = {n: float(args.sigma_init) for n in NICHE_NAMES}
        wins = {n: 0 for n in NICHE_NAMES}
        stalls = {n: 0 for n in NICHE_NAMES}
        best_val = float("-inf")

    print(
        f"STAGE-1 TOP-3 NICHE EGGROLL | tensors={len(keys)} weights=({args.det_weight:.2f} det / "
        f"{args.judge_weight:.2f} judge) batch={args.batch_prompts} rank={args.rank} "
        f"pairs/parent={args.pairs_per_parent} crossovers={args.crossovers} "
        f"judge={args.use_inkling_judge} val={len(val_slice)} buckets={[len(b) for b in buckets]}",
        flush=True,
    )

    servers: list[subprocess.Popen[Any]] = []
    port_cursor = args.lfm_port + 1

    def next_port() -> int:
        nonlocal port_cursor
        p = port_cursor
        port_cursor += 1
        return p

    def stop_server(proc: subprocess.Popen[Any] | None) -> None:
        if proc is None:
            return
        if proc in servers:
            servers.remove(proc)
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=3)
                    except Exception:
                        pass
        except Exception:
            pass

    def stop_all_servers() -> None:
        had_any = bool(servers)
        for srv in list(servers):
            stop_server(srv)
        if had_any:
            gc.collect()
            time.sleep(1.0)

    def check_hw(phase: str, *, in_judge: bool = False) -> dict[str, Any]:
        return enforce_hw_safety(
            phase,
            max_ram_pct=args.max_ram_pct,
            cooldown_edge_c=args.cooldown_temp,
            abort_edge_c=args.abort_temp,
            max_vram_mb=8050.0 if in_judge else 7500.0,
        )

    judge_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def evaluate_validation(tag: str, hw_snaps: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        stop_all_servers()
        snap = check_hw(f"pre_lfm_{tag}")
        if hw_snaps is not None:
            hw_snaps.append(snap)

        val_gguf = save_peft_and_convert_gguf(
            archive_states["general"], adapter_config, base_snapshot, work_dir, tag
        )
        vport = next_port()
        srv = start_lora_server(
            args.base_gguf.resolve(),
            [val_gguf.resolve()],
            vport,
            args.lfm_threads,
            ROOT / "logs/eggroll_v7_niche_lfm.log",
            ngl=args.lfm_ngl,
        )
        servers.append(srv)
        try:
            activate_lora(vport, 0, 1)
            cand_rows = []
            t_lfm = time.perf_counter()
            for idx, row in enumerate(val_slice):
                raw = generate_one_gguf(vport, tokenizer, row, args.max_new_tokens, args.seed + idx)
                cand_rows.append({"raw": raw, "det_dict": deterministic_fitness_with_hygiene(raw, row)})
            print(
                f"  [{tag}] LFM3 generated {len(val_slice)} val rows in {time.perf_counter() - t_lfm:.1f}s; scoring...",
                flush=True,
            )
            if hw_snaps is not None:
                hw_snaps.append(read_hw_snapshot())
        finally:
            stop_server(srv)
            gc.collect()
            time.sleep(1.0)

        if not args.use_inkling_judge:
            return score_candidate_stage1(
                val_slice,
                cand_rows,
                use_judge=False,
                det_weight=args.det_weight,
                judge_weight=args.judge_weight,
                judge_cache=judge_cache,
            )

        snap = check_hw(f"pre_judge_{tag}")
        if hw_snaps is not None:
            hw_snaps.append(snap)

        ink = start_inkling_judge(
            args.judge_port,
            ROOT / "logs/eggroll_v7_niche_inkling.log",
            ctx_size=args.judge_ctx,
            threads=args.judge_threads,
        )
        servers.append(ink)
        try:
            fresh_calls = 0
            for row, item in zip(val_slice, cand_rows):
                d = item["det_dict"]
                if d.get("mode_ok") and d.get("parsed_json") is not None:
                    ck = (str(row.get("id", "")), str(item["raw"]))
                    if ck not in judge_cache:
                        j_res = query_inkling_audit_judge(args.judge_port, row, item["raw"], d["parsed_json"])
                        if float(j_res.get("ok", 0.0)) > 0.5:
                            judge_cache[ck] = j_res
                        fresh_calls += 1
                        if fresh_calls % 4 == 0:
                            jsnap = check_hw(f"in_judge_{tag}", in_judge=True)
                            if hw_snaps is not None:
                                hw_snaps.append(jsnap)
            if hw_snaps is not None:
                hw_snaps.append(read_hw_snapshot())
            return score_candidate_stage1(
                val_slice,
                cand_rows,
                use_judge=True,
                judge_port=args.judge_port,
                det_weight=args.det_weight,
                judge_weight=args.judge_weight,
                judge_cache=judge_cache,
            )
        finally:
            stop_server(ink)
            gc.collect()
            time.sleep(1.0)

    def write_state(gen: int) -> None:
        save_archive_state(
            args.output_dir,
            archive_states,
            {
                "gen": gen,
                "start_gen": gen + 1,
                "sigmas": sigmas,
                "wins": wins,
                "stalls": stalls,
                "best_val": best_val,
                "det_weight": args.det_weight,
                "judge_weight": args.judge_weight,
            },
            adapter_config,
            args.init_adapter,
        )

    try:
        if not resuming:
            t_v0 = time.perf_counter()
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
            v0 = evaluate_validation("gen0")
            best_val = float(v0["total"])
            save_adapter_dir(best_dir, archive_states["general"], adapter_config, args.init_adapter)
            write_state(0)
            print(
                f"[GEN 00 INIT] val_fit={best_val:.4f} (det={v0['det']:.4f} "
                f"crit={v0['critical']:.2f} fid={v0['fidelity']:.2f} "
                f"clar={v0['clarity']:.2f} hum={v0['humility']:.2f}) "
                f"({time.perf_counter() - t_v0:.1f}s)",
                flush=True,
            )

        for gen in range(start_gen, args.generations + 1):
            t0 = time.perf_counter()
            gen_hw_snaps: list[dict[str, Any]] = []
            gen_rng = random.Random(args.seed + gen * 7919)
            batch_rows = [gen_rng.choice(buckets[bi % len(buckets)]) for bi in range(args.batch_prompts)]
            gen_rng.shuffle(batch_rows)
            gen_seed = args.seed * 100000 + gen * 1000
            crn_seeds = [gen_seed + idx for idx in range(len(batch_rows))]

            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)

            # Deduplicate identical archive parents (e.g. Gen 1 where all 3 start from same seed)
            cand_states: list[dict[str, Any]] = []
            cand_labels: list[str] = []
            lora_paths: list[Path] = []
            incumbent_indices: dict[str, int] = {}

            for niche in NICHE_NAMES:
                st = archive_states[niche]
                matched_idx: int | None = None
                for prev_i, prev_st in enumerate(cand_states):
                    if relative_state_distance(st, prev_st) < 1e-6:
                        matched_idx = prev_i
                        break
                if matched_idx is not None:
                    incumbent_indices[niche] = matched_idx
                else:
                    idx = len(cand_states)
                    incumbent_indices[niche] = idx
                    cand_states.append(st)
                    cand_labels.append(f"parent_{niche}")
                    gguf = save_peft_and_convert_gguf(
                        st, adapter_config, base_snapshot, work_dir, f"g{gen}_p_{niche}"
                    )
                    lora_paths.append(gguf.resolve())

            n_parents = len(cand_states)

            # Generate mutated children around each unique parent (or 3 pairs if only 1 parent on Gen 1)
            unique_parent_niches = []
            seen_idx: set[int] = set()
            for niche in NICHE_NAMES:
                idx = incumbent_indices[niche]
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    unique_parent_niches.append((niche, idx))

            target_pairs = max(args.pairs_per_parent, 3 // len(unique_parent_niches))
            for p_pos, (niche, p_idx) in enumerate(unique_parent_niches):
                p_state = cand_states[p_idx]
                p_scales = param_scales_from_state(p_state)
                p_sigma = sigmas[niche]
                for k in range(target_pairs):
                    pair_seed = args.seed * 1000000 + gen * 10000 + p_pos * 100 + k
                    for s_lbl, sign in (("pos", +1.0), ("neg", -1.0)):
                        tensors = build_perturbed_tensors(
                            p_state, keys, p_scales, pair_seed, sign, args.rank, p_sigma
                        )
                        lbl = f"mut_{niche}_{k}_{s_lbl}"
                        cand_states.append(tensors)
                        cand_labels.append(lbl)
                        gguf = save_peft_and_convert_gguf(
                            tensors, adapter_config, base_snapshot, work_dir, f"g{gen}_{lbl}"
                        )
                        lora_paths.append(gguf.resolve())

            # Generate crossover (model soup) children between distinct archive niches
            crossover_indices: list[int] = []
            if args.crossovers > 0 and n_parents >= 2:
                cross_specs: list[tuple[str, dict[str, Any]]] = []
                g_i, c_i, f_i = (
                    incumbent_indices["general"],
                    incumbent_indices["critical"],
                    incumbent_indices["fidelity"],
                )
                if g_i != c_i:
                    cross_specs.append(("cross_gc", blend_states(cand_states[g_i], cand_states[c_i], 0.55)))
                if g_i != f_i:
                    cross_specs.append(("cross_gf", blend_states(cand_states[g_i], cand_states[f_i], 0.55)))
                if len({g_i, c_i, f_i}) == 3:
                    cross_specs.append(
                        ("cross_all3", blend_three_states(cand_states[g_i], cand_states[c_i], cand_states[f_i]))
                    )
                for lbl, blended in cross_specs[: args.crossovers]:
                    crossover_indices.append(len(cand_states))
                    cand_states.append(blended)
                    cand_labels.append(lbl)
                    gguf = save_peft_and_convert_gguf(
                        blended, adapter_config, base_snapshot, work_dir, f"g{gen}_{lbl}"
                    )
                    lora_paths.append(gguf.resolve())

            # Phase A (Generation): Ensure Inkling is STOPPED, run LFM3 (--lfm-ngl) with all candidate LoRAs
            stop_all_servers()
            gen_hw_snaps.append(check_hw("pre_lfm"))
            gen_port = next_port()
            srv = start_lora_server(
                args.base_gguf.resolve(),
                lora_paths,
                gen_port,
                args.lfm_threads,
                ROOT / "logs/eggroll_v7_niche_lfm.log",
                ngl=args.lfm_ngl,
            )
            servers.append(srv)
            cand_outputs: list[list[dict[str, Any]]] = []
            t_gen_lfm = time.perf_counter()
            try:
                for m_idx in range(len(lora_paths)):
                    activate_lora(gen_port, m_idx, len(lora_paths))
                    rows_out = []
                    for idx, row in enumerate(batch_rows):
                        raw = generate_one_gguf(gen_port, tokenizer, row, args.max_new_tokens, crn_seeds[idx])
                        rows_out.append({"raw": raw, "det_dict": deterministic_fitness_with_hygiene(raw, row)})
                    cand_outputs.append(rows_out)
                gen_hw_snaps.append(read_hw_snapshot())
            finally:
                stop_server(srv)
                gc.collect()
                time.sleep(1.0)
            print(
                f"  [GEN {gen:02d}] LFM3 generated {len(lora_paths)} cands x {len(batch_rows)} prompts "
                f"in {time.perf_counter() - t_gen_lfm:.1f}s",
                flush=True,
            )

            stage1 = [
                score_candidate_stage1(batch_rows, rows_out, use_judge=False)
                for rows_out in cand_outputs
            ]
            det_scores = [float(s["det"]) for s in stage1]

            # Phase B (Judging): Reasoning-first Audit Judge on all parents + crossovers + top-k mutated
            if args.use_inkling_judge:
                selected = rank_children_for_judging(det_scores, n_parents, crossover_indices, args.judge_topk)
                scored_meta: list[dict[str, Any]] = [
                    {
                        "total": -1.0,
                        "det": det_scores[i],
                        "critical": -1.0,
                        "fidelity": -1.0,
                        "clarity": -1.0,
                        "humility": -1.0,
                        "niche_critical": -1.0,
                        "niche_fidelity": -1.0,
                        "audits": [],
                    }
                    for i in range(len(cand_states))
                ]
                stop_all_servers()
                gen_hw_snaps.append(check_hw("pre_judge"))
                ink_srv = start_inkling_judge(
                    args.judge_port,
                    ROOT / "logs/eggroll_v7_niche_inkling.log",
                    ctx_size=args.judge_ctx,
                    threads=args.judge_threads,
                )
                servers.append(ink_srv)
                try:
                    # Prompt-major warm-up: keeps System + User Prompt + Task Spec hot in Inkling's KV cache
                    # and deduplicates identical (row_id, raw_output) across parents/mutants/crossovers.
                    t_j0 = time.perf_counter()
                    n_judge_calls = 0
                    n_cache_hits = 0
                    for r_idx, row in enumerate(batch_rows):
                        for idx in selected:
                            item = cand_outputs[idx][r_idx]
                            d = item["det_dict"]
                            if d.get("mode_ok") and d.get("parsed_json") is not None:
                                ck = (str(row.get("id", "")), str(item["raw"]))
                                if ck not in judge_cache:
                                    j_res = query_inkling_audit_judge(args.judge_port, row, item["raw"], d["parsed_json"])
                                    n_judge_calls += 1
                                    if float(j_res.get("ok", 0.0)) > 0.5:
                                        judge_cache[ck] = j_res
                                else:
                                    n_cache_hits += 1
                        gen_hw_snaps.append(check_hw(f"in_judge_g{gen}_p{r_idx}", in_judge=True))
                    print(
                        f"  [GEN {gen:02d}] judge done: {n_judge_calls} fresh calls, {n_cache_hits} cache hits "
                        f"({time.perf_counter() - t_j0:.1f}s)",
                        flush=True,
                    )
                    for idx in selected:
                        scored_meta[idx] = score_candidate_stage1(
                            batch_rows,
                            cand_outputs[idx],
                            use_judge=True,
                            judge_port=args.judge_port,
                            det_weight=args.det_weight,
                            judge_weight=args.judge_weight,
                            judge_cache=judge_cache,
                        )
                finally:
                    stop_server(ink_srv)
                    gc.collect()
                    time.sleep(1.0)
            else:
                scored_meta = stage1
                selected = list(range(len(cand_states)))

            decision = select_niche_archive(
                scored_meta,
                cand_states,
                incumbent_indices=incumbent_indices,
                sigmas=sigmas,
                wins=wins,
                stalls=stalls,
                sigma_init=args.sigma_init,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                min_margin=args.min_margin,
                niche_floor=args.niche_floor,
            )
            archive_states = decision["archive_states"]
            sigmas = decision["sigmas"]
            wins = decision["wins"]
            stalls = decision["stalls"]
            chosen = decision["chosen_indices"]

            # Save judge audit trail for inspection
            if args.use_inkling_judge:
                with audits_path.open("a", encoding="utf-8") as af:
                    for idx in selected:
                        af.write(
                            json.dumps(
                                {
                                    "gen": gen,
                                    "cand": cand_labels[idx],
                                    "total": round(float(scored_meta[idx]["total"]), 4),
                                    "critical": round(float(scored_meta[idx]["critical"]), 3),
                                    "fidelity": round(float(scored_meta[idx]["fidelity"]), 3),
                                    "audits": scored_meta[idx].get("audits", []),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

            rec: dict[str, Any] = {
                "gen": gen,
                "n_cands": len(cand_states),
                "n_judged": len(selected),
                "chosen": {n: cand_labels[chosen[n]] for n in NICHE_NAMES},
                "improved": {n: int(decision["improved"][n]) for n in NICHE_NAMES},
                "general_total": round(float(scored_meta[chosen["general"]]["total"]), 4),
                "critical_score": round(float(scored_meta[chosen["critical"]]["critical"]), 3),
                "fidelity_score": round(float(scored_meta[chosen["fidelity"]]["fidelity"]), 3),
                "sigmas": {n: round(sigmas[n], 5) for n in NICHE_NAMES},
                "wins": dict(wins),
                "dist_gc": round(relative_state_distance(archive_states["general"], archive_states["critical"]), 4),
                "dist_gf": round(relative_state_distance(archive_states["general"], archive_states["fidelity"]), 4),
            }

            if gen % args.val_every == 0 or gen == args.generations:
                vres = evaluate_validation(f"val_g{gen}", hw_snaps=gen_hw_snaps)
                rec["val_fit"] = round(float(vres["total"]), 4)
                rec["val_det"] = round(float(vres["det"]), 4)
                rec["val_axes"] = {
                    k: round(float(vres[k]), 3) for k in ("critical", "fidelity", "clarity", "humility")
                }
                if float(vres["total"]) > best_val:
                    best_val = float(vres["total"])
                    save_adapter_dir(best_dir, archive_states["general"], adapter_config, args.init_adapter)
                    rec["new_best"] = True

            rec["hw"] = summarize_hw_snapshots(gen_hw_snaps)
            rec["sec"] = round(time.perf_counter() - t0, 1)
            write_state(gen)
            with history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            val_tag = f" | val={rec['val_fit']:.4f}" if "val_fit" in rec else ""
            star = " *BEST*" if rec.get("new_best") else ""
            print(
                f"[GEN {gen:02d}/{args.generations}] "
                f"gen={rec['chosen']['general']}({rec['general_total']:.4f}) "
                f"crit={rec['chosen']['critical']}({rec['critical_score']:.2f}) "
                f"fid={rec['chosen']['fidelity']}({rec['fidelity_score']:.2f}) "
                f"dist=({rec['dist_gc']:.3f},{rec['dist_gf']:.3f})"
                f"{val_tag}{star} ({rec['sec']:.1f}s)",
                flush=True,
            )
    finally:
        stop_all_servers()
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
