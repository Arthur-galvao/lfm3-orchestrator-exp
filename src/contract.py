"""Output contract, dynamic agent rosters (ID & OOD), system prompt, and <think>-safe parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

MODEL_ID = "LiquidAI/LFM3-1.7B"

OFFICIAL_SAMPLING = {
    "do_sample": True,
    "temperature": 0.1,
    "top_k": 50,
    "repetition_penalty": 1.1,
}

# In-distribution roster (used in train / val / eval_id)
ROSTER_ID: dict[str, dict[str, Any]] = {
    "fast_researcher": {
        "cost_tier": 1,
        "description": "Fast, cheap agent for codebase search, reading logs/docs, web lookup, inventory, and small mechanical edits.",
    },
    "code_implementer": {
        "cost_tier": 2,
        "description": "Strong coding agent for implementing clear specs, writing scripts, unit tests, benchmarks, and routine bugfixes.",
    },
    "ui_visual_specialist": {
        "cost_tier": 3,
        "description": "Visual/frontend & multimodal specialist for UI polish, CSS/animations, charts, video/audio review, and large-context design.",
    },
    "deep_architect": {
        "cost_tier": 4,
        "description": "High-reasoning advisor/architect for cross-cutting refactors, hard debugging, ML experimental design, and high-risk trade-offs.",
    },
}

# Out-of-distribution roster (NEVER seen during training; tests genuine routing reasoning)
ROSTER_OOD: dict[str, dict[str, Any]] = {
    "scout_reader": {
        "cost_tier": 1,
        "description": "Ultra-cheap read-only scout for grepping files, checking logs, reading docs, and gathering facts.",
    },
    "test_builder": {
        "cost_tier": 2,
        "description": "Reliable engineer for coding from a clear spec, writing Python/TS scripts, automated tests, and simple fixes.",
    },
    "frontend_polish": {
        "cost_tier": 3,
        "description": "Design-engineering specialist for web UI, layout, animations, visual charts, and media inspection.",
    },
    "systems_debugger": {
        "cost_tier": 4,
        "description": "Senior deep-reasoning specialist for complex root-cause debugging, architecture decisions, and ML/math experiment rigor.",
    },
}

# Mapping between canonical abstract roles and OOD roster names (for deterministic OOD eval)
ID_TO_OOD_ROLE = {
    "fast_researcher": "scout_reader",
    "code_implementer": "test_builder",
    "ui_visual_specialist": "frontend_polish",
    "deep_architect": "systems_debugger",
}


def format_roster_text(roster: dict[str, dict[str, Any]]) -> str:
    lines = []
    for name, info in roster.items():
        lines.append(f"- `{name}` (cost_tier={info['cost_tier']}): {info['description']}")
    return "\n".join(lines)


def build_system_prompt(roster: dict[str, dict[str, Any]] | None = None, few_shot: bool = False) -> str:
    active_roster = roster or ROSTER_ID
    roster_block = format_roster_text(active_roster)
    prompt = (
        "You are a local AI orchestrator and idea-refinement assistant (daily driver). "
        "Reply in the user's language (PT-BR or EN) inside JSON fields.\n"
        "Your job is NOT to do the heavy execution yourself. Your job is to:\n"
        "1. Decide `mode`: `\"clarify\"` ONLY when critical ambiguity blocks a good result, "
        "or `\"dispatch\"` when the request is clear enough to act (even if short!).\n"
        "2. If `clarify`: summarize what you understood in `draft_understanding` (without inventing decisions) "
        "and ask 1 to 3 sharp, high-impact questions in `questions` (`[{\"slot\": \"...\", \"question\": \"...\"}]`).\n"
        "3. If `dispatch`: structure the user's request cleanly in `structured_brief` "
        "(`goal`, `scope`, `constraints`, `done_criteria`) preserving original intent, "
        "and create a `plan` of subtasks assigning each step to the cheapest capable agent in the roster below.\n"
        "   - Use the SAME `parallel_group` integer for independent steps that can run in parallel.\n"
        "   - Use `depends_on` (list of `step_id`s) for sequential dependencies.\n\n"
        f"Available agents (use ONLY these exact `agent_role` names):\n{roster_block}\n\n"
        "Output ONLY a single valid JSON object after your thinking block. No markdown prose outside JSON.\n"
        "Schema for clarify:\n"
        '{"mode": "clarify", "draft_understanding": "...", "questions": [{"slot": "...", "question": "..."}]}\n'
        "Schema for dispatch:\n"
        '{"mode": "dispatch", "structured_brief": {"goal": "...", "scope": "...", "constraints": ["..."], "done_criteria": "..."}, '
        '"plan": [{"step_id": 1, "task": "...", "agent_role": "...", "parallel_group": 1, "depends_on": [], "reason": "..."}]}'
    )
    if few_shot:
        role_names = list(active_roster.keys())
        r_fast = role_names[0]
        r_code = role_names[1] if len(role_names) > 1 else role_names[0]
        prompt += (
            "\n\n--- Example 1 (Ambiguous -> clarify) ---\n"
            "User: quero treinar um modelo pequeno pra ajudar no meu repo mas n sei se uso lora ou rag\n"
            "Assistant:\n"
            '{"mode": "clarify", "draft_understanding": "Voce quer adaptar um modelo pequeno para ajudar no seu repositorio, em duvida entre LoRA e RAG.", '
            '"questions": ['
            '{"slot": "objective", "question": "O foco e responder perguntas sobre o codigo atual (conhecimento dinamico) ou ensinar um estilo/formato especifico de tarefa?"}, '
            '{"slot": "hardware_budget", "question": "Qual GPU/VRAM voce tem disponivel para treino e inferencia?"}'
            "]}\n"
            "--- Example 2 (Short & Clear -> dispatch) ---\n"
            "User: acha todos os arquivos que chamam `parse_config` em src/ e adiciona um teste unitario pro caso de JSON invalido\n"
            "Assistant:\n"
            '{"mode": "dispatch", "structured_brief": {"goal": "Mapear chamadores de parse_config em src/ e cobrir JSON invalido com teste unitario.", '
            '"scope": "Diretorio src/ e suite de testes.", "constraints": ["Nao alterar comportamento para JSON valido"], '
            '"done_criteria": "Lista de chamadores encontrada e novo teste unitario passando."}, '
            '"plan": ['
            f'{{"step_id": 1, "task": "Buscar todas as referencias a parse_config em src/", "agent_role": "{r_fast}", "parallel_group": 1, "depends_on": [], "reason": "Busca rapida de leitura."}}, '
            f'{{"step_id": 2, "task": "Implementar e rodar teste unitario para JSON invalido em parse_config", "agent_role": "{r_code}", "parallel_group": 2, "depends_on": [1], "reason": "Implementacao clara de teste."}}'
            "]}"
        )
    return prompt


@dataclass
class ParsedOutput:
    raw_text: str
    think_text: str
    answer_text: str
    parsed_json: dict[str, Any] | None
    json_valid: bool
    schema_valid: bool
    schema_errors: list[str]


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def split_think_and_answer(raw_text: str) -> tuple[str, str]:
    """Extract <think>...</think> separately so CoT is never parsed as the final JSON answer."""
    if not raw_text:
        return "", ""
    m = _THINK_RE.search(raw_text)
    if m:
        think_text = m.group(1).strip()
        answer_text = raw_text[m.end() :].strip()
        return think_text, answer_text
    # Handle truncated <think> without closing tag: answer is empty (prevent CoT-as-answer bug)
    if "<think>" in raw_text.lower() and "</think>" not in raw_text.lower():
        idx = raw_text.lower().index("<think>")
        return raw_text[idx + 7 :].strip(), ""
    return "", raw_text.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    # 1. Try direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 2. Try fenced JSON block
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # 3. Try outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def validate_contract(obj: dict[str, Any], valid_roles: set[str]) -> list[str]:
    errors: list[str] = []
    mode = obj.get("mode")
    if mode not in ("clarify", "dispatch"):
        errors.append(f"invalid mode: {mode!r}")
        return errors

    if mode == "clarify":
        du = obj.get("draft_understanding")
        if not isinstance(du, str) or len(du.strip()) < 10:
            errors.append("missing or too-short draft_understanding")
        qs = obj.get("questions")
        if not isinstance(qs, list) or not (1 <= len(qs) <= 3):
            errors.append("questions must be a list of 1..3 items")
        else:
            for idx, q in enumerate(qs):
                if isinstance(q, dict):
                    qtext = q.get("question", "")
                    if not isinstance(qtext, str) or len(qtext.strip()) < 6:
                        errors.append(f"question[{idx}] empty/short")
                elif isinstance(q, str):
                    if len(q.strip()) < 6:
                        errors.append(f"question[{idx}] empty/short")
                else:
                    errors.append(f"question[{idx}] invalid type")
    else:
        brief = obj.get("structured_brief")
        if not isinstance(brief, dict):
            errors.append("missing structured_brief dict")
        else:
            for req_key in ("goal", "scope", "done_criteria"):
                val = brief.get(req_key)
                if not isinstance(val, str) or len(val.strip()) < 5:
                    errors.append(f"structured_brief.{req_key} missing/short")
            cons = brief.get("constraints")
            if cons is not None and not isinstance(cons, list):
                errors.append("structured_brief.constraints must be list")

        plan = obj.get("plan")
        if not isinstance(plan, list) or len(plan) == 0:
            errors.append("plan must be a non-empty list")
        else:
            for idx, step in enumerate(plan):
                if not isinstance(step, dict):
                    errors.append(f"plan[{idx}] not dict")
                    continue
                if not isinstance(step.get("task"), str) or len(step["task"].strip()) < 5:
                    errors.append(f"plan[{idx}].task missing/short")
                role = step.get("agent_role")
                if not isinstance(role, str) or role not in valid_roles:
                    errors.append(f"plan[{idx}].agent_role invalid: {role!r}")
                if not isinstance(step.get("parallel_group"), int):
                    errors.append(f"plan[{idx}].parallel_group must be int")
                deps = step.get("depends_on", [])
                if not isinstance(deps, list):
                    errors.append(f"plan[{idx}].depends_on must be list")
    return errors


def parse_model_output(raw_text: str, roster: dict[str, dict[str, Any]] | None = None) -> ParsedOutput:
    valid_roles = set((roster or ROSTER_ID).keys())
    think_text, answer_text = split_think_and_answer(raw_text)
    obj = extract_json_object(answer_text)
    if obj is None:
        return ParsedOutput(
            raw_text=raw_text,
            think_text=think_text,
            answer_text=answer_text,
            parsed_json=None,
            json_valid=False,
            schema_valid=False,
            schema_errors=["no valid JSON object found after </think>"],
        )
    errors = validate_contract(obj, valid_roles)
    return ParsedOutput(
        raw_text=raw_text,
        think_text=think_text,
        answer_text=answer_text,
        parsed_json=obj,
        json_valid=True,
        schema_valid=(len(errors) == 0),
        schema_errors=errors,
    )
