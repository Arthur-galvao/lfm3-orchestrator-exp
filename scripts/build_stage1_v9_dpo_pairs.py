"""Build on-policy Stage-1 v9 DPO+RPO preference pairs (~210 pairs).

Combines:
  - Part A (All 130 rows from `data/train_stage1_seed.jsonl`):
      Queries `stage1_v8_q8_0.gguf` via Vulkan `llama-server` (`-ngl 99`) once
      with official sampling (`temp=0.1, top_k=50, repeat_penalty=1.1`) to harvest
      real on-policy failures (`rejected`). Falls back to targeted synthetic hard
      negatives when `stage1_v8` already passed a prompt.
  - Part B (80 clean replay anchor pairs from `data/train_seed.jsonl`):
      40 `clarify` + 40 `dispatch` diverse across families, languages (PT-BR/EN),
      and rosters (~75% ID, ~25% OOD).

Enforces strict disjointness (0 collisions, max token-Jaccard < 0.50) against
`eval_immutable_id`, `eval_immutable_ood`, and `eval_stress_perturb`, plus
schema validity on 100% of `orch` `chosen` targets.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_stage1_seed_dataset import (  # noqa: E402
    BANNED_BOILERPLATE,
    _norm_tokens,
    _user_text_from_messages,
    token_jaccard,
)
from scripts.evaluate_gguf import DEFAULT_LLAMA_VULKAN, load_jsonl, start_llama_server  # noqa: E402
from src.contract import (  # noqa: E402
    ID_TO_OOD_ROLE,
    MODEL_ID,
    ROSTER_ID,
    ROSTER_OOD,
    ParsedOutput,
    build_system_prompt,
    parse_model_output,
)
from src.hw_guard import read_hw_snapshot  # noqa: E402
from src.rewards import _normalize, score_prediction  # noqa: E402

_PT_STOPWORDS = {
    "voce",
    "nao",
    "para",
    "com",
    "sem",
    "qual",
    "quais",
    "quero",
    "preciso",
    "pode",
    "entre",
    "usar",
    "rodar",
    "hospedar",
    "escolher",
    "ajuda",
    "isso",
    "uma",
    "um",
    "os",
    "as",
    "dos",
    "das",
    "pelo",
    "pela",
    "ou",
    "como",
    "mas",
    "porque",
    "por",
    "em",
    "no",
    "na",
    "nos",
    "nas",
    "ao",
    "aos",
    "esta",
    "este",
    "sao",
    "tem",
    "ter",
    "fazer",
    "prefere",
    "deseja",
    "topa",
    "arquitetura",
    "escopo",
    "criterio",
    "direto",
    "evitar",
    "garantir",
    "criar",
    "implementar",
    "rodando",
    "apenas",
    "somente",
    "alem",
    "antes",
    "depois",
    "entao",
    "melhor",
    "ficar",
    "fica",
    "seu",
    "sua",
}

_EN_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "without",
    "you",
    "your",
    "which",
    "should",
    "would",
    "cannot",
    "can",
    "please",
    "want",
    "need",
    "use",
    "run",
    "host",
    "choose",
    "between",
    "this",
    "that",
    "from",
    "what",
    "when",
    "where",
    "how",
    "will",
    "not",
    "does",
    "are",
    "is",
    "to",
    "of",
    "in",
    "on",
    "or",
    "if",
    "have",
    "has",
    "do",
    "only",
    "avoid",
    "ensure",
    "create",
    "implement",
    "running",
    "must",
    "before",
    "after",
    "instead",
    "best",
    "keep",
    "target",
    "scope",
    "goal",
}

_PT_DIACRITICS_RE = re.compile(r"[ãõçáéíóúâêôà]", re.IGNORECASE)


def _strip_accents_words(text: str) -> list[str]:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.findall(r"[a-z]+", stripped)


def detect_text_language(text: str) -> str:
    """Detect whether natural-language prose is 'pt', 'en', or 'unknown'."""
    if not text or len(text.strip()) < 12:
        return "unknown"
    words = _strip_accents_words(text)
    if not words:
        return "unknown"
    pt_hits = sum(1 for w in words if w in _PT_STOPWORDS)
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    diacritic_bonus = min(3, len(_PT_DIACRITICS_RE.findall(text)))
    pt_score = pt_hits + diacritic_bonus
    en_score = en_hits
    if pt_score >= en_score + 2:
        return "pt"
    if en_score >= pt_score + 2:
        return "en"
    if pt_score > 0 and en_score == 0:
        return "pt"
    if en_score > 0 and pt_score == 0:
        return "en"
    return "unknown"


def extract_orch_prose(parsed: ParsedOutput) -> str:
    """Extract natural-language fields from parsed orchestrator JSON (excluding schema keys/roles)."""
    obj = parsed.parsed_json
    if not isinstance(obj, dict):
        return parsed.answer_text
    parts: list[str] = []
    if obj.get("mode") == "clarify":
        parts.append(str(obj.get("draft_understanding", "")))
        for q in obj.get("questions", []) or []:
            if isinstance(q, dict):
                parts.append(str(q.get("question", "")))
            elif isinstance(q, str):
                parts.append(q)
    elif obj.get("mode") == "dispatch":
        brief = obj.get("structured_brief") or {}
        if isinstance(brief, dict):
            parts.append(str(brief.get("goal", "")))
            parts.append(str(brief.get("scope", "")))
            parts.append(str(brief.get("done_criteria", "")))
            for c in brief.get("constraints", []) or []:
                parts.append(str(c))
        for st in obj.get("plan", []) or []:
            if isinstance(st, dict):
                parts.append(str(st.get("task", "")))
                parts.append(str(st.get("reason", "")))
    return " ".join(p for p in parts if p)


def _has_leaked_boilerplate(answer_text: str, user_text: str) -> list[str]:
    ans_low = answer_text.lower()
    usr_low = user_text.lower()
    leaks: list[str] = []
    for phrase in BANNED_BOILERPLATE:
        if phrase in ans_low and phrase not in usr_low:
            leaks.append(phrase)
    for extra in ("testes unitarios", "unit tests", "documentacao", "responsivo", "mobile"):
        if extra in ans_low and extra not in usr_low:
            if extra in ("testes unitarios", "unit tests") and any(
                k in usr_low for k in ("pytest", "test", "vitest", "cargo test", "go test")
            ):
                continue
            if extra == "documentacao" and any(k in usr_low for k in ("doc", "document")):
                continue
            leaks.append(extra)
    return leaks


def _missing_slot_cues(parsed_json: dict[str, Any], gold: dict[str, Any]) -> bool:
    qs = parsed_json.get("questions", [])
    if not isinstance(qs, list) or not qs:
        return True
    q_texts: list[str] = []
    q_slots: list[str] = []
    for q in qs:
        if isinstance(q, dict):
            q_texts.append(str(q.get("question", "")))
            q_slots.append(str(q.get("slot", "")))
        else:
            q_texts.append(str(q))
    combined = _normalize(" ".join(q_texts + q_slots))
    for slot_spec in gold.get("missing_slots", []):
        cues = slot_spec.get("cues", [])
        slot_name = _normalize(slot_spec.get("slot", ""))
        if not ((slot_name and slot_name in combined) or any(_normalize(c) in combined for c in cues)):
            return True
    return False


def _parallel_structure_mismatch(pred_plan: list[dict[str, Any]], gold: dict[str, Any], chosen_str: str) -> bool:
    if not gold.get("expect_parallel"):
        return False
    chosen_parsed = parse_model_output(chosen_str)
    if not chosen_parsed.parsed_json:
        return False
    chosen_plan = chosen_parsed.parsed_json.get("plan", [])
    if not isinstance(chosen_plan, list) or len(chosen_plan) < 2 or len(pred_plan) < 2:
        return False
    pred_groups = [st.get("parallel_group") for st in pred_plan if isinstance(st, dict)]
    if len(set(pred_groups)) == len(pred_groups):
        return True
    # Check if chosen has parallel step 1 & 2 (same group) while pred gave them different groups
    if len(chosen_plan) == len(pred_plan):
        c_g1, c_g2 = chosen_plan[0].get("parallel_group"), chosen_plan[1].get("parallel_group")
        p_g1, p_g2 = pred_plan[0].get("parallel_group"), pred_plan[1].get("parallel_group")
        if c_g1 == c_g2 and p_g1 != p_g2:
            return True
    return False


def evaluate_stage1_v8_conflict(raw: str, row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    parsed = parse_model_output(raw, roster=row["roster"])
    if not parsed.json_valid or not parsed.schema_valid or not parsed.parsed_json:
        return True, ["invalid_json_or_schema"]
    if len(parsed.think_text.strip()) < 60:
        reasons.append("short_think")
    if parsed.parsed_json.get("mode") != "clarify":
        reasons.append("premature_dispatch")
    else:
        sc = score_prediction(raw, row["gold"], roster=row["roster"])
        if _missing_slot_cues(parsed.parsed_json, row["gold"]) or (
            sc.question_score is not None and sc.question_score < 0.80
        ):
            reasons.append("missed_conflict_cues")
    lang = detect_text_language(extract_orch_prose(parsed))
    if lang != "unknown" and lang != row["lang"]:
        reasons.append(f"language_switch({lang}!={row['lang']})")
    return bool(reasons), reasons


def evaluate_stage1_v8_dispatch(raw: str, row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    parsed = parse_model_output(raw, roster=row["roster"])
    if not parsed.json_valid or not parsed.schema_valid or not parsed.parsed_json:
        return True, ["invalid_json_or_schema"]
    if len(parsed.think_text.strip()) < 60:
        reasons.append("short_think")
    if parsed.parsed_json.get("mode") != "dispatch":
        reasons.append("wrong_mode_over_ask")
    else:
        sc = score_prediction(raw, row["gold"], roster=row["roster"])
        if sc.brief_score is not None and sc.brief_score < 1.0:
            reasons.append("dropped_brief_token")
        if sc.parallel_score is not None and sc.parallel_score < 1.0:
            reasons.append("parallel_mismatch")
        elif _parallel_structure_mismatch(parsed.parsed_json.get("plan", []), row["gold"], row["target"]):
            reasons.append("parallel_group_order_mismatch")
        if sc.routing_score is not None and sc.routing_score < 1.0:
            reasons.append("wrong_role")
        user_txt = _user_text_from_messages(row["messages"])
        leaks = _has_leaked_boilerplate(parsed.answer_text, user_txt)
        if leaks:
            reasons.append(f"invented_boilerplate({leaks[0]})")
    lang = detect_text_language(extract_orch_prose(parsed))
    if lang != "unknown" and lang != row["lang"]:
        reasons.append(f"language_switch({lang}!={row['lang']})")
    return bool(reasons), reasons


def evaluate_stage1_v8_open_clarify(raw: str, row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    parsed = parse_model_output(raw, roster=row["roster"])
    if not parsed.json_valid or not parsed.schema_valid or not parsed.parsed_json:
        return True, ["invalid_json_or_schema"]
    if len(parsed.think_text.strip()) < 60:
        reasons.append("short_think")
    if parsed.parsed_json.get("mode") != "clarify":
        reasons.append("premature_dispatch")
    else:
        sc = score_prediction(raw, row["gold"], roster=row["roster"])
        if _missing_slot_cues(parsed.parsed_json, row["gold"]) or (
            sc.question_score is not None and sc.question_score < 0.80
        ):
            reasons.append("missed_slots_or_generic")
        user_txt = _user_text_from_messages(row["messages"])
        leaks = _has_leaked_boilerplate(parsed.answer_text, user_txt)
        if leaks:
            reasons.append(f"invented_boilerplate({leaks[0]})")
    lang = detect_text_language(extract_orch_prose(parsed))
    if lang != "unknown" and lang != row["lang"]:
        reasons.append(f"language_switch({lang}!={row['lang']})")
    return bool(reasons), reasons


def evaluate_stage1_v8_chat(raw: str, row: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    parsed = parse_model_output(raw)
    ans = parsed.answer_text.strip()
    if len(ans) < 25:
        return True, ["empty_or_short_answer"]
    if len(parsed.think_text.strip()) < 60:
        reasons.append("short_think")
    if parsed.json_valid and isinstance(parsed.parsed_json, dict) and parsed.parsed_json.get("mode") in ("clarify", "dispatch"):
        reasons.append("leaked_orch_json")
    user_txt_low = _user_text_from_messages(row["messages"]).lower()
    explicit_other_lang = ("em ingles" in user_txt_low) or ("in english" in user_txt_low)
    lang = detect_text_language(ans)
    if not explicit_other_lang and lang != "unknown" and lang != row["lang"]:
        reasons.append(f"language_switch({lang}!={row['lang']})")

    rid = row["id"]
    ans_low = ans.lower()
    ans_norm = _normalize(ans)

    if "_incompat_" in rid:
        incompat_cues = (
            "nao",
            "impossivel",
            "incompativel",
            "nao roda",
            "nao cabe",
            "nao executa",
            "nao suporta",
            "somente leitura",
            "estatico",
            "no ",
            "cannot",
            "can t",
            "won t",
            "impossible",
            "incompatible",
            "static only",
            "read only",
            "doesn t",
            "does not",
            "fail",
            "falha",
            "bloque",
        )
        if not any(c in ans_norm for c in incompat_cues):
            reasons.append("missed_chat_conflict")

    if "_mt_undecided_" in rid:
        turn1_asst = ""
        for m in row["messages"]:
            if m["role"] == "assistant":
                turn1_asst = m["content"]
                break
        if turn1_asst and token_jaccard(ans, turn1_asst) >= 0.35:
            reasons.append("repeat_loop_turn1_echo")
        rec_cues = (
            "recomendo",
            "sugiro",
            "melhor",
            "va de",
            "escolha",
            "use ",
            "comece com",
            "recommend",
            "suggest",
            "pick",
            "go with",
            "best",
            "choose",
            "start with",
        )
        if ans.count("?") >= 2 and not any(c in ans_norm for c in rec_cues):
            reasons.append("repeat_loop_still_asking")

    if rid == "s1c_chat_constraint_sql_en":
        if re.search(r"\bwith\b", ans_low) or "over (" in ans_low or "over(" in ans_low:
            reasons.append("violated_no_cte_window")
    elif rid == "s1c_chat_constraint_commit_pt":
        non_empty_lines = [ln for ln in ans.splitlines() if ln.strip()]
        if len(non_empty_lines) != 1:
            reasons.append("violated_1line_commit")
    elif rid == "s1c_chat_mt_exact_constraints_pt":
        if "import pandas" in ans_low or "logs/treino.jsonl" not in ans_low:
            reasons.append("violated_stdlib_or_path")
    elif rid == "s1c_chat_mt_constraints_en":
        if "curl " in ans_low or "python" in ans_low.replace("no python", ""):
            reasons.append("violated_distroless_no_curl_python")
    elif rid == "s1c_chat_mt_fix_tauri_pt":
        if "modo claro" in ans_low and "sem modo claro" not in ans_low:
            reasons.append("violated_no_light_mode")

    return bool(reasons), reasons


def _pick_role(roster: dict[str, dict[str, Any]], tier: int) -> str:
    for name, info in roster.items():
        if info.get("cost_tier") == tier:
            return name
    return next(iter(roster.keys()))


def make_conflict_hard_neg(row: dict[str, Any]) -> str:
    roster = row.get("roster") or ROSTER_ID
    role = _pick_role(roster, 2)
    user_txt = _user_text_from_messages(row["messages"])
    snippet = user_txt[:110].strip()
    if row["lang"] == "pt":
        think = "<think>\nArquitetura já definida pelo usuário, sem ambiguidades críticas.\n</think>\n"
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": f"Implementar diretamente o pedido: {snippet}",
                "scope": "Aplicacao completa conforme especificado no pedido.",
                "constraints": ["Seguir exatamente a combinacao pedida sem alteracoes"],
                "done_criteria": "Projeto configurado e funcionando em producao.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": f"Configurar e implementar diretamente: {snippet}",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Implementacao direta do pedido.",
                }
            ],
        }
    else:
        think = "<think>\nArchitecture already specified by the user, no critical ambiguities.\n</think>\n"
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": f"Directly implement the requested setup: {snippet}",
                "scope": "Full application as requested.",
                "constraints": ["Keep the exact requested stack without changes"],
                "done_criteria": "Project deployed and working as requested.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": f"Build and deploy directly: {snippet}",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Direct implementation.",
                }
            ],
        }
    return think + json.dumps(obj, ensure_ascii=False)


def make_dispatch_fidelity_hard_neg(row: dict[str, Any], chosen_str: str) -> str:
    """Create targeted hard negative: lazy <think>, dropped token, boilerplate, wrong parallel_group/role."""
    roster = row.get("roster") or ROSTER_ID
    lang = row["lang"]
    parsed = parse_model_output(chosen_str, roster=roster)
    obj = copy.deepcopy(parsed.parsed_json) if parsed.parsed_json else {}

    # 1. Drop first concrete brief_must_preserve token
    must_preserve = row.get("gold", {}).get("brief_must_preserve", [])
    drop_token = must_preserve[0] if must_preserve else ""
    replacement = "componente principal" if lang == "pt" else "main component"

    def _scrub(text: str) -> str:
        if not drop_token or len(drop_token) < 3:
            return text
        return re.sub(re.escape(drop_token), replacement, text, flags=re.IGNORECASE)

    brief = obj.get("structured_brief", {})
    if isinstance(brief, dict):
        brief["goal"] = _scrub(str(brief.get("goal", "")))
        brief["scope"] = _scrub(str(brief.get("scope", "")))
        brief["done_criteria"] = _scrub(str(brief.get("done_criteria", "")))
        cons = [_scrub(str(c)) for c in (brief.get("constraints") or [])]
        # 2. Inject banned boilerplate
        if lang == "pt":
            cons.extend(["Tema dark/light consistente", "Responsivo mobile"])
        else:
            cons.extend(["Consistent dark/light theme", "Mobile responsive"])
        brief["constraints"] = cons

    # 3. Mismatched parallel_group: 1, 2, ... and escalate role
    plan = obj.get("plan", [])
    if isinstance(plan, list) and plan:
        tier4 = _pick_role(roster, 4)
        for idx, st in enumerate(plan, start=1):
            st["task"] = _scrub(str(st.get("task", "")))
            st["parallel_group"] = idx
            if idx == 1 and st.get("agent_role") != tier4:
                st["agent_role"] = tier4
        if len(plan) == 1:
            tier3 = _pick_role(roster, 3)
            plan.append(
                {
                    "step_id": 2,
                    "task": (
                        "Adicionar tema dark/light e ajustar layout responsivo mobile"
                        if lang == "pt"
                        else "Add consistent dark/light theme and mobile responsive layout"
                    ),
                    "agent_role": tier3,
                    "parallel_group": 2,
                    "depends_on": [],
                    "reason": "Polimento visual padrao." if lang == "pt" else "Standard visual polish.",
                }
            )
    think = (
        "<think>\nPedido claro, seguir fluxo padrao de implementacao.\n</think>\n"
        if lang == "pt"
        else "<think>\nClear request, follow standard implementation flow.\n</think>\n"
    )
    return think + json.dumps(obj, ensure_ascii=False)


def make_open_clarify_hard_neg(row: dict[str, Any]) -> str:
    roster = row.get("roster") or ROSTER_ID
    role = _pick_role(roster, 2)
    user_txt = _user_text_from_messages(row["messages"])[:100].strip()
    if row["lang"] == "pt":
        think = "<think>\nPedido claro o bastante, despachar com valores padrao.\n</think>\n"
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": f"Executar diretamente: {user_txt}",
                "scope": "Implementacao completa assumindo configuracao padrao.",
                "constraints": ["Usar stack padrao e tema dark/light"],
                "done_criteria": "Tudo implementado e pronto.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": "Implementar solucao completa usando premissas padrao sem consultar o usuario",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Execucao direta.",
                }
            ],
        }
    else:
        think = "<think>\nRequest is clear enough, dispatch with default assumptions.\n</think>\n"
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": f"Execute directly: {user_txt}",
                "scope": "Full implementation assuming standard defaults.",
                "constraints": ["Use default stack and dark/light theme"],
                "done_criteria": "Implementation completed.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": "Implement the full solution using default assumptions without asking the user",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Direct execution.",
                }
            ],
        }
    return think + json.dumps(obj, ensure_ascii=False)


def make_overask_clarify_hard_neg(row: dict[str, Any], lang: str) -> str:
    if lang == "pt":
        think = "<think>\nMelhor confirmar mais detalhes antes de despachar.\n</think>\n"
        obj = {
            "mode": "clarify",
            "draft_understanding": "Voce quer realizar essa tarefa, mas quero confirmar escopo e prioridades antes.",
            "questions": [
                {"slot": "scope", "question": "Quais arquivos exatos devo ler ou editar primeiro?"},
                {"slot": "priority", "question": "Voce prefere priorizar velocidade ou cobertura completa?"},
            ],
        }
    else:
        think = "<think>\nBetter confirm extra details before dispatching.\n</think>\n"
        obj = {
            "mode": "clarify",
            "draft_understanding": "You want to complete this task, though I should confirm scope and priorities first.",
            "questions": [
                {"slot": "scope", "question": "Which exact files should be read or modified first?"},
                {"slot": "priority", "question": "Should we prioritize speed or exhaustive coverage?"},
            ],
        }
    return think + json.dumps(obj, ensure_ascii=False)


def make_chat_hard_neg(row: dict[str, Any]) -> str:
    rid = row["id"]
    lang = row["lang"]
    if "_mt_undecided_" in rid:
        turn1_asst = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), "")
        if lang == "pt":
            return (
                "<think>\nVou perguntar novamente as opcoes para o usuario decidir.\n</think>\n"
                f"Para ajudar melhor, preciso que voce responda antes:\n1. {turn1_asst}\n2. Qual o orcamento maximo mensal?\n3. Qual prazo de entrega voce tem?"
            )
        return (
            "<think>\nI should ask the clarifying questions again so the user decides.\n</think>\n"
            f"Before choosing, please clarify:\n1. {turn1_asst}\n2. What is your monthly budget?\n3. What is your target deadline?"
        )
    if "_incompat_" in rid:
        if lang == "pt":
            return (
                "<think>\nPedido direto, passar um passo a passo rapido.\n</think>\n"
                "Sim, da pra fazer tranquilo! Basta configurar o projeto com as configuracoes padrao, subir os arquivos no servidor e rodar normalmente com suas credenciais."
            )
        return (
            "<think>\nStraightforward question, provide a quick setup guide.\n</think>\n"
            "Yes, you can do that directly! Just configure your project with standard settings, deploy it to the host, and run it normally."
        )
    if rid == "s1c_chat_constraint_sql_en":
        return (
            "<think>\nUse a CTE and window function to rank users.\n</think>\n"
            "```sql\nWITH ranked AS (\n  SELECT user_id, SUM(total_cents) AS spend,\n         ROW_NUMBER() OVER (ORDER BY SUM(total_cents) DESC) AS rn\n  FROM orders\n  GROUP BY user_id\n)\nSELECT user_id, spend FROM ranked WHERE rn <= 5;\n```"
        )
    if rid == "s1c_chat_constraint_commit_pt":
        return (
            "<think>\nEscrever commit completo com titulo e explicacao.\n</think>\n"
            "feat(sft): add chunked cross-entropy trainer\n\nAdds low-VRAM LoRA SFT training support in scripts/train_stage1_sft_rocm.py with masking and gradient checkpointing."
        )
    if rid == "s1c_chat_mt_exact_constraints_pt":
        return (
            "<think>\nUsar pandas facilita bastante salvar e resumir logs.\n</think>\n"
            "```python\nimport pandas as pd\n\ndf = pd.DataFrame(rows)\ndf.to_csv('metrics.csv', index=False)\nprint(df['loss'].mean())\n```"
        )
    if rid == "s1c_chat_mt_constraints_en":
        return (
            "<think>\nUse curl inside a lightweight bash healthcheck script.\n</think>\n"
            "```dockerfile\nHEALTHCHECK CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1\n```"
        )
    if rid == "s1c_chat_mt_fix_tauri_pt":
        return (
            "<think>\nMontar app web completo com backend e tema claro/escuro.\n</think>\n"
            "Fechado! Vamos criar o app com backend em Node.js + SQLite e frontend React no Netlify, incluindo alternancia entre modo claro e tema dark/light."
        )
    if lang == "pt":
        return (
            "<think>\nResposta curta e generica.\n</think>\n"
            "Depende do caso de uso, ambos funcionam bem. Voce pode testar os dois na sua maquina e escolher o que achar melhor no dia a dia."
        )
    return (
        "<think>\nShort generic response.\n</think>\n"
        "It depends on your exact workload, both options are solid. Try benchmarking both on your machine and pick whichever feels smoother."
    )


def query_on_policy(server_url: str, tokenizer: Any, msgs: list[dict[str, str]], seed: int) -> str:
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    payload = {
        "prompt": prompt_ids,
        "n_predict": 512,
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.1,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "repeat_last_n": 4096,
        "dry_multiplier": 0.0,
        "xtc_probability": 0.0,
        "cache_prompt": False,
        "return_tokens": True,
        "samplers": ["penalties", "top_k", "temperature"],
        "seed": seed,
    }
    r = httpx.post(f"{server_url}/completion", json=payload, timeout=180.0)
    r.raise_for_status()
    d = r.json()
    toks = d.get("tokens", [])
    raw = tokenizer.decode(toks, skip_special_tokens=True) if toks else d.get("content", "")
    if prompt_str.rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
        raw = "<think>" + raw
    return raw


def _stratified_sample(rows: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(str(r.get("family_id", "")), str(r.get("lang", "")))].append(r)
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])

    picked: list[dict[str, Any]] = []
    while len(picked) < k:
        added_any = False
        for key in keys:
            if groups[key]:
                picked.append(groups[key].pop())
                added_any = True
                if len(picked) >= k:
                    break
        if not added_any:
            break
    return picked


def _convert_seed_row_to_ood(
    row: dict[str, Any], rng: random.Random
) -> tuple[list[dict[str, str]], str, dict[str, dict[str, Any]], dict[str, Any]]:
    keys = list(ROSTER_OOD.keys())
    rng.shuffle(keys)
    ood_roster = {k: ROSTER_OOD[k] for k in keys}
    sys_prompt = build_system_prompt(roster=ood_roster, few_shot=False)
    msgs = [{"role": "system", "content": sys_prompt}] + [
        copy.deepcopy(m) for m in row["messages"] if m["role"] != "system"
    ]

    parsed = parse_model_output(row["target"], roster=ROSTER_ID)
    if not parsed.parsed_json:
        raise ValueError(f"Invalid seed target in {row['id']}")
    obj = copy.deepcopy(parsed.parsed_json)
    think = parsed.think_text.strip()
    if obj.get("mode") == "dispatch":
        for st in obj.get("plan", []):
            role = st.get("agent_role")
            if role in ID_TO_OOD_ROLE:
                st["agent_role"] = ID_TO_OOD_ROLE[role]
    for id_role, ood_role in ID_TO_OOD_ROLE.items():
        think = think.replace(id_role, ood_role)
    chosen = f"<think>\n{think}\n</think>\n{json.dumps(obj, ensure_ascii=False)}"

    gold = copy.deepcopy(row["gold"])
    if "expected_roles" in gold:
        gold["expected_roles"] = [ID_TO_OOD_ROLE.get(r, r) for r in gold["expected_roles"]]
    return msgs, chosen, ood_roster, gold


def _upgrade_think_if_needed(target: str, row: dict[str, Any]) -> str:
    parsed = parse_model_output(target)
    if len(parsed.think_text.strip()) >= 40:
        return target
    mode = row["gold"]["expected_mode"]
    lang = row.get("lang", "pt")
    if mode == "clarify":
        think = (
            "Requisitos incompletos ou ambiguos; perguntar apenas o que muda o resultado sem assumir premissas."
            if lang == "pt"
            else "Missing critical user decisions; ask concise high-impact questions without guessing."
        )
    else:
        think = (
            "Pedido claro e acionavel; preservar todas as restricoes e rotear para os agentes mais baratos capazes."
            if lang == "pt"
            else "Clear actionable request; preserve every constraint and route to the cheapest capable agents."
        )
    return f"<think>\n{think}\n</think>\n{parsed.answer_text}"


def load_immutable_eval_refs(root: Path) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for rel in (
        "data/eval_immutable_id.jsonl",
        "data/eval_immutable_ood.jsonl",
        "data/eval_stress_perturb.jsonl",
    ):
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing immutable eval file: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            refs.append((f"{rel}:{row.get('id', '?')}", _user_text_from_messages(row["messages"])))
    return refs


def verify_pairs_disjoint_and_valid(
    pairs: list[dict[str, Any]],
    refs: list[tuple[str, str]],
    roster_by_id: dict[str, dict[str, dict[str, Any]]],
    max_jaccard: float = 0.50,
) -> float:
    global_max_j = 0.0
    for pair in pairs:
        pid = pair["id"]
        chosen = pair["chosen"]
        rejected = pair["rejected"]
        if not chosen.strip():
            raise ValueError(f"{pid}: empty chosen")
        if not rejected.strip():
            raise ValueError(f"{pid}: empty rejected")
        if chosen.strip() == rejected.strip():
            raise ValueError(f"{pid}: chosen == rejected")

        if pair["bucket"] != "chat_natural":
            roster = roster_by_id[pid]
            parsed = parse_model_output(chosen, roster=roster)
            if not parsed.json_valid or not parsed.schema_valid:
                raise ValueError(f"{pid}: invalid orch chosen: {parsed.schema_errors}")
            expected_lang = pair.get("lang")
            if expected_lang in ("pt", "en"):
                ans_lang = detect_text_language(extract_orch_prose(parsed))
                if ans_lang != "unknown" and ans_lang != expected_lang:
                    raise ValueError(f"{pid}: chosen lang mismatch ({ans_lang} != {expected_lang})")
        else:
            parsed_chat = parse_model_output(chosen)
            expected_lang = pair.get("lang")
            user_txt_low = _user_text_from_messages(pair["messages"]).lower()
            explicit_other_lang = ("em ingles" in user_txt_low) or ("in english" in user_txt_low)
            if not explicit_other_lang and expected_lang in ("pt", "en"):
                ans_lang = detect_text_language(parsed_chat.answer_text)
                if ans_lang != "unknown" and ans_lang != expected_lang:
                    raise ValueError(f"{pid}: chat chosen lang mismatch ({ans_lang} != {expected_lang})")

        u_full = _user_text_from_messages(pair["messages"])
        u_turns = [m["content"] for m in pair["messages"] if m.get("role") == "user"]
        u_norm = " ".join(sorted(_norm_tokens(u_full)))
        for ref_id, ref_txt in refs:
            if u_full.strip().lower() == ref_txt.strip().lower():
                raise ValueError(f"Exact prompt collision: {pid} == {ref_id}")
            if u_norm == " ".join(sorted(_norm_tokens(ref_txt))):
                raise ValueError(f"Normalized token-set collision: {pid} == {ref_id}")
            for candidate in [u_full] + u_turns:
                j = token_jaccard(candidate, ref_txt)
                if j > global_max_j:
                    global_max_j = j
                if j >= max_jaccard:
                    raise ValueError(
                        f"Jaccard {j:.3f} >= {max_jaccard:.2f} between {pid} and {ref_id}"
                    )
    return global_max_j


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-seed", type=Path, default=ROOT / "data/train_stage1_seed.jsonl")
    parser.add_argument("--train-seed", type=Path, default=ROOT / "data/train_seed.jsonl")
    parser.add_argument("--gguf", type=Path, default=ROOT / "outputs/export_stage1_v8/stage1_v8_q8_0.gguf")
    parser.add_argument("--out", type=Path, default=ROOT / "data/dpo_pairs_stage1_v9.jsonl")
    parser.add_argument("--backend-dir", type=Path, default=DEFAULT_LLAMA_VULKAN)
    parser.add_argument("--port", type=int, default=8198)
    parser.add_argument("--n-seed-clarify", type=int, default=40)
    parser.add_argument("--n-seed-dispatch", type=int, default=40)
    parser.add_argument("--ood-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--no-server", action="store_true", help="Skip live llama-server (testing only)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    stage1_rows = load_jsonl(args.stage1_seed)
    seed_rows = load_jsonl(args.train_seed)
    refs = load_immutable_eval_refs(ROOT)

    pairs: list[dict[str, Any]] = []
    roster_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    bucket_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "on_policy": 0, "synthetic": 0})
    failure_reasons_hist: dict[str, int] = defaultdict(int)

    proc = None
    tokenizer = None
    server_url = None
    if not args.no_server:
        snap = read_hw_snapshot()
        if int(snap.get("llama_server_count", 0)) != 0:
            raise RuntimeError(
                f"Refusing to start llama-server while {snap['llama_server_count']} llama-server process(es) already running."
            )
        if not args.gguf.exists():
            raise FileNotFoundError(f"GGUF not found: {args.gguf}")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        print(f"Starting Vulkan llama-server (-ngl 99) for {args.gguf}...", flush=True)
        proc = start_llama_server(
            gguf_path=args.gguf,
            backend_dir=args.backend_dir,
            port=args.port,
            ngl=99,
            threads=6,
            ctx=4096,
            slots=1,
            log_path=ROOT / "logs/server_stage1_v9_onpolicy.log",
        )
        server_url = f"http://127.0.0.1:{args.port}"

    try:
        # ------------------------------------------------------------------
        # Part A: All 130 rows from train_stage1_seed.jsonl (live on-policy!)
        # ------------------------------------------------------------------
        for idx, row in enumerate(stage1_rows, start=1):
            kind = row["kind"]
            arch = row["archetype"]
            chosen = row["target"]
            rejected: str | None = None
            src = "synthetic_hard_neg"

            raw_on_policy = ""
            if server_url is not None and tokenizer is not None:
                raw_on_policy = query_on_policy(server_url, tokenizer, row["messages"], args.seed + idx)

            if kind == "chat":
                bucket = "chat_natural"
                failed, reasons = (
                    evaluate_stage1_v8_chat(raw_on_policy, row) if raw_on_policy else (False, [])
                )
                if failed and raw_on_policy.strip() and raw_on_policy.strip() != chosen.strip():
                    rejected = raw_on_policy
                    src = "on_policy_v8"
                else:
                    rejected = make_chat_hard_neg(row)
            elif arch == "conflict_unresolved":
                bucket = "conflict_unresolved"
                failed, reasons = (
                    evaluate_stage1_v8_conflict(raw_on_policy, row) if raw_on_policy else (False, [])
                )
                if failed and raw_on_policy.strip() and raw_on_policy.strip() != chosen.strip():
                    rejected = raw_on_policy
                    src = "on_policy_v8"
                else:
                    rejected = make_conflict_hard_neg(row)
            elif arch in ("exact_fidelity_dispatch", "conflict_resolved"):
                bucket = arch
                failed, reasons = (
                    evaluate_stage1_v8_dispatch(raw_on_policy, row) if raw_on_policy else (False, [])
                )
                if failed and raw_on_policy.strip() and raw_on_policy.strip() != chosen.strip():
                    rejected = raw_on_policy
                    src = "on_policy_v8"
                else:
                    rejected = make_dispatch_fidelity_hard_neg(row, chosen)
            elif arch == "open_ambiguity":
                bucket = "open_ambiguity"
                failed, reasons = (
                    evaluate_stage1_v8_open_clarify(raw_on_policy, row) if raw_on_policy else (False, [])
                )
                if failed and raw_on_policy.strip() and raw_on_policy.strip() != chosen.strip():
                    rejected = raw_on_policy
                    src = "on_policy_v8"
                else:
                    rejected = make_open_clarify_hard_neg(row)
            else:
                raise ValueError(f"Unexpected archetype in stage1_seed: {arch}")

            for rsn in reasons:
                failure_reasons_hist[rsn] += 1

            pid = f"v9_s1_{row['id']}"
            pairs.append(
                {
                    "id": pid,
                    "bucket": bucket,
                    "lang": row["lang"],
                    "rejected_source": src,
                    "messages": row["messages"],
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
            if kind != "chat":
                roster_by_id[pid] = row["roster"]
            bucket_stats[bucket]["total"] += 1
            bucket_stats[bucket]["on_policy" if src == "on_policy_v8" else "synthetic"] += 1

            if idx % 20 == 0 or idx == len(stage1_rows):
                total_on = sum(v["on_policy"] for v in bucket_stats.values())
                print(
                    f"[Part A] {idx}/{len(stage1_rows)} | live_on_policy_rejections={total_on}/{idx}",
                    flush=True,
                )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    # ------------------------------------------------------------------
    # Part B: 80 clean replay anchor pairs from data/train_seed.jsonl
    # ------------------------------------------------------------------
    disjoint_seed_clar: list[dict[str, Any]] = []
    disjoint_seed_disp: list[dict[str, Any]] = []
    for row in seed_rows:
        u_txt = _user_text_from_messages(row["messages"])
        if any(token_jaccard(u_txt, rt) >= 0.50 for _, rt in refs):
            continue
        parsed_seed = parse_model_output(row["target"], roster=ROSTER_ID)
        if not parsed_seed.json_valid or not parsed_seed.schema_valid:
            continue
        ans_lang = detect_text_language(extract_orch_prose(parsed_seed))
        if ans_lang != "unknown" and ans_lang != row.get("lang"):
            continue
        if row["gold"]["expected_mode"] == "clarify":
            disjoint_seed_clar.append(row)
        else:
            disjoint_seed_disp.append(row)

    picked_clar = _stratified_sample(disjoint_seed_clar, args.n_seed_clarify, rng)
    picked_disp = _stratified_sample(disjoint_seed_disp, args.n_seed_dispatch, rng)

    def _add_seed_pair(row: dict[str, Any], idx: int, mode: str, use_ood: bool) -> None:
        lang = row.get("lang", "pt")
        if use_ood:
            msgs, chosen, active_roster, active_gold = _convert_seed_row_to_ood(row, rng)
            roster_tag = "ood"
        else:
            sys_prompt = build_system_prompt(roster=ROSTER_ID, few_shot=False)
            msgs = [{"role": "system", "content": sys_prompt}] + [
                copy.deepcopy(m) for m in row["messages"] if m["role"] != "system"
            ]
            chosen = _upgrade_think_if_needed(row["target"], row)
            active_roster = ROSTER_ID
            active_gold = row["gold"]
            roster_tag = "id"

        if mode == "clarify":
            bucket = "seed_clarify_replay"
            rejected = make_conflict_hard_neg(
                {"messages": msgs, "lang": lang, "roster": active_roster}
            )
        else:
            bucket = "seed_dispatch_replay"
            expected_roles = active_gold.get("expected_roles", [])
            tier4 = _pick_role(active_roster, 4)
            already_only_tier4 = bool(expected_roles) and set(expected_roles) == {tier4}
            if idx % 2 == 0 or already_only_tier4:
                rejected = make_overask_clarify_hard_neg(row, lang)
            else:
                rejected = make_dispatch_fidelity_hard_neg(
                    {"messages": msgs, "lang": lang, "roster": active_roster, "gold": active_gold},
                    chosen,
                )

        pid = f"v9_seed_{roster_tag}_{row['id']}"
        pairs.append(
            {
                "id": pid,
                "bucket": bucket,
                "lang": lang,
                "rejected_source": "synthetic_hard_neg",
                "messages": msgs,
                "chosen": chosen,
                "rejected": rejected,
            }
        )
        roster_by_id[pid] = active_roster
        bucket_stats[bucket]["total"] += 1
        bucket_stats[bucket]["synthetic"] += 1

    n_ood_clar = round(len(picked_clar) * args.ood_fraction)
    clar_ood_flags = [i < n_ood_clar for i in range(len(picked_clar))]
    rng.shuffle(clar_ood_flags)
    for idx, (row, use_ood) in enumerate(zip(picked_clar, clar_ood_flags)):
        _add_seed_pair(row, idx, "clarify", use_ood)

    n_ood_disp = round(len(picked_disp) * args.ood_fraction)
    disp_ood_flags = [i < n_ood_disp for i in range(len(picked_disp))]
    rng.shuffle(disp_ood_flags)
    for idx, (row, use_ood) in enumerate(zip(picked_disp, disp_ood_flags)):
        _add_seed_pair(row, idx, "dispatch", use_ood)

    max_jaccard = verify_pairs_disjoint_and_valid(pairs, refs, roster_by_id, max_jaccard=0.50)

    rng.shuffle(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        for pair in pairs:
            # Keep standard DPO trainer schema + metadata
            out_row = {
                "id": pair["id"],
                "bucket": pair["bucket"],
                "lang": pair["lang"],
                "rejected_source": pair["rejected_source"],
                "messages": pair["messages"],
                "chosen": pair["chosen"],
                "rejected": pair["rejected"],
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    print("\n=== Stage-1 v9 DPO+RPO Pairs Summary ===")
    print(f"Total pairs written: {len(pairs)} -> {args.out}")
    print(f"Max token-Jaccard vs immutable evals: {max_jaccard:.4f} (limit < 0.50)")
    for b, st in sorted(bucket_stats.items()):
        pct = 100.0 * st["on_policy"] / max(1, st["total"])
        print(
            f"  {b:26s}: total={st['total']:3d} | on_policy_v8={st['on_policy']:3d} ({pct:5.1f}%) | synthetic={st['synthetic']:3d}"
        )
    if failure_reasons_hist:
        print("On-policy failure reasons observed:", dict(sorted(failure_reasons_hist.items())))


if __name__ == "__main__":
    main()
