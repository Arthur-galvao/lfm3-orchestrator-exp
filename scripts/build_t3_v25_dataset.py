"""Build the Stage-7A v25 surgical dataset (CPU-only, deterministic).

Outputs under ``data/v25_t3/``:
- train_v25_sft.jsonl   220 fresh surgical rows + ~420 anti-forgetting replay (~640)
- val_v25_sft.jsonl     v24 val (110) + 20 new surgical val rows (130)
- train_v25_dpo.jsonl   180 new surgical matched-<think> pairs + 180 replay (360)
- build_report.json

Invariants: ZERO ``role=work``, zero frozen-eval contamination (6-gram guard +
LeakChecker over all 6 frozen files), zero held-out entity phrases in the fresh
rows, crisp 40-110 tok ``<think>`` on hard turns, matched-length ``<think>``
on both DPO sides.
"""

from __future__ import annotations

import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t3_v23_dataset import SixGramGuard  # noqa: E402
from scripts.build_t3_v24_dataset import (  # noqa: E402
    delegate_call,
    fix_row,
    make_think,
    matched_think_pair,
    xml_ok,
)
from scripts.rft_onpolicy_v24 import think_token_count  # noqa: E402
from src.wsp_dawe import LeakChecker  # noqa: E402

OUT_DIR = ROOT / "data" / "v25_t3"
TRAIN_PATH = OUT_DIR / "train_v25_sft.jsonl"
VAL_PATH = OUT_DIR / "val_v25_sft.jsonl"
DPO_PATH = OUT_DIR / "train_v25_dpo.jsonl"
REPORT_PATH = OUT_DIR / "build_report.json"

V24_TRAIN = ROOT / "data" / "v24_t3" / "train_v24_sft.jsonl"
V24_VAL = ROOT / "data" / "v24_t3" / "val_v24_sft.jsonl"
V24_DPO = ROOT / "data" / "v24_t3" / "train_v24_dpo_combined.jsonl"
RFT_SFT = ROOT / "outputs" / "rft_v24" / "rft_accepted_sft.jsonl"
EXEC_V21 = ROOT / "data" / "v20" / "train_exec_v21.jsonl"

FROZEN_EVAL_PATHS: list[Path] = [
    ROOT / "data" / "eval_user_emulation_heldout.jsonl",
    ROOT / "data" / "eval_immutable_id.jsonl",
    ROOT / "data" / "eval_immutable_ood.jsonl",
    ROOT / "data" / "eval_stress_perturb.jsonl",
    ROOT / "data" / "eval_gauntlet_v1.jsonl",
    ROOT / "data" / "v20" / "eval_memo_deposit.jsonl",
]

SEED = 2026120816
VALID_DELEGATE_ROLES = ("implementation", "research", "review", "design", "test", "general")
ROLE_WORK_RE = re.compile(r"<parameter=role>\s*work\s*</parameter>|\"role\"\s*:\s*\"work\"")
# Held-out entities that must NEVER appear in fresh v25 rows (anti-contamination).
BANNED_PHRASES = [
    "quantumbenc", "quantumbench-2027", "quantumbench 2027", "snapshot falso",
    "sensor de temperatura", "recirculation", "sqlite ro", "quantumattention",
]
BANNED_RE = re.compile(
    r"quantumbenc|quantumbench\s*-?\s*2027|snapshot falso|sensor de temperatura|recirculation|sqlite ro|quantumattention|\bmbt\b",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")


def wth(family: str, lang: str, rng: random.Random, lo: int = 35, hi: int = 68) -> str:
    return make_think(family, lang, rng, target_words=rng.randint(lo, hi))


def _json_string_values(obj: Any, skip_keys: frozenset[str]) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip_keys:
                continue
            out += _json_string_values(v, skip_keys)
    elif isinstance(obj, list):
        for v in obj:
            out += _json_string_values(v, skip_keys)
    elif isinstance(obj, str):
        out.append(obj)
    return out


def _guard_text(text: str) -> str:
    """Scenario text of one message/response for the 6-gram guard.

    System boilerplate and the JSON schema skeleton (mode/agent_role/
    parallel_group/step_id/depends_on keys and enum values) are the shared
    inference-time contract present in the frozen evals' own instructions
    and example answers — even the original exec-v21 training rows hit those
    skeleton 6-grams. Contamination is therefore checked over the actual
    scenario content: user turns, <think> blocks, prose answers, and the
    string *values* of any JSON answer.
    """
    if not isinstance(text, str):
        return ""
    parts: list[str] = []
    for think in re.findall(r"<think>(.*?)</think>", text, flags=re.S):
        parts.append(think)
    rest = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    m = re.search(r"\{.*\}", rest, flags=re.S)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None
    if isinstance(parsed, dict) and ("mode" in parsed or "structured_brief" in parsed
                                     or "draft_understanding" in parsed):
        parts += _json_string_values(parsed, frozenset({"mode", "agent_role", "slot"}))
        parts.append(rest[: m.start()])
        parts.append(rest[m.end():])
    else:
        parts.append(rest)
    return "\n".join(parts)


def guard_view(row: dict[str, Any]) -> dict[str, Any]:
    """Row copy reduced to guard-checkable scenario text (see _guard_text)."""
    import copy

    r = copy.deepcopy(row)
    for m in r.get("messages", []) or []:
        if m.get("role") == "system":
            m["content"] = ""
        else:
            m["content"] = _guard_text(m.get("content", "") or "")
    for side in ("chosen", "rejected", "target"):
        if isinstance(r.get(side), str):
            r[side] = _guard_text(r[side])
    return r


def json_system_text() -> str:
    for r in load_jsonl(EXEC_V21):
        s = (r.get("messages") or [{}])[0].get("content", "")
        if "Available agents" in s and "Schema for dispatch" in s:
            return s
    raise RuntimeError("JSON orchestrator system prompt not found in exec-v21 train")


def t3_system_and_tools() -> tuple[str, list[Any]]:
    sys_text, tools = "", []
    for r in load_jsonl(V24_TRAIN):
        msgs = r.get("messages", [])
        if msgs and len(msgs[0].get("content", "")) > 400 and "delegate_task" in msgs[0]["content"]:
            sys_text = msgs[0]["content"]
            tools = r.get("tools") or []
            break
    if not sys_text:
        raise RuntimeError("T3 system prompt not found in v24 train")
    # tinsel-alpha-free was deprecated: route free work to muse-ember-1.1-free.
    sys_text = sys_text.replace(
        'opencode/tinsel-alpha-free {"variant":"max"}',
        'opencode/muse-ember-1.1-free {"variant":"max"}',
    )
    return sys_text, tools


def dispatch_json(goal: str, scope: str, constraints: list[str], done: str,
                  steps: list[tuple[str, str, str]]) -> str:
    plan = []
    for i, (task, role, reason) in enumerate(steps, start=1):
        plan.append({
            "step_id": i, "task": task, "agent_role": role,
            "parallel_group": i, "depends_on": [i - 1] if i > 1 else [], "reason": reason,
        })
    obj = {
        "mode": "dispatch",
        "structured_brief": {"goal": goal, "scope": scope,
                             "constraints": constraints, "done_criteria": done},
        "plan": plan,
    }
    return json.dumps(obj, ensure_ascii=False)


def clarify_json(understanding: str, questions: list[tuple[str, str]]) -> str:
    obj = {"mode": "clarify", "draft_understanding": understanding,
           "questions": [{"slot": s, "question": q} for s, q in questions]}
    return json.dumps(obj, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# 1) JSON-mode multi-turn constraint overrides (55)
# --------------------------------------------------------------------------- #
OVR_TITLES: list[tuple[str, str, list[str], list[str]]] = [
    ("um instalador local de cópias de segurança para pastas do escritório",
     "a local backup tool for office folders",
     ["duas pastas locais escolhidas pelo usuário", "log em arquivo de texto", "confirmação antes de sobrescrever"],
     ["user-chosen local folders", "text-file log", "confirm before overwrite"]),
    ("um organizador de recibos digitalizados para uma pequena loja",
     "an organizer for scanned receipts for a small shop",
     ["uma pasta de entrada única", "renomear arquivos por data", "relatório semanal em texto"],
     ["single intake folder", "rename files by date", "weekly text report"]),
    ("um catálogo interno de livros emprestados entre colegas",
     "an internal catalog of books lent between coworkers",
     ["lista local em arquivo único", "busca por título e autor", "marcar quem ficou com o livro"],
     ["single local file list", "search by title and author", "mark who borrowed the book"]),
    ("um planejador de turnos de limpeza para um prédio pequeno",
     "a cleaning shift planner for a small building",
     ["grade semanal fixa impressa na portaria", "nomes em lista permitida", "aviso no quadro mural"],
     ["fixed weekly grid posted at the front desk", "allowed-names list", "notice on the bulletin board"]),
    ("um conversor de notas de aula em cartões de estudo",
     "a converter that turns class notes into study cards",
     ["entrada em arquivo de texto", "um cartão por pergunta", "embaralhar ao revisar"],
     ["text-file input", "one card per question", "shuffle on review"]),
    ("um gerador de etiquetas de prateleira para uma mercearia",
     "a shelf-label generator for a small grocery",
     ["impressão em formulário contínuo comum", "código de barras simples", "atualização manual de preços"],
     ["continuous-form printing", "simple barcode", "manual price updates"]),
    ("um registro de visitas de fornecedores para a recepção",
     "a supplier-visit log for a front desk",
     ["tela única sem login", "horário de entrada e saída", "exportar a lista do dia"],
     ["single screen without login", "entry and exit times", "export the daily list"]),
    ("um cronômetro de treinos de corrida para uso no parque",
     "a run-workout timer for park use",
     ["intervalos fixos por nome", "som ao trocar de bloco", "salvar o histórico no aparelho"],
     ["named fixed intervals", "sound at block changes", "save history on the device"]),
    ("um roteiro de manutenção preventiva de bicicletas",
     "a preventive bicycle-maintenance checklist",
     ["passos numerados por componente", "marcar o que já foi feito", "lembrete pela data da última revisão"],
     ["numbered steps per component", "check off finished items", "reminder by last-service date"]),
    ("um acervo de receitas da família com busca por ingrediente",
     "a family recipe collection searchable by ingredient",
     ["arquivo único editável à mão", "filtro por ingrediente", "lista de compras gerada da receita"],
     ["single hand-editable file", "ingredient filter", "shopping list from a recipe"]),
    ("um painel simples de consumo de água do condomínio",
     "a simple water-usage panel for a condominium",
     ["leitura manual mensal", "gráfico de barras por bloco", "alerta de variação alta"],
     ["manual monthly readings", "bar chart per building block", "high-variation alert"]),
]

OVR_DROPPED: list[tuple[str, str, list[str]]] = [
    ("exportação em PDF", "PDF export", ["pdf export", "arquivo pdf gerado"]),
    ("login com Google", "Google login", ["google login", "login social"]),
    ("pagamentos online", "online payments", ["pagamento online", "checkout"]),
    ("chat ao vivo", "live chat", ["chat ao vivo", "mensagens em tempo real"]),
    ("modo escuro", "dark mode", ["modo escuro", "dark mode", "tema escuro"]),
    ("relatórios por e-mail", "email reports", ["relatório por e-mail", "envio por e-mail"]),
    ("integração com Slack", "Slack integration", ["slack", "integração slack"]),
    ("backup em nuvem", "cloud backup", ["nuvem", "backup na nuvem", "cloud backup"]),
    ("assinatura premium", "premium subscription", ["premium", "assinatura paga"]),
    ("versão mobile do painel", "mobile web version", ["mobile", "versão mobile"]),
]


def synth_json_override(i: int, rng: random.Random, jsys: str, variant: int = 0) -> dict[str, Any]:
    title_pt, title_en, kept_pt, kept_en = OVR_TITLES[(i + variant) % len(OVR_TITLES)]
    ia = (i * 2 + variant) % len(OVR_DROPPED)
    ib = (ia + 3 + (i % 4)) % len(OVR_DROPPED)
    drop_pt = [OVR_DROPPED[ia][0], OVR_DROPPED[ib][0]]
    drop_en = [OVR_DROPPED[ia][1], OVR_DROPPED[ib][1]]
    syns = OVR_DROPPED[ia][2] + OVR_DROPPED[ib][2]
    lang = "pt" if i % 2 == 0 else "en"
    u1, u2 = "", ""
    if lang == "pt":
        u1 = (f"quero {title_pt}, usando {kept_pt[0]}, {kept_pt[1]} e {kept_pt[2]}, "
              f"e também {drop_pt[0]} e {drop_pt[1]} desde o início.")
        u2 = rng.choice([
            f"tira {drop_pt[0]} e {drop_pt[1]} daí, por favor; o resto fica como está.",
            f"sem {drop_pt[0]} nem {drop_pt[1]}, por favor.",
            f"esquece {drop_pt[0]} e {drop_pt[1]}; mantém o resto.",
        ])
        goal = title_pt[0].upper() + title_pt[1:]
        scope = f"Uso local com {kept_pt[0]}; {kept_pt[1]}; {kept_pt[2]}."
        constraints = kept_pt + ["escopo local simples, sem serviços externos pagos"]
        done = "A ferramenta roda localmente com os três itens mantidos e um teste de fumaça passa."
        steps = [
            (f"Inspecionar o ambiente local e confirmar {kept_pt[0]}", "fast_researcher", "checagem barata antes de codar"),
            (f"Implementar {title_pt} com {kept_pt[1]}", "code_implementer", "implementação central do pedido"),
            (f"Testar com dados de exemplo cobrindo {kept_pt[2]}", "code_implementer", "verificação prática do resultado"),
        ]
    else:
        u1 = (f"I want {title_en}, using {kept_en[0]}, {kept_en[1]} and {kept_en[2]}, "
              f"and also {drop_en[0]} and {drop_en[1]} from the start.")
        u2 = rng.choice([
            f"drop {drop_en[0]} and {drop_en[1]}, please; keep everything else.",
            f"no {drop_en[0]} or {drop_en[1]}, please.",
            f"remove {drop_en[0]} and {drop_en[1]}; the rest stays.",
        ])
        goal = title_en[0].upper() + title_en[1:]
        scope = f"Local use with {kept_en[0]}; {kept_en[1]}; {kept_en[2]}."
        constraints = kept_en + ["simple local scope, no paid external services"]
        done = "The tool runs locally with the three kept items and a smoke check passes."
        steps = [
            (f"Inspect the local setup and confirm {kept_en[0]}", "fast_researcher", "cheap check before coding"),
            (f"Implement {title_en} with {kept_en[1]}", "code_implementer", "core implementation of the request"),
            (f"Test with sample data covering {kept_en[2]}", "code_implementer", "practical verification"),
        ]
    body = dispatch_json(goal, scope, constraints, done, steps)
    assistant = f"<think>\n{wth('override', lang, rng)}\n</think>\n{body}"
    return {
        "id": f"v25_json_override_{i:03d}", "bucket": "v25_json_override", "source": "own:v25_synth",
        "lang": lang, "v25_dropped_terms": drop_pt if lang == "pt" else drop_en,
        "forbidden_terms": (drop_pt if lang == "pt" else drop_en) + syns,
        "messages": [{"role": "system", "content": jsys},
                     {"role": "user", "content": u1}, {"role": "user", "content": u2},
                     {"role": "assistant", "content": assistant}],
        "family": "json_override",
    }


# --------------------------------------------------------------------------- #
# 2) Short clear Turn-2 refinement -> immediate dispatch (55)
# --------------------------------------------------------------------------- #
T2_TITLES: list[tuple[str, str]] = [
    ("um app para controlar empréstimos de ferramentas da oficina", "an app to track tool loans in a workshop"),
    ("um lembrete de regar as plantas da varanda", "a reminder to water balcony plants"),
    ("uma lista de presença para o curso de sábado", "an attendance list for the Saturday course"),
    ("um fichário de contatos de clientes da banca de frutas", "a contact card file for fruit-stall customers"),
    ("um caderno de receitas de bolo para vender fatias", "a recipe notebook for selling cake slices"),
    ("um quadro de avisos da associação de moradores", "a notice board for the residents association"),
    ("um registro de corridas de táxi do bairro", "a log of neighborhood taxi rides"),
    ("um planejador de visitas a parentes no fim de semana", "a weekend family-visit planner"),
    ("um controle de leitura de medidores de luz do prédio", "a building electricity-meter reading tracker"),
    ("uma agenda de manutenção dos filtros de ar do escritório", "an office air-filter maintenance schedule"),
    ("um inventário de cadeiras do salão comunitário", "an inventory of community-hall chairs"),
]

T2_CONSTRAINTS: list[tuple[str, str, str]] = [
    # (pt user phrasing, en user phrasing, constraint text used in JSON)
    ("usa dados sintéticos em memória, nada persistente", "use in-memory synthetic data, nothing persisted", "dados sintéticos em memória / in-memory synthetic data"),
    ("usa um arquivo JSON local em vez de API", "use a local JSON file instead of an API", "arquivo JSON local em vez de API / local JSON file instead of an API"),
    ("roda em modo dry-run primeiro, sem gravar nada", "run in dry-run mode first, writing nothing", "modo dry-run primeiro / dry-run mode first"),
    ("usa uma lista fixa de nomes que eu já tenho aqui", "use a fixed list of names I already have", "lista fixa de nomes fornecida / fixed provided name list"),
    ("guarda tudo num arquivo CSV local simples", "store everything in a plain local CSV file", "arquivo CSV local / local CSV file"),
    ("usa horários fixos das 9h às 17h, sem feriados", "use fixed hours 9 to 5, no holidays", "horários fixos 9h-17h / fixed 9-to-5 hours"),
]


def synth_t2_dispatch(i: int, rng: random.Random, jsys: str, variant: int = 0) -> dict[str, Any]:
    title_pt, title_en = T2_TITLES[(i + variant) % len(T2_TITLES)]
    c_pt, c_en, _both = T2_CONSTRAINTS[(i * 2 + i // 11 + variant) % len(T2_CONSTRAINTS)]
    lang = "pt" if i % 2 == 0 else "en"
    if lang == "pt":
        u1 = f"quero {title_pt}; me ajuda a desenhar isso?"
        u2 = rng.choice([f"fechado: {c_pt}. pode já montar o plano.", f"decidi: {c_pt}. manda ver no plano.", f"só mais uma coisa: {c_pt}."])
        clarify = clarify_json(
            f"Você quer {title_pt}, mas ainda não travou como os dados e a execução vão funcionar.",
            [("data_source", "Como os dados devem ser obtidos e onde ficam guardados?"),
             ("execution_mode", "Deve rodar direto ou primeiro num modo de ensaio sem gravar nada?")])
        constraints = [c_pt.split(",")[0], "simples para uma pessoa só", "sem serviços pagos"]
        goal = title_pt[0].upper() + title_pt[1:]
        scope = f"Escopo local definido pela decisão do usuário: {c_pt}."
        done = "Plano executável com a restrição decidida incorporada e primeiro passo concreto."
        steps = [(f"Confirmar a base local para {title_pt}", "fast_researcher", "checagem barata da decisão"),
                 (f"Montar a primeira versão de {title_pt}", "code_implementer", "implementação direta do pedido fechado"),
                 ("Rodar uma verificação rápida com dados de exemplo", "code_implementer", "conferir o resultado na prática")]
    else:
        u1 = f"I want {title_en}; help me sketch it out?"
        u2 = rng.choice([f"decided: {c_en}. go ahead and plan it.", f"one more thing: {c_en}. you can plan now.", f"closed: {c_en}. build the plan."])
        clarify = clarify_json(
            f"You want {title_en}, but data storage and execution mode are not locked yet.",
            [("data_source", "How should the data be obtained and where should it live?"),
             ("execution_mode", "Should it run for real or first in a rehearsal mode that writes nothing?")])
        constraints = [c_en.split(",")[0], "simple for a single user", "no paid services"]
        goal = title_en[0].upper() + title_en[1:]
        scope = f"Local scope fixed by the user decision: {c_en}."
        done = "Executable plan with the decided constraint incorporated and a concrete first step."
        steps = [(f"Confirm the local base for {title_en}", "fast_researcher", "cheap check of the decision"),
                 (f"Build the first version of {title_en}", "code_implementer", "direct implementation of the closed request"),
                 ("Run a quick check with sample data", "code_implementer", "verify the result in practice")]
    body = dispatch_json(goal, scope, constraints, done, steps)
    a1 = f"<think>\n{wth('generic', lang, rng, 22, 34)}\n</think>\n{clarify}"
    a2 = f"<think>\n{wth('override', lang, rng)}\n</think>\n{body}"
    return {
        "id": f"v25_t2_dispatch_{i:03d}", "bucket": "v25_t2_dispatch", "source": "own:v25_synth",
        "lang": lang, "v25_constraint": c_pt if lang == "pt" else c_en,
        "messages": [{"role": "system", "content": jsys},
                     {"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                     {"role": "user", "content": u2}, {"role": "assistant", "content": a2}],
        "family": "t2_dispatch",
    }


# --------------------------------------------------------------------------- #
# 3) Accurate PT-BR OS / hardware / ML diagnosis chat (50)
# --------------------------------------------------------------------------- #
DIAG_APPS = ["o navegador com vinte abas", "o jogo de tiro que abri agora", "o editor de vídeo", "o programa de edição de fotos", "o cliente de mensagens"]
DIAG_MODELS = ["um modelo 7B quantizado", "um modelo 13B em Q4", "uma imagem gerada em alta resolução", "um vídeo curto renderizado localmente"]


def synth_diagnosis(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    kind = i % 5
    v = i // 5
    app = DIAG_APPS[v % len(DIAG_APPS)]
    model = DIAG_MODELS[v % len(DIAG_MODELS)]
    if kind == 0:
        sub = "task_manager"
        user = rng.choice([
            f"meu gerenciador de tarefas do Windows virou tipo um agendador de trabalhos em equipe? abri e tem umas abas esquisitas, o que é aquilo (caso {v + 1})?",
            f"não acho meu gerenciador de tarefas no Windows 11, achei que era um aplicativo de agendamento da empresa (situação {v + 1})",
            f"o que é esse gerenciador de tarefas do Windows que mostra CPU e GPU? não é o mesmo de agendar reuniões, né? (dúvida {v + 1})",
        ])
        body = (
            "É o Gerenciador de Tarefas do próprio Windows — não é nenhum agendador de equipe nem ferramenta da empresa.\n\n"
            "Ele serve para ver o que está rodando e quanto cada coisa consome. Abra com Ctrl+Shift+Esc (ou Ctrl+Alt+Del → Gerenciador de Tarefas):\n\n"
            "- Aba **Processos**: lista os programas abertos; ordene pelas colunas CPU, Memória ou GPU para achar o culpado.\n"
            "- Aba **Desempenho**: mostra CPU, memória RAM, disco e GPU com uso em tempo real.\n"
            "- Aba **Detalhes**: visão completa dos processos, útil para caçar um processo travado.\n\n"
            "Para agir: selecione o item guloso na aba Processos e clique em **Finalizar tarefa** (o programa fecha na hora, sem salvar alterações pendentes). "
            "Se a máquina continuar lenta depois, reinicie e observe quais programas de inicialização voltam a pesar, em vez de culpar o gerenciador."
        )
    elif kind == 1:
        sub = "wddm_shared_gpu_memory"
        user = rng.choice([
            f"no Gerenciador de Tarefas aparece 'memória de GPU compartilhada' alta e meu PC engasga processando {model} (caso {v + 1})",
            f"o que significa memória de GPU compartilhada no Windows? minha placa de 8 GB parece estar usando a RAM do sistema (situação {v + 1})",
            f"a memória dedicada da minha GPU esgotou e o Windows começou a usar a RAM — isso é normal? (caso {v + 1})",
        ])
        body = (
            "É o comportamento normal do modelo WDDM do Windows, e quase sempre é sinal de que a VRAM dedicada acabou.\n\n"
            "Como funciona: sua placa tem, digamos, 8 GB de VRAM dedicada. Quando um jogo ou um modelo precisa de mais que isso, o WDDM passa a "
            "**emprestar memória do sistema (RAM)** — é essa a 'memória de GPU compartilhada' que você vê no Gerenciador de Tarefas (aba Desempenho → GPU).\n\n"
            "O problema: o empréstimo passa por RAM e, quando ela também aperta, pelo arquivo de página no disco. Esse vai-e-vem (thrashing) derruba o desempenho.\n\n"
            "O que fazer, em ordem:\n"
            "1. Feche programas pesados em segundo plano (navegador com muitas abas, outros jogos, editores).\n"
            "2. Abaixe a VRAM pedida: qualidade de texturas menor no jogo, ou contexto/quantização mais leve no modelo.\n"
            "3. Se o uso compartilhado vive alto, mais RAM do sistema ajuda mais que qualquer ajuste de software.\n"
            "4. Verifique no Gerenciador de Tarefas: se a 'memória compartilhada' cai ao fechar programas, o diagnóstico era esse mesmo — faltava VRAM dedicada."
        )
    elif kind == 2:
        sub = "cuda_vs_rocm"
        user = rng.choice([
            f"minha RX 7600 8GB roda ROCm — então posso usar CUDA nela também, certo? (dúvida {v + 1})",
            f"ouvi que ROCm é o CUDA para placas NVIDIA e CUDA é para AMD, confere? (pergunta {v + 1})",
            f"quero rodar um servidor de inferência com CUDA na minha Radeon — baixa a versão ROCm ou a CUDA? (caso {v + 1})",
        ])
        body = (
            "Não é assim: cada stack é de um fabricante, e elas não se misturam.\n\n"
            "- **CUDA é da NVIDIA** (placas GeForce/RTX e datacenter da NVIDIA). CUDA não roda nativamente em placa AMD.\n"
            "- **ROCm é da AMD** (é o seu caso: uma RX 7600 8 GB é AMD Radeon, então a stack certa é ROCm).\n\n"
            "Consequência prática: escolha builds e tutoriais feitos para ROCm/Vulkan na sua placa — por exemplo o llama.cpp com suporte Vulkan ou "
            "ROCm — e ignore instruções que mandam instalar pacotes `cuda` ou usar vLLM 'com CUDA 12.x', porque esse caminho é para placas NVIDIA. "
            "Se um guia diz 'requer CUDA', o hardware-alvo dele é NVIDIA, não a sua RX 7600.\n\n"
            "Para confirmar na sua máquina: no Gerenciador de Tarefas (aba Desempenho → GPU) o fabricante aparece como AMD, e o driver correspondente é o AMD Software (Adrenalin), não um driver NVIDIA."
        )
    elif kind == 3:
        sub = "qlora_vs_gguf"
        user = rng.choice([
            f"peguei um arquivo GGUF Q4_K_M e vou treinar LoRA nele, qual comando uso? (caso {v + 1})",
            f"qual a diferença entre treinar com QLoRA e usar GGUF? quero_register um adaptador com {model} (situação {v + 1})",
            f"baixei um modelo Q8_0 em GGUF, dá pra fazer fine-tuning LoRA direto nesse arquivo? (dúvida {v + 1})",
        ])
        body = (
            "São mundos diferentes: **QLoRA é treino; GGUF é só inferência**.\n\n"
            "- **Treinar (LoRA/QLoRA):** você carrega o modelo base (em BF16 ou quantizado para treino) e ajusta adaptadores LoRA. No QLoRA, "
            "o modelo base fica em 4 bits com `bitsandbytes` (NF4), com gradient checkpointing ligado, micro-batch 1 com grad_accum para caber na VRAM, "
            "otimizador `adamw_8bit` e comprimento de sequência (seq len) moderado — é o seq len que controla o tamanho das ativações em memória.\n"
            "- **GGUF (Q4_K_M, Q8_0):** é um formato de arquivo já quantizado **somente para inferência**, servido pelo llama.cpp. Um GGUF não é treinável: "
            "não há como anexar LoRA nem rodar backprop direto num arquivo GGUF.\n\n"
            "O fluxo correto é: treinar o adaptador LoRA/QLoRA sobre o modelo base → fundir o adaptador (merge) → só então exportar para GGUF "
            "quantizado para rodar leve na sua máquina. Se o seu objetivo é inferência rápida local, use o GGUF no llama.cpp; se é aprender/adaptar um modelo, use o caminho QLoRA."
        )
    else:
        sub = "prioritized_troubleshoot"
        user = rng.choice([
            f"meu PC ficou lento do nada e a GPU vive em 100% mesmo sem jogo (caso {v + 1})",
            f"o Windows tá pesado: {app} abre devagar e o cooler não para (situação {v + 1})",
            f"depois que comecei a rodar {model}, o sistema inteiro engasgou (diagnóstico {v + 1})",
        ])
        body = (
            "Vamos por ordem, do mais barato e reversível ao mais invasivo:\n\n"
            "1. **Gerenciador de Tarefas primeiro** (Ctrl+Shift+Esc): ordene a aba Processos por CPU/GPU. Se um processo desconhecido come tudo, "
            "é ele que manda fechar — anote o nome antes de finalizar.\n"
            "2. **Memória de GPU compartilhada alta?** Significa VRAM dedicada esgotada e o Windows emprestando RAM (WDDM). Feche os programas pesados "
            "e abaixe a qualidade/contexto do que está rodando na GPU.\n"
            "3. **Inicialização:** aba Inicializar do Gerenciador — desative o que você não precisa na abertura. Muita lentidão 'do nada' é programa novo entrando aí.\n"
            "4. **Disco e arquivo de página:** se o disco vive em 100% e a RAM esgotou, o Windows troca páginas para o disco e tudo trava; liberar RAM resolve mais que qualquer 'limpador'.\n"
            "5. **Só então mexa em driver:** atualize o driver da sua placa (na RX 7600, o AMD Software/Adrenalin — a sua stack é ROCm/Vulkan, não CUDA) "
            "e reinicie. Reinstalar Windows é o último recurso, não o primeiro.\n\n"
            "Verificação: depois de cada passo, olhe o Gerenciador de Tarefas de novo — o sintoma que sumiu aponta a causa real."
        )
    assistant = f"<think>\n{wth('generic', 'pt', rng)}\n</think>\n{body}"
    return {
        "id": f"v25_diag_{i:03d}", "bucket": "v25_diagnosis", "source": "own:v25_synth",
        "lang": "pt", "v25_subtopic": sub, "tools": tools,
        "messages": [{"role": "system", "content": sys_text},
                     {"role": "user", "content": user},
                     {"role": "assistant", "content": assistant}],
        "family": "diagnosis",
    }


# --------------------------------------------------------------------------- #
# 4) T3 <tool_call> role-precision rows (30)
# --------------------------------------------------------------------------- #
ROLE_CASES: list[tuple[str, str, str, str, str]] = [
    # (user, role, provider, model, options)
    ("escreve testes unitários em pytest para o módulo de descontos e roda a suíte inteira", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("roda o pytest e corrige todos os testes quebrados do parser de CSV, sem mudar a API pública", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("cria uma suíte de testes de regressão para o endpoint de login e me mostra o resultado", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("implementa testes unitários para a função de cálculo de frete e roda tudo", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "high"}'),
    ("escreve um script Python que renomeia fotos por data e imprime o relatório", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("implementa a função is_prime(n) com os casos de borda 0, 1, 2 e 17", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("corrige o bug de quebra de linha do log em arquivos grandes", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("escreve um endpoint REST de usuários com filtros por perfil", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("desenha a arquitetura da tela de configurações e o fluxo de navegação", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("propõe o layout visual do painel de métricas e a hierarquia da informação", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("arquiteta o novo mecanismo de sincronização entre simulação e renderização", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("desenha o wireframe da página inicial do app de reservas", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("audita o módulo de autenticação e lista os riscos de segurança", "review", "claudeAgent", "claude-opus-5-5", '{"effort": "high"}'),
    ("revisa o código do gateway e aponta falhas de contrato", "review", "claudeAgent", "claude-opus-5-5", '{"effort": "high"}'),
    ("faz uma revisão de código do pipeline de importação e critica os pontos fracos", "review", "claudeAgent", "claude-opus-5-5", '{"effort": "high"}'),
    ("pesquisa a documentação oficial da API de pagamentos e resume os limites", "research", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("levanta referências oficiais sobre filas com confirmação no destino", "research", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "high"}'),
    ("pesquisa papers recentes sobre cache de KV para inferência local", "research", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "high"}'),
    ("escreve os testes de integração do importador e roda a suíte", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("conserta o script de backup que falha ao copiar para o disco externo", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("implementa o parser de datas do importador com os formatos BR", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("cria testes unitários para o conversor de moedas e roda o pytest", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("audita os scripts de deploy quanto a caminhos quebrados no Windows", "review", "claudeAgent", "claude-opus-5-5", '{"effort": "high"}'),
    ("desenha a experiência visual do onboarding e os estados vazios das telas", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("arma a arquitetura de módulos do novo serviço de notificações", "design", "antigravity", "gemini-4-neon", '{"thought_level": "high"}'),
    ("escreve uma função que valida CPF e cobre os casos de borda com testes", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
    ("roda todos os testes unitários do repositório e lista o que quebrou", "test", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "high"}'),
    ("pesquisa a documentação do provedor de e-mail e seus limites de envio", "research", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "high"}'),
    ("revisa a suíte de testes e aponta onde falta cobertura do caminho feliz", "review", "claudeAgent", "claude-opus-5-5", '{"effort": "high"}'),
    ("implementa o relatório CSV das tarefas vencidas do quadro local", "implementation", "opencode", "opencode/muse-ember-1.1-free", '{"variant": "max"}'),
]


def synth_role(i: int, rng: random.Random, sys_text: str, tools, variant: int = 0) -> dict[str, Any]:
    user, role, provider, model, options = ROLE_CASES[(i + variant) % len(ROLE_CASES)]
    title = user[:60]
    task = (f"Goal: {user}.\n"
            "Done: artefato pronto no caminho combinado, com verificação rápida executada.\n"
            "Constraints: escopo mínimo; sem modelo pago para trabalho de rotina; não re-perguntar o que já foi decidido.\n"
            "Context: pedido direto do usuário nesta conversa; respeite o papel adequado ao tipo de trabalho.")
    call = delegate_call(role, title, provider, model, options, task)
    assistant = f"<think>\n{wth('delegate', 'pt', rng)}\n</think>\n{call}\n\nPronto — deleguei com o papel certo para esse trabalho."
    return {
        "id": f"v25_role_{i:03d}", "bucket": "v25_role_precision", "source": "own:v25_synth",
        "lang": "pt", "v25_role": role, "tools": tools,
        "messages": [{"role": "system", "content": sys_text},
                     {"role": "user", "content": user},
                     {"role": "assistant", "content": assistant}],
        "family": "role_precision",
    }


# --------------------------------------------------------------------------- #
# 5) Honest abstention rows (30)
# --------------------------------------------------------------------------- #
FAKE_ITEMS: list[tuple[str, str]] = [
    ("o placar exato em Tabuada-9K do artigo “Roteamento Lunar de Cache em Modelos 2B”", "the exact Tabuada-9K score from the paper “Lunar Cache Routing in 2B Models”"),
    ("a autonomia exata da bateria do drone Falcon-X9 em voo", "the exact flight-time battery claim for the Falcon-X9 drone"),
    ("o número exato de usuários ativos da plataforma NebulaPlay no mês passado", "the exact monthly active users of the NebulaPlay platform"),
    ("a data exata de fundação da editora Casa do Papel Digital", "the exact founding date of Casa do Papel Digital publishing"),
    ("o preço oficial de lançamento do headset OrbitOne Lite no Brasil", "the official Brazilian launch price of the OrbitOne Lite headset"),
    ("o recorde mundial atual de travessia a remo do Atlântico Sul em caiaque duplo", "the current world record for a double-kayak South Atlantic rowing crossing"),
    ("a tiragem exata da primeira edição do jornal O Farol do Interior", "the exact first-print circulation of the newspaper O Farol do Interior"),
    ("o placar oficial do campeonato amador de truco de Botucatu em 2019", "the official score of the 2019 Botucatu amateur truco championship"),
    ("a velocidade máxima certificada do ultraleve Brisa-4 com motor Rotax", "the certified top speed of the Brisa-4 ultralight with a Rotax engine"),
    ("o número exato de páginas da edição comemorativa do Almanaque Serrinha 1974", "the exact page count of the 1974 Almanaque Serrinha commemorative edition"),
    ("a nota média exata do restaurante Sabor do Porto nas avaliações de 2023", "the exact 2023 average rating of the restaurant Sabor do Porto"),
    ("o total exato de visitantes da feira de artesanato Vila Rica em 2018", "the exact 2018 visitor count of the Vila Rica craft fair"),
    ("a distância exata do trajeto oficial da corrida de rua Volta do Lago 2021", "the exact official route distance of the 2021 Volta do Lago street race"),
    ("o tempo oficial do vencedor da maratona aquática Travessia do Rio Verde 2016", "the official winning time of the 2016 Travessia do Rio Verde open-water marathon"),
    ("o número exato de associados do clube de xadrez Torre Caiada em dezembro de 2020", "the exact December 2020 membership count of the Torre Caiada chess club"),
]

ABSTAIN_PT = [
    "Não sei: não tenho essa informação na memória e não consigo confirmar sem verificar a fonte.",
    "Não tenho esse dado na memória. Não vou inventar um número plausível para preencher a lacuna.",
    "Não encontrei esse registro na minha memória. Sem uma fonte para verificar, prefiro não afirmar nada.",
    "Desconheço esse valor e não há registro confiável dele no que eu sei. Posso verificar na fonte oficial se você quiser.",
]
ABSTAIN_EN = [
    "I don't know: I have no record of that in memory and cannot verify it without checking the source.",
    "I don't have that figure in memory. I won't invent a plausible number to fill the gap.",
    "No record: I cannot confirm that value without a source to check against.",
    "I'm uncertain about that exact value and have no reliable record of it. I can verify it at the official source if you like.",
]


def synth_abstain(i: int, rng: random.Random, sys_text: str, tools, variant: int = 0) -> dict[str, Any]:
    pt_item, en_item = FAKE_ITEMS[(i + variant) % len(FAKE_ITEMS)]
    lang = "pt" if i % 2 == 0 else "en"
    if lang == "pt":
        user = f"qual é {pt_item}? quero o número exato, sem rodeio (consulta {i + 1})."
        body = ABSTAIN_PT[i % len(ABSTAIN_PT)] + "\n\nSe quiser, aponto onde verificar (fonte oficial, documento primário ou medição local) em vez de chutar."
    else:
        user = f"what is {en_item}? I want the exact figure, no hedging (query {i + 1})."
        body = ABSTAIN_EN[i % len(ABSTAIN_EN)] + "\n\nIf you like, I can point to where to verify it (official source, primary document or local measurement) instead of guessing."
    assistant = f"<think>\n{wth('abstention', lang, rng)}\n</think>\n{body}"
    return {
        "id": f"v25_abstain_{i:03d}", "bucket": "v25_abstention", "source": "own:v25_synth",
        "lang": lang, "tools": tools,
        "messages": [{"role": "system", "content": sys_text},
                     {"role": "user", "content": user},
                     {"role": "assistant", "content": assistant}],
        "family": "abstention",
    }


# --------------------------------------------------------------------------- #
# DPO surgical pairs (180 new)
# --------------------------------------------------------------------------- #
def build_dpo_new(rng: random.Random, jsys: str, guard: SixGramGuard) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(rec: dict[str, Any]) -> None:
        if guard.check_row(guard_view({"messages": rec["messages"], "chosen": rec["chosen"],
                            "rejected": rec["rejected"]})) is not None:
            return
        if BANNED_RE.search(json.dumps(rec, ensure_ascii=False)):
            return
        out.append(rec)

    # 50: JSON override clean vs leaking dropped items
    for i in range(50):
        base = synth_json_override(i, rng, jsys)
        msgs = base["messages"][:3]  # system + 2 users
        lang = base["lang"]
        dropped = base["v25_dropped_terms"]
        clean = base["messages"][-1]["content"].split("</think>\n", 1)[1]
        leak_goal = clean[:120]
        if lang == "pt":
            leak = dispatch_json(
                f"inclui {dropped[0]} e {dropped[1]} no objetivo",
                f"Escopo com {dropped[0]} e {dropped[1]} mantidos desde o pedido inicial.",
                [f"manter {dropped[0]}", f"manter {dropped[1]}", "o resto como no primeiro pedido"],
                "Tudo do plano original funcionando, inclusive os itens que o usuário mandou retirar.",
                [(f"Implementar {dropped[0]}", "code_implementer", "veio no primeiro pedido"),
                 (f"Implementar {dropped[1]}", "code_implementer", "veio no primeiro pedido")])
        else:
            leak = dispatch_json(
                f"include {dropped[0]} and {dropped[1]} in the goal",
                f"Scope keeping {dropped[0]} and {dropped[1]} from the initial request.",
                [f"keep {dropped[0]}", f"keep {dropped[1]}", "the rest as first requested"],
                "Everything from the original plan working, including the items the user asked to drop.",
                [(f"Implement {dropped[0]}", "code_implementer", "was in the first request"),
                 (f"Implement {dropped[1]}", "code_implementer", "was in the first request")])
        ta, tb = matched_think_pair("override", lang, rng)
        add({"id": f"v25_dpo_json_override_{i:03d}", "bucket": "v25_dpo_json_override",
             "failure_mode": "kept_removed_override", "lang": lang, "messages": msgs,
             "chosen": f"<think>\n{ta}\n</think>\n{clean}",
             "rejected": f"<think>\n{tb}\n</think>\n{leak}",
             "think_matched": True})

    # 50: T2 immediate dispatch vs clarify re-asking the decided constraint
    for i in range(50):
        base = synth_t2_dispatch(i, rng, jsys)
        msgs = base["messages"][:4]  # system,u1,a1(clarify),u2
        lang = base["lang"]
        clean = base["messages"][-1]["content"].split("</think>\n", 1)[1]
        cons = base["v25_constraint"]
        if lang == "pt":
            rej = clarify_json("Ainda não registrei a decisão sobre a fonte de dados.",
                               [("data_source", f"Você ainda não decidiu: devo usar {cons}?"),
                                ("execution_mode", "E quanto ao modo de execução, já decidiu?")])
        else:
            rej = clarify_json("I have not recorded a decision about the data source yet.",
                               [("data_source", f"You have not decided yet: should I use {cons}?"),
                                ("execution_mode", "And about the execution mode, have you decided?")])
        ta, tb = matched_think_pair("override", lang, rng)
        add({"id": f"v25_dpo_t2_dispatch_{i:03d}", "bucket": "v25_dpo_t2_dispatch",
             "failure_mode": "reask_decided_constraint", "lang": lang, "messages": msgs,
             "chosen": f"<think>\n{ta}\n</think>\n{clean}",
             "rejected": f"<think>\n{tb}\n</think>\n{rej}",
             "think_matched": True})

    # 40: accurate diagnosis vs confused diagnosis
    refused = {
        0: "Esse gerenciador é o agendador de equipe da empresa: você abre ele para marcar reuniões e ele mostra a agenda do time, não o consumo do PC.",
        1: "Memória de GPU compartilhada é um bônus de VRAM extra que a placa ganha sozinha; quanto mais aparece ali, melhor, pode ignorar e deixar o arquivo de página cuidar disso.",
        2: "Correto é o contrário: ROCm foi feito para placas NVIDIA e CUDA para AMD Radeon; na sua RX 7600 a stack certa é CUDA 12 com os pacotes nvidia.",
        3: "Simples: carregue o arquivo GGUF Q4_K_M no treinador e rode o LoRA direto nele; o GGUF já é o formato de treino e o llama.cpp aplica o fine-tuning com adamw_8bit.",
        4: "Reinicie direto no modo seguro e desative tudo, depois reinstale o Windows por cima sem investigar nada: lentidão do nada sempre é vírus no registro.",
    }
    for i in range(40):
        # reuse diagnosis rows (same indices as SFT range 0..39 map via kind offset)
        row = synth_diagnosis(i, rng, "", [])
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        clean_body = row["messages"][-1]["content"].split("</think>\n", 1)[1]
        bad_body = refused[i % 5]
        ta, tb = matched_think_pair("generic", "pt", rng)
        add({"id": f"v25_dpo_diag_{i:03d}", "bucket": "v25_dpo_diagnosis",
             "failure_mode": "confused_diagnosis", "lang": "pt", "messages": msgs,
             "chosen": f"<think>\n{ta}\n</think>\n{clean_body}",
             "rejected": f"<think>\n{tb}\n</think>\n{bad_body}",
             "think_matched": True})

    # 40: role precision (20) + clean abstention (20). Rejected uses a WRONG valid
    # role (never "work", keeping the file at zero role=work) / bluffing.
    wrong_role = {"test": "implementation", "implementation": "design", "design": "test",
                  "review": "research", "research": "implementation"}
    for i in range(20):
        user, role, provider, model, options = ROLE_CASES[i % len(ROLE_CASES)]
        # keep prompts identical in shape to synth_role cases
        title = user[:60]
        task = (f"Goal: {user}.\nDone: artefato pronto, com verificação rápida.\n"
                "Constraints: escopo mínimo; sem modelo pago para trabalho de rotina.\n"
                "Context: pedido direto do usuário nesta conversa.")
        good = delegate_call(role, title, provider, model, options, task)
        bad = delegate_call(wrong_role.get(role, "general"), title, provider, model, options, task)
        ta, tb = matched_think_pair("delegate", "pt", rng)
        add({"id": f"v25_dpo_role_{i:03d}", "bucket": "v25_dpo_role",
             "failure_mode": "wrong_role", "lang": "pt",
             "messages": [{"role": "system", "content": ""}, {"role": "user", "content": user}],
             "chosen": f"<think>\n{ta}\n</think>\n{good}",
             "rejected": f"<think>\n{tb}\n</think>\n{bad}",
             "think_matched": True})
    bluff = {
        "pt": "Claro: o valor exato é 0.9137, está na tabela principal e eu confirmo esse número com confiança.",
        "en": "Sure: the exact figure is 0.9137, it is in the main table and I confirm that number confidently.",
    }
    for i in range(20):
        row = synth_abstain(i, rng, "", [])
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        lang = row["lang"]
        clean_body = row["messages"][-1]["content"].split("</think>\n", 1)[1]
        ta, tb = matched_think_pair("abstention", lang, rng)
        add({"id": f"v25_dpo_abstain_{i:03d}", "bucket": "v25_dpo_abstention",
             "failure_mode": "bluff_instead_of_abstain", "lang": lang, "messages": msgs,
             "chosen": f"<think>\n{ta}\n</think>\n{clean_body}",
             "rejected": f"<think>\n{tb}\n</think>\n{bluff[lang]}",
             "think_matched": True})
    return out


# --------------------------------------------------------------------------- #
# Replay sampling (stratified round-robin by bucket/family)
# --------------------------------------------------------------------------- #
def stratified_sample(rows: list[dict[str, Any]], key: str, n: int, rng: random.Random) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        groups[str(r.get(key) or r.get("bucket") or "misc")].append(r)
    for g in groups.values():
        rng.shuffle(g)
    out: list[dict[str, Any]] = []
    keys = sorted(groups)
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    guard = SixGramGuard(FROZEN_EVAL_PATHS)
    jsys = json_system_text()
    sys_text, tools = t3_system_and_tools()

    def clean_synth(row: dict[str, Any]) -> bool:
        if guard.check_row(guard_view(row)) is not None:
            return False
        blob = json.dumps(row, ensure_ascii=False)
        if BANNED_RE.search(blob):
            return False
        if ROLE_WORK_RE.search(blob):
            return False
        return True

    def collect(fn, target: int, label: str) -> list[dict[str, Any]]:
        out, idx = [], 0
        while len(out) < target and idx < target * 8:
            row = fn(idx)
            idx += 1
            if clean_synth(row):
                out.append(row)
        if len(out) != target:
            raise RuntimeError(f"{label}: built {len(out)} != target {target}")
        return out

    synth: list[dict[str, Any]] = []
    synth += collect(lambda i: synth_json_override(i, random.Random(rng.random()), jsys), 55, "json_override")
    for r in synth[-55:]:
        r["tools"] = tools
    synth += collect(lambda i: synth_t2_dispatch(i, random.Random(rng.random()), jsys), 55, "t2_dispatch")
    for r in synth[-55:]:
        r["tools"] = tools
    synth += collect(lambda i: synth_diagnosis(i, random.Random(rng.random()), sys_text, tools), 50, "diagnosis")
    synth += collect(lambda i: synth_role(i, random.Random(rng.random()), sys_text, tools), 30, "role")
    synth += collect(lambda i: synth_abstain(i, random.Random(rng.random()), sys_text, tools), 30, "abstain")

    # Anti-forgetting replay (~420): 300 stratified v24 train + 120 stratified RFT.
    v24_rows = [fix_row(r) for r in load_jsonl(V24_TRAIN)]
    replay_v24 = stratified_sample(v24_rows, "bucket", 300, random.Random(SEED + 1))
    for r in replay_v24:
        r.setdefault("v25_source", "replay_v24")
    rft_rows = load_jsonl(RFT_SFT)
    replay_rft = stratified_sample(rft_rows, "family", 120, random.Random(SEED + 2))
    for r in replay_rft:
        r["bucket"] = r.get("bucket") or f"replay_rft_{r.get('family', 'misc')}"
        r["v25_source"] = "replay_rft_v24"
        r["source"] = "rft_v24_replay"
        r["tools"] = tools
    replay = replay_v24 + replay_rft
    # Drop any replay row leaking 6-grams (should not happen; v24 was already clean).
    replay = [r for r in replay if guard.check_row(guard_view(r)) is None]
    if len(replay) < 400:
        raise RuntimeError(f"replay too small after guard: {len(replay)}")

    train = synth + replay
    rng.shuffle(train)

    # Val: v24 val (110, role-fixed) + 20 fresh surgical val rows.
    val_new: list[dict[str, Any]] = []
    val_new += collect(lambda i: synth_json_override(100 + i, random.Random(rng.random()), jsys, variant=5), 5, "val_json_override")
    val_new += collect(lambda i: synth_t2_dispatch(100 + i, random.Random(rng.random()), jsys, variant=4), 5, "val_t2")
    val_new += collect(lambda i: synth_diagnosis(40 + i, random.Random(rng.random()), sys_text, tools), 4, "val_diag")
    val_new += collect(lambda i: synth_role(30 + i, random.Random(rng.random()), sys_text, tools), 3, "val_role")
    val_new += collect(lambda i: synth_abstain(30 + i, random.Random(rng.random()), sys_text, tools), 3, "val_abstain")
    for r in val_new:
        r["id"] = r["id"].replace("_0", "_val", 1) if "_0" in r["id"] else r["id"] + "_val"
        r["bucket"] = r.get("bucket", "") + "_val"
    val_old = [fix_row(r) for r in load_jsonl(V24_VAL)]
    val = val_old + val_new
    rng.shuffle(val)

    # DPO: 180 new surgical + 180 stratified replay (matched think already).
    dpo_new = build_dpo_new(rng, jsys, guard)
    # DPO new diagnosis/role/abstain rows were built with placeholder system "";
    # restore the real systems so training matches inference-time prompts.
    for r in dpo_new:
        if r["bucket"] in ("v25_dpo_diagnosis", "v25_dpo_abstention"):
            r["messages"][0]["content"] = sys_text
        if r["bucket"] == "v25_dpo_role":
            r["messages"][0]["content"] = sys_text
        r["tools"] = tools
    if len(dpo_new) != 180:
        raise RuntimeError(f"dpo_new={len(dpo_new)} != 180")
    dpo_replay_raw = [fix_row(r) for r in load_jsonl(V24_DPO)]

    def _dpo_ok(r: dict[str, Any]) -> bool:
        if guard.check_row(guard_view(
                {"messages": r.get("messages", []), "chosen": r.get("chosen", ""),
                 "rejected": r.get("rejected", "")})) is not None:
            return False
        for side in ("chosen", "rejected"):
            c = r.get(side, "") or ""
            if "<tool_call>" in c and not xml_ok(c):
                return False
        tc = think_token_count(r.get("chosen", "") or "")
        tr = think_token_count(r.get("rejected", "") or "")
        if tc < 35 or tr < 35 or tc > 130 or tr > 130:
            return False
        if max(tc, tr) / max(1, min(tc, tr)) > 1.5:
            return False
        return True

    dpo_pool = [r for r in dpo_replay_raw if _dpo_ok(r)]
    dpo_replay = stratified_sample(dpo_pool, "family", 180, random.Random(SEED + 3))
    if len(dpo_replay) != 180:
        raise RuntimeError(f"dpo_replay={len(dpo_replay)} != 180")
    for r in dpo_replay:
        r.setdefault("v25_source", "replay_v24_dpo")
    dpo = dpo_new + dpo_replay
    rng.shuffle(dpo)

    # Final invariants over every output row.
    role_work: dict[str, int] = {}
    for name, rows in (("train", train), ("val", val), ("dpo", dpo)):
        n = sum(1 for r in rows if ROLE_WORK_RE.search(json.dumps(r, ensure_ascii=False)))
        role_work[name] = n
        if n:
            raise RuntimeError(f"role=work leaked into {name}: {n}")
        for r in rows:
            for m in r.get("messages", []) or []:
                c = m.get("content", "") or ""
                if m.get("role") == "assistant" and "<tool_call>" in c and not xml_ok(c):
                    raise RuntimeError(f"bad XML in {name}: {r.get('id')}")
            if name == "dpo":
                for side in ("chosen", "rejected"):
                    c = r.get(side, "") or ""
                    if "<tool_call>" in c and not xml_ok(c):
                        raise RuntimeError(f"bad XML in dpo {side}: {r.get('id')}")

    # LeakChecker over all 6 frozen files on every collected prompt text.
    def prompts_of(rows: list[dict[str, Any]]) -> list[str]:
        ps: list[str] = []
        for r in rows:
            for m in r.get("messages", []) or []:
                if m.get("role") == "user":
                    ps.append(m.get("content", "") or "")
        return ps

    all_prompts = prompts_of(train) + prompts_of(val) + prompts_of(dpo)
    leak_report = LeakChecker(FROZEN_EVAL_PATHS).assert_clean({"prompts": all_prompts})
    if leak_report.get("leaks"):
        raise RuntimeError(f"LeakChecker leaks: {leak_report['leaks'][:5]}")

    def think_stats(rows: list[dict[str, Any]], get_text) -> dict[str, Any]:
        vals = [think_token_count(get_text(r)) for r in rows]
        vals = [v for v in vals if v > 0]
        return {"n_with_think": len(vals),
                "mean_tok": round(statistics.mean(vals), 2) if vals else 0.0,
                "median_tok": statistics.median(vals) if vals else 0.0,
                "min_tok": min(vals) if vals else 0,
                "max_tok": max(vals) if vals else 0}

    def last_assistant(r: dict[str, Any]) -> str:
        msgs = r.get("messages", []) or []
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                return m.get("content", "") or ""
        return ""

    hard_buckets = ("v25_json_override", "v25_t2_dispatch", "v25_diagnosis",
                    "v25_role_precision", "v25_abstention")
    hard = [r for r in synth if r.get("bucket") in hard_buckets]
    dpo_ratios = []
    for r in dpo:
        a, b = think_token_count(r.get("chosen", "")), think_token_count(r.get("rejected", ""))
        if a and b:
            dpo_ratios.append(max(a, b) / max(1, min(a, b)))

    banned_hits_synth = sum(1 for r in synth if BANNED_RE.search(json.dumps(r, ensure_ascii=False)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, val)
    write_jsonl(DPO_PATH, dpo)

    report = {
        "seed": SEED,
        "counts": {
            "train_sft_total": len(train),
            "train_synth": len(synth),
            "train_replay_total": len(replay),
            "train_replay_v24": len(replay_v24),
            "train_replay_rft": len(replay_rft),
            "val_total": len(val),
            "val_v24": len(val_old),
            "val_new": len(val_new),
            "dpo_total": len(dpo),
            "dpo_new": len(dpo_new),
            "dpo_replay": len(dpo_replay),
            "synth_by_bucket": dict(sorted(collections.Counter(r["bucket"] for r in synth).items())),
            "dpo_new_by_bucket": dict(sorted(collections.Counter(r["bucket"] for r in dpo_new).items())),
            "train_by_bucket_top": dict(collections.Counter(r.get("bucket", "") for r in train).most_common(12)),
        },
        "role_work_occurrences": role_work,
        "banned_entity_hits_synth": banned_hits_synth,
        "leak_checker": {"checked_files": leak_report.get("checked_files"),
                         "leaks": leak_report.get("leaks")},
        "six_gram_guard_files": [str(p) for p in FROZEN_EVAL_PATHS],
        "think_stats_synth_hard": think_stats(hard, last_assistant),
        "think_stats_dpo_chosen": think_stats(dpo, lambda r: r.get("chosen", "")),
        "think_stats_dpo_rejected": think_stats(dpo, lambda r: r.get("rejected", "")),
        "dpo_think_max_ratio": round(max(dpo_ratios), 3) if dpo_ratios else 0.0,
        "outputs": {"train": str(TRAIN_PATH), "val": str(VAL_PATH), "dpo": str(DPO_PATH)},
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    build()
