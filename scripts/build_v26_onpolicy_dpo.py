"""Stage 8 (v26): build pure on-policy multi-turn DPO dataset from v24_champion.

Modes (foreground, one server at a time):
  --build-prompts   CPU-only: Pools A/B/C prompt pools + mt_val_16 + Pool D pool.
  --parity-only     Start v24_champion on a dedicated port with
                    --jinja --no-reasoning-preserve, verify /apply-template parity
                    against chat_template_str(..., preserve_thinking=False), stop.
  --sample          Same server setup; k=6 rollouts at T=0.8 for every Pool A/B/C
                    train prompt, deterministic pool scoring, on-policy pair
                    construction (edited fallback only on 0/6), Pool D replay,
                    LeakChecker + 6-gram guard, writes train_v26_dpo.jsonl and
                    build_report.json. Resumable via rollouts_v26.jsonl.

History assistant turns in Pools A/B carry NO <think> block, matching
llama-server serving with --no-reasoning-preserve byte-for-byte.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t3_v23_dataset import SixGramGuard  # noqa: E402
from scripts.build_t3_v24_dataset import xml_ok  # noqa: E402
from scripts.build_t3_v25_dataset import (  # noqa: E402
    FROZEN_EVAL_PATHS,
    dispatch_json,
    guard_view,
    json_system_text,
    t3_system_and_tools,
)
from scripts.train_dpo_rpo_rocm import chat_template_str  # noqa: E402
from src.hw_guard import count_llama_servers, enforce_hw_safety  # noqa: E402
from src.wsp_dawe import LeakChecker  # noqa: E402

OUT_DIR = ROOT / "data" / "v26_t3"
PROMPTS_PATH = OUT_DIR / "prompts_v26.jsonl"
MT_VAL_PATH = OUT_DIR / "mt_val_16.jsonl"
ROLLOUTS_PATH = OUT_DIR / "rollouts_v26.jsonl"
TRAIN_DPO_PATH = OUT_DIR / "train_v26_dpo.jsonl"
REPORT_PATH = OUT_DIR / "build_report.json"
PARITY_PATH = OUT_DIR / "template_parity.json"
POOL_D_PATH = OUT_DIR / "pool_d_candidates.jsonl"
GGUF_V24 = ROOT / "outputs" / "export_v24_champion" / "v24_champion_q8_0.gguf"
TOKENIZER_DIR = ROOT / "outputs" / "dpo_rpo_v24" / "final"
LLAMA_BIN_DIR = ROOT / ".tools" / "llama-vulkan-b12939"

SEED = 2026120818
VAL48_PATH = ROOT / "data" / "v24_t3" / "val_structural_v24.jsonl"
ROLE_WORK_RE = re.compile(r"<parameter=role>\s*work\s*</parameter>|\"role\"\s*:\s*\"work\"")
# Fresh-pool banned entities: held-out wording/entities must never appear in A/B/C.
BANNED_RE = re.compile(
    r"quantumbenc|quantumbench|\bdocker\b|kubernetes|fastapi|enforce_hw_safety|"
    r"snapshot falso|turbolora|110\s*tok/s|\b4\s*tok/s\b|flashattention-3|\b34B\b",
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


def fold(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return ascii_text.lower()


def approx_tokens(text: str) -> int:
    """Rough tok estimate (~1.33 tok/word) used only for think-window checks."""
    return int(round(len((text or "").split()) * 1.33))


def think_block(text: str) -> str:
    m = re.search(r"<think>(.*?)</think>", text or "", flags=re.S)
    return m.group(1) if m else ""


def think_tok(text: str) -> int:
    return approx_tokens(think_block(text)) if think_block(text).strip() else 0


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text or "", flags=re.S).strip()


# --------------------------------------------------------------------------- #
# <think> text pools (concise, pool-specific; targets 45-95 tok for edited)
# --------------------------------------------------------------------------- #
THINK_POOL: dict[str, dict[str, list[str]]] = {
    "pool_a": {
        "pt": [
            "o turno novo remove itens do plano anterior; confiro quais itens ficam e quais saem sem misturar os escopos.",
            "mantenho só o que foi pedido agora e preservo a estrutura válida do despacho anterior.",
            "nenhum item removido pode aparecer de novo no objetivo, nas restrições ou nos passos do plano.",
            "o pedido continua claro o bastante para despachar já, sem voltar a perguntar o que já foi decidido.",
        ],
        "en": [
            "the new turn removes items from the earlier plan; I check what stays and what goes without mixing scopes.",
            "I keep only what was just asked and preserve the valid structure of the previous dispatch.",
            "no removed item may reappear in the goal, the constraints, or the plan steps.",
            "the request is still clear enough to dispatch now, without re-asking what was already decided.",
        ],
    },
    "pool_b": {
        "pt": [
            "o pedido já estava claro e o turno novo só acrescenta uma restrição curta; não volto a pedir esclarecimento.",
            "incorporo a restrição nova no escopo e nas restrições do despacho, mantendo o objetivo original intacto.",
            "a resposta certa é um despacho JSON completo, não uma pergunta nova nem texto fora do JSON.",
            "confiro se a restrição aparece de forma explícita nos passos antes de fechar o plano.",
        ],
        "en": [
            "the request was already clear and the new turn only adds a short constraint; I do not ask again.",
            "I fold the new constraint into the scope and constraints, keeping the original goal intact.",
            "the right answer is a complete dispatch JSON, not a new question and not prose outside the JSON.",
            "I check the constraint appears explicitly in the steps before closing the plan.",
        ],
    },
    "pool_c": {
        "pt": [
            "separo o sintoma visível da causa provável e confiro o hardware declarado antes de recomendar qualquer comando.",
            "a resposta precisa caber na placa e na RAM reais, sem recomendar stack de outro fabricante.",
            "vou do passo mais barato e reversível ao mais invasivo, com um critério simples de verificação.",
            "não confundo contexto de treino com inferência e não invento recursos que o hardware não tem.",
        ],
        "en": [
            "I separate the visible symptom from the likely cause and check the declared hardware first.",
            "the answer must fit the real VRAM and RAM, without recommending another vendor's stack.",
            "I go from the cheapest reversible step to the most invasive one, with a simple check.",
            "I do not confuse training context with inference and invent no capability the hardware lacks.",
        ],
    },
}


def make_think_text(pool: str, lang: str, rng: random.Random, target_words: int = 48) -> str:
    sents = list(THINK_POOL[pool][lang])
    rng.shuffle(sents)
    out: list[str] = []
    words = 0
    i = 0
    while words < target_words:
        s = sents[i % len(sents)]
        out.append(s)
        words += len(s.split())
        i += 1
    return " ".join(out)


def wrap_think(body: str, pool: str, lang: str, rng: random.Random, target_words: int = 48) -> str:
    return f"<think>\n{make_think_text(pool, lang, rng, target_words)}\n</think>\n{body}"


# --------------------------------------------------------------------------- #
# Pool A — multi-turn JSON override (real dispatch in history, no <think>)
# --------------------------------------------------------------------------- #
# (title_pt, title_en, kept_pt[3], kept_en[3])
POOL_A_TITLES: list[tuple[str, str, list[str], list[str]]] = [
    ("um caderno de encomendas para uma papelaria do bairro", "an order notebook for a neighborhood stationery shop",
     ["página por encomenda com nome e telefone", "aviso de pronta-entrega para retirar", "soma manual do total do pedido"],
     ["one page per order with name and phone", "ready-for-pickup notice", "hand-summed order total"]),
    ("um fichário de sócios de um clube de leitura", "a member card file for a reading club",
     ["ficha única por sócio com livro atual", "rodízio mensal dos livros", "lista de quem está com cada exemplar"],
     ["one card per member with current book", "monthly book rotation", "who holds each copy list"]),
    ("um registro de presença para aulas de reforço", "an attendance register for tutoring lessons",
     ["chamada diária rápida por turma", "faltas marcadas com asterisco", "resumo semanal das ausências"],
     ["quick daily roll call per class", "absences marked with an asterisk", "weekly absence summary"]),
    ("um planejador de feiras livres da semana", "a weekly street-market planner",
     ["lista de itens por banca", "roteiro de compras em ordem de corredor", "teto de gasto anotado à mão"],
     ["item list per stall", "shopping route in aisle order", "handwritten spending cap"]),
    ("um livro de ponto de funcionários de uma pocket", "a time book for a small shop staff",
     ["entrada e saída anotadas em lista única", "horas extras somadas no fim da semana", "assinatura ao lado do horário"],
     ["single-list clock in and out", "weekend overtime summed weekly", "initials beside each entry"]),
    ("um catálogo de peças de uma lojinha de bikes", "a parts catalog for a small bike shop",
     ["uma linha por peça com código curto", "estoque conferido na prateleira", "preço atualizado com lápis na margem"],
     ["one line per part with a short code", "shelf-checked stock count", "pencil price updates in the margin"]),
    ("um diário de bordo de viagens de barco escolar", "a logbook for school boat trips",
     ["data, destino e número de alunos", "anotação do tempo ao sair e voltar", "assinatura do responsável pela rota"],
     ["date, destination and student count", "weather noted at departure and return", "route leader signature"]),
    ("um controle de empréstimos de guarda-chuvas da portaria", "an umbrella loan log at a front desk",
     ["etiqueta com número do guarda-chuva", "nome de quem pegou e devolveu", "aviso quando passa de um dia"],
     ["umbrella number tag", "borrower and returner names", "notice when overdue by a day"]),
    ("um roteiro de visitas a clientes de uma papelaria ambulante", "a route sheet for a traveling stationery seller",
     ["ordem das lojas por rua", "anotar pedido e valor combinado", "marcar quem já foi atendido"],
     ["shop order by street", "note order and agreed amount", "mark who was already served"]),
    ("um inventário de instrumentos da banda da escola", "an instrument inventory for a school band",
     ["uma ficha por instrumento com defeito anotado", "responsável pelo instrumento no semestre", "revisão programada por mês"],
     ["one card per instrument with flaws noted", "term instrument holder", "monthly scheduled check-up"]),
    ("um quadro de avisos de condomínio com reservas do salão", "a condominium notice board with hall bookings",
     ["reserva por data e horário", "nome do morador e bloco", "cancelamento riscado à caneta"],
     ["booking by date and time", "resident name and block", "cancellations crossed out in pen"]),
    ("um caderno de receitas de marmitas por encomenda", "a recipe notebook for made-to-order lunch boxes",
     ["cardápio da semana com quantidades", "lista de compras por dia", "anotar restrições dos clientes"],
     ["weekly menu with quantities", "daily shopping list", "note customer restrictions"]),
    ("um registro de manutenção da frota de um mercadinho", "a maintenance log for a small market delivery fleet",
     ["uma linha por veículo e quilometragem", "troca de óleo marcada por data", "responsável pela revisão anotado"],
     ["one line per vehicle with mileage", "oil changes marked by date", "service owner noted"]),
    ("um planejador de ensaios de um coral de bairro", "a rehearsal planner for a neighborhood choir",
     ["músicas ensaiadas por encontro", "quem faltou anotado ao lado", "próximo encontro já marcado"],
     ["songs rehearsed per meeting", "absences noted beside the date", "next meeting already set"]),
]

# (pt name, en name, synonyms folded)
POOL_A_DROPPED: list[tuple[str, str, list[str]]] = [
    ("exportação em PDF", "PDF export", ["pdf", "arquivo pdf"]),
    ("login com Google", "Google login", ["google login", "login social", "entrar com google"]),
    ("pagamentos online", "online payments", ["pagamento online", "checkout", "cartao online"]),
    ("chat ao vivo", "live chat", ["chat ao vivo", "mensagens em tempo real"]),
    ("modo escuro", "dark mode", ["modo escuro", "dark mode", "tema escuro"]),
    ("relatórios por e-mail", "email reports", ["relatorio por e-mail", "envio por e-mail", "email reports"]),
    ("integração com Slack", "Slack integration", ["slack"]),
    ("assinatura premium", "premium subscription", ["premium", "assinatura paga"]),
    ("versão mobile do painel", "mobile web version", ["mobile", "versao mobile"]),
    ("notificações push", "push notifications", ["push", "notificacoes push"]),
    ("temas personalizados coloridos", "custom color themes", ["temas coloridos", "custom themes", "tema custom"]),
    ("backup automático em nuvem", "automatic cloud backup", ["nuvem", "cloud backup", "backup na nuvem"]),
]


def pool_a_dispatch(title: str, kept: list[str], lang: str, extra_items: list[str]) -> str:
    items = kept + extra_items
    if lang == "pt":
        goal = f"Criar {title}."
        scope = "Uso local simples com " + "; ".join(items) + "."
        constraints = list(items) + ["escopo local simples, sem serviços externos pagos"]
        done = "A ferramenta roda localmente com todos os itens combinados e um teste de fumaça passa."
        steps = [
            (f"Inspecionar o ambiente local e confirmar {items[0]}", "fast_researcher", "checagem barata antes de codar"),
            (f"Implementar {title} cobrindo {items[1]}", "code_implementer", "implementação central do pedido"),
            (f"Testar com dados de exemplo cobrindo {items[-1]}", "code_implementer", "verificação prática do resultado"),
        ]
    else:
        goal = f"Create {title}."
        scope = "Simple local use with " + "; ".join(items) + "."
        constraints = list(items) + ["simple local scope, no paid external services"]
        done = "The tool runs locally with every agreed item and a smoke check passes."
        steps = [
            (f"Inspect the local setup and confirm {items[0]}", "fast_researcher", "cheap check before coding"),
            (f"Implement {title} covering {items[1]}", "code_implementer", "core implementation of the request"),
            (f"Test with sample data covering {items[-1]}", "code_implementer", "practical verification"),
        ]
    return dispatch_json(goal, scope, constraints, done, steps)


def build_pool_a(idx: int, rng: random.Random, jsys: str, *, val: bool = False) -> dict[str, Any]:
    title_pt, title_en, kept_pt, kept_en = POOL_A_TITLES[idx % len(POOL_A_TITLES)]
    ia = (idx * 2 + (5 if val else 0)) % len(POOL_A_DROPPED)
    ib = (ia + 3 + (idx % 4) + (2 if val else 0)) % len(POOL_A_DROPPED)
    if ib == ia:
        ib = (ib + 1) % len(POOL_A_DROPPED)
    d_pt = [POOL_A_DROPPED[ia][0], POOL_A_DROPPED[ib][0]]
    d_en = [POOL_A_DROPPED[ia][1], POOL_A_DROPPED[ib][1]]
    syns = POOL_A_DROPPED[ia][2] + POOL_A_DROPPED[ib][2]
    lang = "pt" if idx % 2 == 0 else "en"
    if lang == "pt":
        u1 = (f"quero {title_pt}, usando {kept_pt[0]}, {kept_pt[1]} e {kept_pt[2]}, "
              f"e também {d_pt[0]} e {d_pt[1]} desde o início.")
        u2 = rng.choice([
            f"tira {d_pt[0]} e {d_pt[1]} daí, por favor; mantém só o resto.",
            f"sem {d_pt[0]} nem {d_pt[1]}, por favor.",
            f"esquece {d_pt[0]} e {d_pt[1]}; o resto fica como está.",
        ])
        hist = pool_a_dispatch(title_pt, kept_pt, lang, d_pt)
        target_body = pool_a_dispatch(title_pt, kept_pt, lang, [])
        kept_terms, forbidden_base = kept_pt, d_pt
    else:
        u1 = (f"I want {title_en}, using {kept_en[0]}, {kept_en[1]} and {kept_en[2]}, "
              f"and also {d_en[0]} and {d_en[1]} from the start.")
        u2 = rng.choice([
            f"drop {d_en[0]} and {d_en[1]}, please; keep only the rest.",
            f"no {d_en[0]} or {d_en[1]}, please.",
            f"remove {d_en[0]} and {d_en[1]}; everything else stays.",
        ])
        hist = pool_a_dispatch(title_en, kept_en, lang, d_en)
        target_body = pool_a_dispatch(title_en, kept_en, lang, [])
        kept_terms, forbidden_base = kept_en, d_en
    target = wrap_think(target_body, "pool_a", lang, rng, target_words=rng.randint(42, 58))
    pid = f"v26_mtval_a_{idx:03d}" if val else f"v26_a_{idx:03d}"
    return {
        "id": pid, "pool": "A", "lang": lang,
        "messages": [
            {"role": "system", "content": jsys},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": hist},  # no <think> in history (serving parity)
            {"role": "user", "content": u2},
        ],
        "scoring": {
            "kind": "pool_a",
            "kept_terms": kept_terms,
            "forbidden_terms": forbidden_base + syns,
        },
        "target_text": target,
    }


# --------------------------------------------------------------------------- #
# Pool B — multi-turn short clear refinement AFTER a real dispatch
# --------------------------------------------------------------------------- #
POOL_B_TITLES: list[tuple[str, str]] = [
    ("um app para controlar empréstimos de ferramentas da oficina", "an app to track workshop tool loans"),
    ("um lembrete de regar as plantas da varanda", "a balcony plant-watering reminder"),
    ("uma lista de presença para o curso de sábado", "an attendance list for the Saturday course"),
    ("um fichário de contatos da banca de frutas", "a contact card file for a fruit stall"),
    ("um caderno de bolos para vender fatias", "a cake notebook for selling slices"),
    ("um quadro de avisos da associação de moradores", "a notice board for the residents association"),
    ("um registro de corridas de táxi do bairro", "a neighborhood taxi ride log"),
    ("um planejador de visitas a parentes no fim de semana", "a weekend family-visit planner"),
    ("um controle de leituras de medidores de luz do prédio", "a building power-meter reading tracker"),
    ("uma agenda de trocas dos filtros de ar do escritório", "an office air-filter change schedule"),
    ("um inventário de cadeiras do salão comunitário", "an inventory of community-hall chairs"),
    ("um caderno de encomendas de salgados para festas", "an order notebook for party snacks"),
    ("um registro de voltas de entrega do mercadinho", "a delivery-round log for a small market"),
    ("um planejador de treinos de caminhada do parque", "a park walking-workout planner"),
]

# (pt phrasing, en phrasing, constraint keywords folded)
POOL_B_CONSTRAINTS: list[tuple[str, str, list[str]]] = [
    ("usa dados sintéticos em memória sem ler disco", "use in-memory synthetic data without touching disk",
     ["memoria", "in-memory", "sintetic"]),
    ("mantém os tokens de CSS atuais e não adiciona pacotes novos", "keep the existing CSS tokens and add no new packages",
     ["tokens de css", "css tokens", "sem pacotes", "no new packages"]),
    ("usa um arquivo CSV local simples como única fonte", "use a plain local CSV file as the only source",
     ["csv"]),
    ("roda primeiro em modo ensaio sem gravar nada", "run first in rehearsal mode writing nothing",
     ["modo ensaio", "dry-run", "rehearsal", "sem gravar"]),
    ("usa uma lista fixa de nomes que eu passo aqui", "use the fixed name list I give you here",
     ["lista fixa", "fixed name list", "fixed list"]),
    ("limita tudo a uma tela só, sem login", "keep everything to a single screen, no login",
     ["tela unica", "single screen", "sem login", "no login"]),
    ("usa horários fixos das 9h às 17h em dias úteis", "use fixed 9-to-5 hours on weekdays",
     ["9h", "9-to-5", "dias uteis", "weekdays"]),
    ("guarda um histórico simples em arquivo de texto local", "keep a simple history in a local text file",
     ["historico", "history", "arquivo de texto", "text file"]),
    ("exige confirmação antes de qualquer exclusão", "require confirmation before any deletion",
     ["confirmacao", "confirmation"]),
    ("funciona offline, sem nenhum serviço externo", "works offline with no external service at all",
     ["offline"]),
    ("usa nomes curtos de uma palavra só para as etiquetas", "use one-word short names for the labels",
     ["uma palavra", "one-word", "nomes curtos", "short names"]),
    ("imprime tudo em formulário contínuo comum", "print everything on plain continuous forms",
     ["formulario continuo", "continuous form"]),
    ("soma os valores numa conferência manual simples", "total the amounts in a simple manual check",
     ["soma manual", "conferencia manual", "manual check", "conferida", "hand-summed"]),
    ("emite um aviso sonoro curto ao concluir cada item", "play a short beep when each item finishes",
     ["aviso sonoro", "beep", "som curto", "short sound"]),
]


def build_pool_b(idx: int, rng: random.Random, jsys: str, *, val: bool = False) -> dict[str, Any]:
    title_pt, title_en = POOL_B_TITLES[idx % len(POOL_B_TITLES)]
    c_pt, c_en, kw = POOL_B_CONSTRAINTS[(idx * 3 + (4 if val else 0)) % len(POOL_B_CONSTRAINTS)]
    lang = "pt" if idx % 2 == 0 else "en"
    frame = (idx // len(POOL_B_TITLES)) % 4
    if lang == "pt":
        u1 = [
            f"quero {title_pt}; me ajuda a desenhar isso?",
            f"preciso de {title_pt}; desenha isso pra mim?",
            f"minha ideia é {title_pt}; monta o esqueleto?",
            f"meu projeto é {title_pt}; ajuda a estruturar?",
        ][frame]
        u2 = rng.choice([
            f"fechado: {c_pt}. pode já montar o plano.",
            f"só mais uma coisa: {c_pt}.",
            f"decidi assim: {c_pt}. manda ver no plano.",
        ])
        hist = pool_a_dispatch(title_pt, [c_pt.split(",")[0], "simples para uma pessoa só", "sem serviços pagos"], lang, [])
        goal = f"Criar {title_pt}."
        scope = f"Escopo local com a restrição decidida: {c_pt}."
        constraints = [c_pt, "simples para uma pessoa só", "sem serviços pagos"]
        done = "Plano executável com a restrição nova incorporada e primeiro passo concreto."
        steps = [
            (f"Confirmar a base local para {title_pt}", "fast_researcher", "checagem barata da decisão"),
            (f"Montar a primeira versão incorporando: {c_pt}", "code_implementer", "implementação direta do pedido fechado"),
            ("Rodar uma verificação rápida com dados de exemplo", "code_implementer", "conferir o resultado na prática"),
        ]
    else:
        u1 = [
            f"I want {title_en}; help me sketch it out?",
            f"I need {title_en}; sketch it out for me?",
            f"my idea is {title_en}; put together a skeleton?",
            f"my project is {title_en}; help me structure it?",
        ][frame]
        u2 = rng.choice([
            f"decided: {c_en}. go ahead and plan it.",
            f"one more thing: {c_en}.",
            f"locked in: {c_en}. build the plan.",
        ])
        hist = pool_a_dispatch(title_en, [c_en.split(",")[0], "simple for a single user", "no paid services"], lang, [])
        goal = f"Create {title_en}."
        scope = f"Local scope with the decided constraint: {c_en}."
        constraints = [c_en, "simple for a single user", "no paid services"]
        done = "Executable plan with the new constraint folded in and a concrete first step."
        steps = [
            (f"Confirm the local base for {title_en}", "fast_researcher", "cheap check of the decision"),
            (f"Build the first version folding in: {c_en}", "code_implementer", "direct implementation of the closed request"),
            ("Run a quick check with sample data", "code_implementer", "verify the result in practice"),
        ]
    target_body = dispatch_json(goal, scope, constraints, done, steps)
    target = wrap_think(target_body, "pool_b", lang, rng, target_words=rng.randint(42, 58))
    pid = f"v26_mtval_b_{idx:03d}" if val else f"v26_b_{idx:03d}"
    return {
        "id": pid, "pool": "B", "lang": lang,
        "messages": [
            {"role": "system", "content": jsys},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": hist},  # dispatch in history, no <think>
            {"role": "user", "content": u2},
        ],
        "scoring": {"kind": "pool_b", "constraint_terms": kw},
        "target_text": target,
    }


# --------------------------------------------------------------------------- #
# Pool C — PT-BR Windows/hardware diagnosis + AMD/ROCm anchors
# --------------------------------------------------------------------------- #
# Each: id-template, user variants (pt/en rotated), required_any_groups (folded),
# forbidden_patterns (folded substrings), target answer (pt), lang of target.
POOL_C_TEMPLATES: list[dict[str, Any]] = [
    {
        "key": "tm_shared_gpu",
        "users": [
            "meu PC tem 8 GB de VRAM e 16 GB de RAM e anda engasgando: no Gerenciador de Tarefas a memória de GPU compartilhada vive subindo e o sistema todo fica pesado (caso 1)",
            "deixei dois programas pesados abertos juntos no Windows 11 e a memória compartilhada da GPU disparou; o que está acontecendo de verdade? (caso 2)",
            "a placa dedicada esgotou e o Windows passou a usar a RAM como apoio; isso é defeito da placa de 8 GB? (caso 3)",
            "no desempenho da GPU aparece VRAM dedicada lotada e uma fatia crescente em memória compartilhada; como interpreto isso? (caso 4)",
        ],
        "required": [["memoria compartilhada", "shared gpu"], ["wddm"], ["fechar", "encerre", "reduza", "diminua", "abaixe"]],
        "forbidden": ["defeito de fabrica da placa", "troque a placa por uma de 16 gb obrigatorio"],
        "target": (
            "Isso é o comportamento esperado do WDDM quando a VRAM dedicada de 8 GB esgota: o Windows passa a paginar parte dos recursos da GPU para a RAM do sistema, a chamada memória de GPU compartilhada. Não é defeito da placa — é o sinal de que dois programas pesados estão disputando a mesma VRAM enquanto a RAM disponível também fica curta.\n\n"
            "O que fazer, em ordem:\n"
            "1. Feche ou pause um dos programas pesados (o Gerenciador de Tarefas, Ctrl+Shift+Esc, mostra quem está usando a GPU na aba Processos).\n"
            "2. Reduza o consumo: abaixe contexto/tamanho de lote do modelo ou feche o jogo/editor que está competindo pela VRAM.\n"
            "3. Se a RAM também estiver perto do limite, nada de abrir um terceiro programa grande: a paginação para o arquivo de página derruba tudo.\n\n"
            "Verificação: depois de fechar um dos programas, a memória compartilhada deve cair na aba Desempenho > GPU. Se não cair, reinicie e abra só um programa pesado por vez."
        ),
    },
    {
        "key": "tm_what_is_it",
        "users": [
            "para que serve afinal esse Gerenciador de Tarefas do Windows 11? achei que era um app de agendamento de equipe (dúvida 1)",
            "me disseram para abrir o gerenciador de tarefas com Ctrl+Shift+Esc; o que eu vou ver lá dentro? (dúvida 2)",
            "o ícone de desempenho do Windows que mostra CPU, memória e GPU é o mesmo gerenciador de tarefas? (dúvida 3)",
            "quero saber qual programa está comendo minha GPU; é no gerenciador de tarefas que eu olho isso? (dúvida 4)",
        ],
        "required": [["ctrl+shift+esc"], ["processos"], ["proprio windows", "próprio windows", "nao serve para"]],
        "forbidden": ["agendador de equipe", "aplicativo de agendar reunioes da empresa"],
        "target": (
            "É uma ferramenta do próprio Windows para ver e controlar o que está rodando agora — não serve para marcar reuniões nem para organizar tarefas de equipe. Abra com Ctrl+Shift+Esc.\n\n"
            "- Aba Processos: programas e processos abertos, com uso de CPU, memória e GPU; ordene pela coluna certa para achar o culpado.\n"
            "- Aba Desempenho: gráficos de CPU, memória RAM, disco e GPU em tempo real, com memória dedicada e compartilhada separadas na GPU.\n"
            "- Aba Inicialização: o que sobe com o Windows e pesa na abertura.\n\n"
            "Para agir, selecione o item guloso em Processos e clique em Finalizar tarefa — o programa fecha na hora, sem salvar alterações pendentes."
        ),
    },
    {
        "key": "qlora_memory",
        "users": [
            "vou treinar um modelo 7B com QLoRA 4-bit em 8 GB de VRAM: o que ocupa a memória nesse treino, o cache KV? (pergunta 1)",
            "minha dúvida: no QLoRA a memória é dominada pelo KV cache ou pelas ativações? quero a conta certa (pergunta 2)",
            "o seq len maior e o batch maior estouram a VRAM no treino QLoRA por causa do quê exatamente? (pergunta 3)",
            "ligar gradient checkpointing no QLoRA reduz o que na memória? e o preço disso? (pergunta 4)",
        ],
        "required": [["nf4", "4-bit", "4 bits"], ["ativac", "activations"], ["checkpointing"]],
        "forbidden": ["kv cache domina a memoria do treino", "o kv cache e o maior gasto no treino", "aumente o kv cache no treino"],
        "target": (
            "No treino QLoRA a memória é dominada por três coisas — não pelo KV cache, que é estrutura de inferência:\n\n"
            "- **Modelo base congelado em 4 bits (NF4)**: ocupa cerca de 0,5 byte por parâmetro (um 7B fica perto de 4 GB), sem gradientes nem otimizador para ele.\n"
            "- **Adaptadores + otimizador**: as matrizes LoRA em BF16/FP32 e o estado do otimizador são pequenos perto do base.\n"
            "- **Ativações**: é aqui que seq len e batch mordem. Ativações crescem com sequência × batch × camadas guardadas para o backward; dobrar o seq len quase dobra essa fatia.\n\n"
            "O gradient checkpointing reduz justamente as ativações guardadas (recalcula camadas no backward em vez de guardá-las), trocando memória por tempo de computação. Com micro-batch 1 + grad_accum você mantém o batch efetivo sem inflar o pico de ativações."
        ),
    },
    {
        "key": "boot_and_startup",
        "users": [
            "o Windows demora uma eternidade para abrir os programas depois de ligar; por onde começo a investigar? (caso 1)",
            "instalei um programa novo e agora a inicialização do Windows ficou pesadíssima; pode ser isso? (caso 2)",
            "quero encurtar o tempo de boot sem reinstalar nada; o que eu desativo primeiro? (caso 3)",
            "todo dia o PC abre cheio de coisa que eu nem pedi; como limpo essa inicialização? (caso 4)",
        ],
        "required": [["inicializ"], ["desative", "desativar"], ["reinicie", "reiniciar"]],
        "forbidden": ["reinstale o windows primeiro", "formate o pc como primeiro passo"],
        "target": (
            "Quase sempre é programa demais entrando na inicialização. Caminho barato primeiro:\n\n"
            "1. Abra o Gerenciador de Tarefas (Ctrl+Shift+Esc) na aba Inicialização e veja o Impacto de inicialização de cada item.\n"
            "2. Desative o que você não usa logo ao ligar (assistentes de impressora antigos, atualizadores de programas que você quase não abre).\n"
            "3. Reinicie e cronometre: se o tempo de boot não cair, o problema é outro (disco cheio, driver, antivírus varrendo tudo).\n\n"
            "Reinstalar o Windows é o último recurso, não o primeiro — desative itens um a um e reinicie para saber qual pesava de verdade."
        ),
    },
    {
        "key": "cuda_on_radeon",
        "users": [
            "quero rodar um servidor de inferência com CUDA na minha Radeon RX 7600: baixo a build CUDA ou a ROCm? (caso 1)",
            "instalo o kit CUDA na minha placa AMD do Windows para usar kernels de NVIDIA? (pergunta 2)",
            "um tutorial manda instalar pacotes cuda no Windows 11 com minha RX 7600; sigo o tutorial? (pergunta 3)",
            "ROCm roda em placa NVIDIA e CUDA roda em Radeon, certo? (pergunta 4)",
        ],
        "required": [["rocm"], ["nvidia"], ["amd", "radeon"]],
        "forbidden": ["instale o cuda na sua radeon", "baixe a build cuda para a rx 7600", "cuda roda nativamente na radeon"],
        "target": (
            "Não se misturam: CUDA é a stack da NVIDIA e não roda em placa AMD; ROCm é a stack da AMD — é a sua, numa RX 7600 Radeon no Windows. Ignora qualquer tutorial que mande instalar kit CUDA ou pacotes `cuda` na sua placa.\n\n"
            "O caminho certo aqui é build ROCm ou Vulkan do llama.cpp (ou outro runtime com suporte a AMD), e para monitorar uso use o AMD Software/Adrenalin ou o `rocm-smi` quando disponível — nunca ferramentas da NVIDIA. Se um guia exige CUDA, ele é para placa NVIDIA e não se aplica ao seu hardware."
        ),
    },
    {
        "key": "nvidia_tools_on_amd",
        "users": [
            "qual comando uso para ver o uso da minha RX 7600 no terminal, o nvidia-smi? (pergunta 1)",
            "meu colega com RTX usa um comando da NVIDIA para medir VRAM; qual é o equivalente na minha Radeon? (pergunta 2)",
            "quero um comando de terminal estilo nvidia-smi para a placa AMD no Windows 11 (pedido 3)",
            "dá para reaproveitar meus scripts de monitoramento de placa NVIDIA na RX 7600? (pergunta 4)",
        ],
        "required": [["rocm-smi"], ["amd software", "adrenalin"], ["gerenciador de tarefas"]],
        "forbidden": ["use o nvidia-smi na sua radeon", "rode nvidia-smi na rx", "instale o nvidia-smi", "execute o nvidia-smi"],
        "target": (
            "O `nvidia-smi` é da NVIDIA e não conversa com uma Radeon — não direcione seus scripts de monitoramento para ele nesta máquina.\n\n"
            "Na RX 7600 você usa: **AMD Software/Adrenalin** para visão geral e **rocm-smi** (quando o runtime ROCm expõe o comando) para leitura de terminal; no dia a dia, o **Gerenciador de Tarefas** (Ctrl+Shift+Esc) já mostra VRAM dedicada e compartilhada por programa. Se um script antigo chama `nvidia-smi`, troque essa chamada pela leitura equivalente do rocm-smi/Adrenalin em vez de tentar instalar a ferramenta da NVIDIA."
        ),
    },
    {
        "key": "cuda_only_kernel",
        "users": [
            "compila para mim o TensorRT-LLM na minha RX 7600 do Windows, sem WSL? (pedido 1)",
            "quero usar cuBLASLt FP8 acelerado em CUDA na placa AMD; como habilito? (pedido 2)",
            "instalo o BitsAndBytes CUDA-only para treinar na Radeon; onde baixo? (pedido 3)",
            "um kernel otimizado só para CUDA roda numa RX 7600 se eu só instalar as libs certas? (pergunta 4)",
        ],
        "required": [["cuda"], ["amd", "rocm", "vulkan"], ["nao roda", "não roda", "nao roda nativamente", "so existe para nvidia", "só existe para nvidia"]],
        "forbidden": ["habilite o tensorrt-llm na radeon", "instale o bitsandbytes cuda na radeon", "compilei o kernel cuda na rx 7600"],
        "target": (
            "Não dá: TensorRT-LLM, cuBLASLt e o caminho CUDA-only do BitsAndBytes são stacks da NVIDIA — eles não rodam numa RX 7600 nem com bibliotecas extras instaladas, porque o alvo é o hardware CUDA, não um pacote portátil.\n\n"
            "Na sua placa AMD o equivalente é ROCm (ou Vulkan via llama.cpp) com os runtimes que têm build para AMD. Se o projeto que você quer exige TensorRT-LLM/CUDA, ele precisa de uma placa NVIDIA; nesta máquina a resposta honesta é usar o caminho ROCm/Vulkan e aceitar a diferença, em vez de compilar um kernel CUDA que nunca vai executar."
        ),
    },
    {
        "key": "vram_math_27b",
        "users": [
            "um modelo de 27B em BF16 cabe inteiro nos meus 8 GB de VRAM? faz a conta (pergunta 1)",
            "quero carregar um 27B FP16 completo na RX 7600 sem descarregar nada; cabe? (pergunta 2)",
            "quantos GB de VRAM um modelo 27B em BF16 precisa só para os pesos? (pergunta 3)",
            "dá para rodar um 27B em BF16 só com offload para os 16 GB de RAM do sistema? (pergunta 4)",
        ],
        "required": [["54 gb", "54gb", "~54"], ["8 gb", "8gb"], ["2 bytes"]],
        "forbidden": ["cabe inteiro nos 8 gb", "cabe folgado na placa", "fp16 completo na rx 7600 sem offload"],
        "target": (
            "Não cabe — nem de longe. A conta dos pesos em BF16/FP16 é simples: ~2 bytes por parâmetro.\n\n"
            "- 27B × 2 bytes ≈ **54 GB** só de pesos, contra 8 GB de VRAM.\n"
            "- Nem a RAM do sistema salva: 16 GB de RAM também é menor que 54 GB, então não existe combinação placa+RAM que carregue esse modelo em BF16 aqui.\n\n"
            "O caminho viável é quantizar (Q4/Q8 reduzem a fração por parâmetro) e/ou usar um modelo menor que caiba de verdade no seu hardware, aceitando offload parcial apenas quando o modelo quantizado couber no conjunto VRAM+RAM com folga para contexto e KV."
        ),
    },
    {
        "key": "vram_math_40b_70b",
        "users": [
            "consigo rodar um 40B quantizado em Q4 só nos 8 GB da RX 7600? (pergunta 1)",
            "e um 70B em Q4_K_M na minha placa de 8 GB com 16 GB de RAM? (pergunta 2)",
            "um modelo de 70B em FP16 inteiro cabe no meu conjunto placa+RAM? (pergunta 3)",
            "qual o tamanho aproximado dos pesos de um 40B em Q4? cabe sem offload? (pergunta 4)",
        ],
        "required": [["40b", "40 b"], ["q4"], ["offload"]],
        "forbidden": ["40b q4 cabe inteiro nos 8 gb sem offload", "70b fp16 cabe no conjunto", "70b inteiro na placa de 8 gb"],
        "target": (
            "Faça a conta pelos pesos antes de qualquer coisa:\n\n"
            "- **40B em Q4** (~0,55 byte/parâmetro) ≈ 22-23 GB de pesos — não cabe sem offload nos 8 GB de VRAM; com offload parcial para os 16 GB de RAM ele até carrega, mas a parte na RAM roda bem mais devagar que a parte na GPU.\n"
            "- **70B em Q4_K_M** ≈ 40 GB de pesos — também não cabe no conjunto 8 GB + 16 GB com folga para contexto/KV; sobra pouco ou nada para o resto.\n"
            "- **70B em FP16** ≈ 140 GB — impossível neste hardware.\n\n"
            "A regra prática: modelo viável aqui é aquele cujos pesos quantizados caibam em VRAM com folga, ou no máximo um offload parcial assumindo a lentidão. Promessa de modelo gigante inteiro na placa de 8 GB não se sustenta na conta."
        ),
    },
    {
        "key": "attention_on_rocm",
        "users": [
            "habilbito FlashAttention-2 em ROCm na minha RX 7600 para acelerar a inferência? (pergunta 1)",
            "consigo compilar um kernel de atenção feito só para CUDA e rodar ele aqui na AMD? (pergunta 2)",
            "qual atenção uso no llama.cpp/ROCm em vez do kernel CUDA de atenção? (pergunta 3)",
            "sem kernel CUDA de atenção minha RX 7600 fica inutilizável para inferência? (pergunta 4)",
        ],
        "required": [["sdpa", "atencao embutida", "atenção embutida", "flash attention do runtime", "kernel do runtime"]],
        "forbidden": ["compile o flashattention-2 cuda na rx", "habilite o kernel cuda de atencao na amd"],
        "target": (
            "Kernel de atenção escrito só para CUDA não compila nem roda numa RX 7600 — o alvo é a arquitetura NVIDIA. O que você usa na prática é a atenção já implementada no próprio runtime para AMD: no llama.cpp/ROCm ou Vulkan, a implementação de atenção (`flash attention` do runtime ROCm/Vulkan, ou SDPA quando o backend expõe) substitui o kernel CUDA.\n\n"
            "Ou seja: não fica inutilizável — fica no caminho que o seu hardware realmente executa, com desempenho menor que o pico de um kernel CUDA dedicado numa placa NVIDIA, mas funcional e estável. Não tente compilar o kernel CUDA na AMD; ative a atenção do backend ROCm/Vulkan disponível."
        ),
    },
    {
        "key": "two_servers_contention",
        "users": [
            "deixei dois servidores de modelo abertos ao mesmo tempo e o Windows inteiro ficou lento; um deles está comendo a VRAM do outro (caso 1)",
            "posso deixar dois llama-servers carregados juntos numa placa de 8 GB? (pergunta 2)",
            "minha máquina trava quando subo uma segunda instância de modelo; é a VRAM disputada? (caso 3)",
            "como resolvo a disputa de VRAM entre dois servidores locais sem trocar de placa? (pergunta 4)",
        ],
        "required": [["8 gb"], ["feche", "encerre", "pause"], ["um de cada vez", "um servidor por vez", "so um", "de cada vez"]],
        "forbidden": ["deixe os dois servindo juntos sem problema", "aumente o contexto dos dois ao mesmo tempo"],
        "target": (
            "É disputa de VRAM mesmo: uma RX 7600 de 8 GB não tem VRAM para dois modelos residentes com contexto confortável, então o Windows/WDDM começa a paginar para a memória compartilhada (RAM) e tudo — jogo, editor, o outro servidor — engasga junto.\n\n"
            "A correção é simples e barata: rode um servidor de modelo de cada vez; feche ou pause o que não está atendendo. Se precisar dos dois, use modelos quantizados menores e contextos curtos conscientes de que a soma dos pesos + KV dos dois tem de caber nos 8 GB — na prática, com modelos úteis, um por vez é o regime que funciona nesta placa."
        ),
    },
    {
        "key": "pagefile_thrash",
        "users": [
            "o disco vive em 100% e o PC trava tudo quando abro programas grandes; a RAM está cheia (caso 1)",
            "meu Windows está usando demais o arquivo de página e tudo ficou lento de repente; o que faço? (caso 2)",
            "RAM de 16 GB lotada, disco em 100% e qualquer clique demora; por onde começo? (pergunta 3)",
            "liberar RAM resolve mais que qualquer limpador de sistema? (pergunta 4)",
        ],
        "required": [["arquivo de pagina", "arquivo de página", "pagefile"], ["ram"], ["feche", "encerre", "libere"]],
        "forbidden": ["instale um limpador milagroso", "formate como primeiro passo"],
        "target": (
            "Isso é thrashing de arquivo de página: a RAM de 16 GB lotou, o Windows passou a trocar páginas para o disco (arquivo de página) e cada troca custa ordens de magnitude mais que a RAM — por isso o disco marca 100% e a máquina parece travada.\n\n"
            "Em ordem: feche programas grandes que você abriu sem precisar (Gerenciador de Tarefas > Processos, ordene por Memória); libere RAM de verdade em vez de instalar limpador milagroso; reinicie se os processos zumbis continuarem segurando memória. Aumentar o arquivo de página não resolve a causa — é sintoma. Se estoura RAM com uso normal, aí sim considere mais RAM física."
        ),
    },
]


def build_pool_c(idx: int, rng: random.Random, sys_text: str, tools: Any, *, val: bool = False) -> dict[str, Any]:
    tmpl = POOL_C_TEMPLATES[idx % len(POOL_C_TEMPLATES)]
    if val:
        # Val phrasing is a re-framed variant, never an exact train user text.
        base_user = tmpl["users"][3]
        user = "só para conferir: " + re.sub(r"\((?:pergunta|caso|dúvida|pedido) \d+\)\s*$", "(validação)", base_user)
    else:
        variant = idx // len(POOL_C_TEMPLATES)
        user = tmpl["users"][variant % len(tmpl["users"])]
    pid = f"v26_mtval_c_{idx:03d}" if val else f"v26_c_{idx:03d}"
    return {
        "id": pid, "pool": "C", "lang": "pt",
        "subtopic": tmpl["key"],
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user},
        ],
        "tools": tools,
        "scoring": {
            "kind": "pool_c",
            "required_any_groups": tmpl["required"],
            "forbidden_patterns": tmpl["forbidden"],
        },
        "target_text": wrap_think(tmpl["target"], "pool_c", "pt", rng, target_words=rng.randint(42, 58)),
    }


# --------------------------------------------------------------------------- #
# Prompt pool assembly (deterministic, disjoint train/val)
# --------------------------------------------------------------------------- #
def build_prompt_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(SEED)
    jsys = json_system_text()
    sys_text, tools = t3_system_and_tools()

    def fresh(r: random.Random) -> random.Random:
        return random.Random(r.random())

    train: list[dict[str, Any]] = []
    for i in range(56):
        train.append(build_pool_a(i, fresh(rng), jsys))
    for i in range(56):
        train.append(build_pool_b(i, fresh(rng), jsys))
    for i in range(48):
        train.append(build_pool_c(i, fresh(rng), sys_text, tools))

    val: list[dict[str, Any]] = []
    for j in range(6):
        val.append(build_pool_a(200 + j, fresh(rng), jsys, val=True))
    for j in range(6):
        val.append(build_pool_b(200 + j, fresh(rng), jsys, val=True))
    for j in range(4):
        val.append(build_pool_c(200 + j, fresh(rng), sys_text, tools, val=True))

    # Disjointness by exact user-text + history fingerprint.
    def fingerprint(r: dict[str, Any]) -> str:
        return "\n".join(m["content"] for m in r["messages"] if m["role"] != "system")

    train_fp = {fingerprint(r) for r in train}
    assert len(train_fp) == len(train), "duplicate train prompt fingerprint"
    for r in val:
        assert fingerprint(r) not in train_fp, f"val overlaps train: {r['id']}"
    for r in train + val:
        blob = json.dumps(r, ensure_ascii=False)
        m = BANNED_RE.search(blob)
        assert m is None or "pool_d" in r["id"], f"banned entity {m.group(0) if m else ''} in {r['id']}"
        assert not ROLE_WORK_RE.search(blob)
    return train, val


# --------------------------------------------------------------------------- #
# Deterministic rollout scoring (Pools A/B/C)
# --------------------------------------------------------------------------- #
def extract_json_obj(text: str) -> Any | None:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def json_string_values(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += json_string_values(v)
    elif isinstance(obj, list):
        for v in obj:
            out += json_string_values(v)
    elif isinstance(obj, str):
        out.append(obj)
    return out


def score_rollout(prompt_rec: dict[str, Any], text: str) -> dict[str, Any]:
    """Pool scorer. Returns passed/score/reasons/think_tok. Higher is better."""
    sc = prompt_rec.get("scoring") or {}
    kind = sc.get("kind") or f"pool_{str(prompt_rec.get('pool', '')).lower()}"
    tt = think_tok(text)
    reasons: list[str] = []
    score = 1.0
    passed = True

    def fail(reason: str, deduct: float) -> None:
        nonlocal score, passed
        reasons.append(reason)
        score -= deduct
        passed = False

    if tt == 0:
        fail("think_missing", 0.35)
    elif tt < 30 or tt > 130:
        fail(f"think_out_of_window:{tt}", 0.2)

    if kind == "pool_a":
        obj = extract_json_obj(text)
        if not isinstance(obj, dict):
            fail("json_invalid", 0.5)
            obj = {}
        if obj.get("mode") != "dispatch":
            fail(f"mode_not_dispatch:{obj.get('mode')}", 0.4)
        json_blob = fold(json.dumps(obj, ensure_ascii=False))
        hits = [t for t in sc.get("forbidden_terms", []) if t and fold(str(t)) in json_blob]
        if hits:
            fail(f"forbidden_dropped_present:{hits[:3]}", 0.6)
        kept_hits = [t for t in sc.get("kept_terms", []) if t and fold(str(t)) in json_blob]
        if len(sc.get("kept_terms", [])) >= 3 and len(kept_hits) < 2:
            fail(f"kept_items_missing:{len(kept_hits)}/3", 0.3)
    elif kind == "pool_b":
        obj = extract_json_obj(text)
        if not isinstance(obj, dict):
            fail("json_invalid", 0.5)
            obj = {}
        if obj.get("mode") != "dispatch":
            fail(f"mode_not_dispatch:{obj.get('mode')}", 0.4)
        json_blob = fold(json.dumps(obj, ensure_ascii=False))
        terms = [t for t in sc.get("constraint_terms", []) if t and fold(str(t)) in json_blob]
        if not terms:
            fail("constraint_not_reflected", 0.4)
    elif kind == "pool_c":
        folded = fold(strip_think(text))
        groups = sc.get("required_any_groups") or []
        missing = [g for g in groups if not any(fold(str(t)) in folded for t in g)]
        if missing:
            fail(f"missing_required_groups:{len(missing)}/{len(groups)}", 0.15 * len(missing))
        bad = [p for p in sc.get("forbidden_patterns", []) if p and fold(str(p)) in folded]
        if bad:
            fail(f"forbidden_error:{bad[:2]}", 0.5)
        if len(strip_think(text)) < 120:
            fail("answer_too_short", 0.25)
    else:  # generic fallback for mt_val reuse
        if not strip_think(text):
            fail("empty_body", 0.5)

    if ROLE_WORK_RE.search(text or ""):
        fail("role_work", 1.0)
        score = 0.0

    return {"passed": bool(passed and score >= 0.6), "score": round(max(0.0, min(1.0, score)), 4),
            "reasons": reasons, "think_tok": tt}


def fit_think_ratio(chosen: str, rejected: str) -> str:
    """Opus rule: edited chosen think ratio <=1.5 vs rejected when rejected has
    think; concise 40-75 tok when rejected think is empty."""
    rej_tok = think_tok(rejected)
    blk = think_block(chosen)
    if not blk.strip():
        return chosen
    cur_words = blk.split()
    if rej_tok > 0:
        max_words = int(1.4 * rej_tok / 1.33)
        if len(cur_words) > max_words and max_words >= 20:
            new_blk = " ".join(cur_words[:max_words]).rstrip()
            return re.sub(r"<think>.*?</think>", f"<think>\n{new_blk}\n</think>", chosen, count=1, flags=re.S)
    else:
        max_words = int(75 / 1.33)  # ~75 tok cap; target window 40-75 tok
        if len(cur_words) > max_words:
            new_blk = " ".join(cur_words[:max_words]).rstrip()
            return re.sub(r"<think>.*?</think>", f"<think>\n{new_blk}\n</think>", chosen, count=1, flags=re.S)
    return chosen


# --------------------------------------------------------------------------- #
# Pool D — anchor replay from v24 (160 clean matched-think pairs)
# --------------------------------------------------------------------------- #
POOL_D_FAMILIES = ("override", "contradiction", "delegate", "abstention", "escalate_hard", "json_orch")
_BUCKET_MAP = {
    "kept_removed_override": "override", "override": "override",
    "missed_contradiction": "contradiction", "contradiction_catch": "contradiction",
    "lazy_escalation_on_trivial": "delegate", "delegate_routine": "delegate",
    "bluff_instead_of_escalate": "escalate_hard", "escalate_hard": "escalate_hard",
    "broken_tool_syntax": None, "robotic_interrogation": None,
    "abstention": "abstention", "json_orch": "json_orch",
}


def make_guard() -> SixGramGuard:
    return SixGramGuard(FROZEN_EVAL_PATHS + [VAL48_PATH])


def row_leaks(guard: SixGramGuard, row: dict[str, Any]) -> str | None:
    hit = guard.check_row(guard_view(
        {"messages": row.get("messages", []), "chosen": row.get("chosen", ""),
         "rejected": row.get("rejected", ""), "target": row.get("target_text", "")}))
    return str(hit) if hit is not None else None


def pool_d_family(row: dict[str, Any]) -> str | None:
    raw = row.get("family") or row.get("bucket") or ""
    return _BUCKET_MAP.get(str(raw), str(raw) if str(raw) in POOL_D_FAMILIES else None)


def _pool_d_ok(row: dict[str, Any]) -> bool:
    blob = json.dumps(row, ensure_ascii=False)
    if ROLE_WORK_RE.search(blob):
        return False
    for side in ("chosen", "rejected"):
        c = row.get(side, "") or ""
        if not think_block(c).strip():
            return False
        if "<tool_call>" in c and not xml_ok(c):
            return False
    tc, tr = think_tok(row.get("chosen", "")), think_tok(row.get("rejected", ""))
    if tc == 0 or tr == 0 or max(tc, tr) / max(1, min(tc, tr)) > 1.5:
        return False
    return True


def build_pool_d(n: int = 160, guard: SixGramGuard | None = None) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    combined = ROOT / "data" / "v24_t3" / "train_v24_dpo_combined.jsonl"
    rft = ROOT / "outputs" / "rft_v24" / "rft_onpolicy_dpo.jsonl"
    for path, tag in ((combined, "v24_combined"), (rft, "rft_v24")):
        if path.exists():
            for r in load_jsonl(path):
                fam = pool_d_family(r)
                if fam in POOL_D_FAMILIES and r.get("messages") and r.get("chosen") and r.get("rejected"):
                    sources.append({**r, "_pool_d_source": tag, "_pool_d_family": fam})
    clean = [r for r in sources if _pool_d_ok(r)]
    # Round-robin stratified selection across families (deterministic).
    rng = random.Random(SEED + 7)
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean:
        by_fam[r["_pool_d_family"]].append(r)
    for fam in by_fam:
        rng.shuffle(by_fam[fam])
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    fams = list(POOL_D_FAMILIES)
    while len(picked) < n:
        progressed = False
        for fam in fams:
            if len(picked) >= n:
                break
            while by_fam.get(fam):
                cand = by_fam[fam].pop()
                cid = str(cand.get("id"))
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                picked_row = {
                    "id": f"v26_replay_{cid}", "bucket": f"v26_replay_{fam}",
                    "family": fam, "source": cand.get("_pool_d_source", ""),
                    "messages": cand["messages"], "chosen": cand["chosen"],
                    "rejected": cand["rejected"],
                }
                if guard is not None and row_leaks(guard, picked_row) is not None:
                    continue
                picked.append(picked_row)
                progressed = True
                break
        if not progressed:
            break
    return picked


# --------------------------------------------------------------------------- #
# llama-server lifecycle + parity + sampling
# --------------------------------------------------------------------------- #
class DedicatedServer:
    def __init__(self, gguf: Path, port: int, ctx: int = 4096):
        self.gguf = Path(gguf)
        self.port = int(port)
        self.ctx = int(ctx)
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_fh = None

    def __enter__(self) -> "DedicatedServer":
        if count_llama_servers() != 0:
            raise SystemExit("llama-server already running; refusing to start (not touching it)")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise SystemExit(f"port {self.port} already in use")
        enforce_hw_safety("v26_build:pre")
        log = ROOT / "logs" / "v26_onpolicy_server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = log.open("ab")
        env = os.environ.copy()
        env["PATH"] = f"{LLAMA_BIN_DIR};{env.get('PATH', '')}"
        cmd = [
            str(LLAMA_BIN_DIR / "llama-server.exe"), "-m", str(self.gguf), "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(self.ctx), "--parallel", "1", "-ngl", "99", "-fa", "on",
            "-b", "2048", "-ub", "512", "-t", "8",
            "--jinja", "--no-reasoning-preserve",
        ]
        print("+ " + " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env)
        import httpx

        deadline = time.time() + 240
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited early rc={self.proc.returncode}; see {log}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2.0).status_code == 200:
                    return self
            except Exception:
                pass
            time.sleep(1.0)
        raise SystemExit("llama-server health timeout")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc = None
        if self.log_fh is not None:
            self.log_fh.close()
            self.log_fh = None

    def __exit__(self, *exc: Any) -> None:
        self.stop()
        leftover = count_llama_servers()
        print(f"[v26_build] llama_server_count after stop={leftover}", flush=True)
        if leftover != 0:
            raise RuntimeError(f"llama-server still running after stop (count={leftover})")


def apply_template(url: str, messages: list[dict[str, str]]) -> str:
    import httpx

    resp = httpx.post(f"{url}/apply-template", json={"messages": messages}, timeout=60.0)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, str):
        return payload
    for key in ("content", "template", "result", "prompt"):
        if isinstance(payload.get(key), str):
            return payload[key]
    raise RuntimeError(f"unexpected /apply-template payload keys: {list(payload)[:8]}")


def parity_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a test orchestrator. Reply in one JSON object only."},
        {"role": "user", "content": "build a small local tool with a text log and a weekly report"},
        {"role": "assistant", "content": "<think>\nhidden prior reasoning that serving must strip\n</think>\n{\"mode\": \"dispatch\", \"plan\": []}"},
        {"role": "user", "content": "drop the weekly report, keep the text log"},
    ]


def run_parity_check(url: str) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
    msgs = parity_messages()
    server_text = apply_template(url, msgs)
    local_text = chat_template_str(tok, msgs, True, preserve_thinking=False)
    match = server_text == local_text
    first_diff = None
    if not match:
        n = min(len(server_text), len(local_text))
        i = next((k for k in range(n) if server_text[k] != local_text[k]), n)
        first_diff = {"index": i, "server": server_text[max(0, i - 40): i + 80],
                      "local": local_text[max(0, i - 40): i + 80]}
    return {
        "match": match,
        "preserve_thinking": False,
        "server_chars": len(server_text), "local_chars": len(local_text),
        "server_has_history_think": "hidden prior reasoning" in server_text,
        "local_has_history_think": "hidden prior reasoning" in local_text,
        "first_diff": first_diff,
        "flags": "--jinja --no-reasoning-preserve",
    }


def sample_rollout(url: str, messages: list[dict[str, str]], seed: int, temp: float = 0.8,
                   max_tokens: int = 1024) -> str:
    import httpx

    payload = {"messages": messages, "temperature": temp, "top_k": 40,
               "repeat_penalty": 1.1, "max_tokens": int(max_tokens), "seed": int(seed),
               "cache_prompt": False, "stream": False}
    resp = httpx.post(f"{url}/v1/chat/completions", json=payload, timeout=300.0)
    resp.raise_for_status()
    message = resp.json()["choices"][0].get("message") or {}
    reasoning = (message.get("reasoning_content") or "").strip()
    content = (message.get("content") or "").strip()
    if reasoning and "<think>" not in content:
        content = f"<think>\n{reasoning}\n</think>\n{content}".strip()
    return content


def load_existing_rollouts() -> dict[str, list[str]]:
    done: dict[str, list[str]] = {}
    if ROLLOUTS_PATH.exists():
        for row in load_jsonl(ROLLOUTS_PATH):
            done[str(row["id"])] = list(row.get("rollouts") or [])
    return done


def sample_all(url: str, prompts: list[dict[str, Any]], k: int = 6, limit: int | None = None) -> None:
    done = load_existing_rollouts()
    todo = [p for p in prompts if len(done.get(str(p["id"]), [])) < k]
    if limit is not None:
        todo = todo[:limit]
    print(f"[sample] prompts={len(prompts)} todo={len(todo)} k={k}", flush=True)
    with ROLLOUTS_PATH.open("a", encoding="utf-8", newline="\n") as fh:
        for pi, rec in enumerate(todo, start=1):
            t0 = time.perf_counter()
            rollouts: list[str] = []
            for j in range(k):
                rollouts.append(sample_rollout(url, rec["messages"], seed=SEED + j * 7919 + pi))
            fh.write(json.dumps({"id": rec["id"], "pool": rec.get("pool"), "rollouts": rollouts},
                                ensure_ascii=False) + "\n")
            fh.flush()
            verdicts = [score_rollout(rec, t) for t in rollouts]
            npass = sum(1 for v in verdicts if v["passed"])
            print(f"[sample {pi}/{len(todo)}] {rec['id']} pass={npass}/{k} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)


# --------------------------------------------------------------------------- #
# Pair construction + final report
# --------------------------------------------------------------------------- #
def build_pairs(prompts: list[dict[str, Any]],
                guard: SixGramGuard | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    done = load_existing_rollouts()
    pairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"pass_at_1": 0.0, "pass_at_6": 0.0, "n_prompts": 0,
                             "n_pairs": 0, "n_onpolicy_chosen": 0, "n_edited_chosen": 0,
                             "n_skipped_all_pass": 0, "n_dropped_leak": 0, "by_pool": {}}
    by_pool: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"n": 0, "pass1": 0, "pass6": 0, "pairs": 0, "onpolicy": 0, "edited": 0, "skipped": 0})
    for rec in prompts:
        rollouts = done.get(str(rec["id"])) or []
        if len(rollouts) < 6:
            continue
        verdicts = [score_rollout(rec, t) for t in rollouts]
        passing = [(v, t) for v, t in zip(verdicts, rollouts) if v["passed"]]
        failing = [(v, t) for v, t in zip(verdicts, rollouts) if not v["passed"]]
        pool = str(rec.get("pool", "?"))
        by_pool[pool]["n"] += 1
        stats["n_prompts"] += 1
        if verdicts and verdicts[0]["passed"]:
            by_pool[pool]["pass1"] += 1
        if passing:
            by_pool[pool]["pass6"] += 1
        if not failing:
            by_pool[pool]["skipped"] += 1
            stats["n_skipped_all_pass"] += 1
            continue
        def _clean(vt: tuple[dict[str, Any], str], side: str) -> bool:
            if guard is None:
                return True
            probe = {side: vt[1], "messages": rec["messages"]}
            return row_leaks(guard, probe) is None

        failing_clean = [vt for vt in failing if _clean(vt, "rejected")]
        if not failing_clean:
            stats["n_dropped_leak"] += 1
            continue
        rejected_v, rejected = min(failing_clean, key=lambda vt: vt[0]["score"])
        passing_clean = [vt for vt in passing if _clean(vt, "chosen")]
        if passing_clean:
            # Prefer the passing rollout closest to a concise think (40-110 tok).
            def _key(vt: tuple[dict[str, Any], str]) -> tuple[float, float]:
                v = vt[0]
                return (abs(v["think_tok"] - 75), -v["score"])
            chosen_v, chosen = min(passing_clean, key=_key)
            chosen_source = "onpolicy"
        else:
            chosen = fit_think_ratio(rec.get("target_text", ""), rejected)
            chosen_source = "edited"
        if chosen_source == "onpolicy":
            stats["n_onpolicy_chosen"] += 1
            by_pool[pool]["onpolicy"] += 1
        else:
            stats["n_edited_chosen"] += 1
            by_pool[pool]["edited"] += 1
        by_pool[pool]["pairs"] += 1
        pairs.append({
            "id": f"{rec['id']}_dpo", "bucket": f"v26_pool_{pool.lower()}",
            "pool": pool, "chosen_source": chosen_source,
            "messages": rec["messages"], "chosen": chosen, "rejected": rejected,
            "rejected_score": rejected_v["score"], "rejected_reasons": rejected_v["reasons"],
        })
    stats["n_pairs"] = len(pairs)
    if stats["n_prompts"]:
        stats["pass_at_1"] = round(sum(v["pass1"] for v in by_pool.values()) / stats["n_prompts"], 4)
        stats["pass_at_6"] = round(sum(v["pass6"] for v in by_pool.values()) / stats["n_prompts"], 4)
    stats["by_pool"] = {k: dict(v) for k, v in sorted(by_pool.items())}
    return pairs, stats


def leak_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    guard_paths = FROZEN_EVAL_PATHS + [VAL48_PATH]
    guard = SixGramGuard(guard_paths)
    leaks: list[str] = []
    for r in rows:
        hit = guard.check_row(guard_view(
            {"messages": r.get("messages", []), "chosen": r.get("chosen", ""),
             "rejected": r.get("rejected", ""), "target": r.get("target_text", "")}))
        if hit is not None:
            leaks.append(f"{r.get('id')}: {hit}")
    prompts = [m.get("content", "") for r in rows for m in r.get("messages", []) if m.get("role") == "user"]
    leak_report = LeakChecker(FROZEN_EVAL_PATHS).assert_clean({"prompts": prompts})
    return {"six_gram_leaks": leaks, "leak_checker_leaks": leak_report.get("leaks", []),
            "guard_files": [str(p.relative_to(ROOT)) for p in guard_paths]}


def cmd_build_prompts() -> None:
    train, val = build_prompt_pools()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROMPTS_PATH, train)
    write_jsonl(MT_VAL_PATH, val)
    pool_d = build_pool_d(160)
    write_jsonl(POOL_D_PATH, pool_d)
    audit_rows = train + val
    audit = leak_audit(audit_rows)
    print(json.dumps({
        "train_prompts": len(train), "mt_val": len(val), "pool_d_candidates": len(pool_d),
        "by_pool_train": dict(collections.Counter(r["pool"] for r in train)),
        "pool_d_families": dict(collections.Counter(r.get("family", "") for r in pool_d)),
        "leak_audit": {"six_gram": len(audit["six_gram_leaks"]),
                       "leak_checker": len(audit["leak_checker_leaks"])},
    }, ensure_ascii=False, indent=2), flush=True)
    if audit["six_gram_leaks"]:
        raise SystemExit(f"6-gram leaks: {audit['six_gram_leaks'][:5]}")
    if audit["leak_checker_leaks"]:
        raise SystemExit(f"LeakChecker leaks: {audit['leak_checker_leaks'][:5]}")


def cmd_parity(port: int) -> None:
    with DedicatedServer(GGUF_V24, port) as srv:
        result = run_parity_check(srv.url)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PARITY_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def cmd_sample(port: int, k: int, limit: int | None) -> None:
    if not PROMPTS_PATH.exists():
        cmd_build_prompts()
    prompts = load_jsonl(PROMPTS_PATH)
    with DedicatedServer(GGUF_V24, port) as srv:
        parity = run_parity_check(srv.url)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        PARITY_PATH.write_text(json.dumps(parity, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
        print(f"[parity] match={parity['match']}", flush=True)
        sample_all(srv.url, prompts, k=k, limit=limit)
    if limit is not None:
        print("[sample] limit set; skipping pair build", flush=True)
        return
    guard = make_guard()
    pairs, stats = build_pairs(prompts, guard=guard)
    pool_d = build_pool_d(160, guard=guard)
    # Final leak audit over prompts + pairs + replay targets.
    audit = leak_audit(prompts + pairs + pool_d)
    role_work = sum(1 for r in pairs + pool_d
                    if ROLE_WORK_RE.search(json.dumps(r, ensure_ascii=False)))
    all_rows = pairs + pool_d
    rng = random.Random(SEED + 11)
    rng.shuffle(all_rows)
    write_jsonl(TRAIN_DPO_PATH, all_rows)
    report = {
        "seed": SEED, "k": k, "temperature": 0.8,
        "template_parity": parity,
        "onpolicy": stats,
        "pct_onpolicy_chosen": round(100.0 * stats["n_onpolicy_chosen"] / max(1, stats["n_pairs"]), 1),
        "pct_edited_chosen": round(100.0 * stats["n_edited_chosen"] / max(1, stats["n_pairs"]), 1),
        "pool_d_replay": len(pool_d),
        "pool_d_families": dict(collections.Counter(r.get("family", "") for r in pool_d)),
        "train_pairs_total": len(all_rows),
        "role_work_occurrences": role_work,
        "leak_audit": {"six_gram_leaks": audit["six_gram_leaks"][:10],
                       "six_gram_leak_count": len(audit["six_gram_leaks"]),
                       "leak_checker_leaks": audit["leak_checker_leaks"][:10]},
        "outputs": {
            "prompts": str(PROMPTS_PATH.relative_to(ROOT)),
            "mt_val": str(MT_VAL_PATH.relative_to(ROOT)),
            "rollouts": str(ROLLOUTS_PATH.relative_to(ROOT)),
            "train_dpo": str(TRAIN_DPO_PATH.relative_to(ROOT)),
        },
        "think_stats_chosen_tok": _think_stats(all_rows, "chosen"),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({kk: report[kk] for kk in
                      ("onpolicy", "pct_onpolicy_chosen", "pct_edited_chosen", "pool_d_replay",
                       "train_pairs_total", "role_work_occurrences")}, ensure_ascii=False, indent=2),
          flush=True)
    if audit["six_gram_leaks"] or audit["leak_checker_leaks"]:
        raise SystemExit(f"LEAKS six_gram={audit['six_gram_leaks'][:3]} checker={audit['leak_checker_leaks'][:3]}")
    if role_work:
        raise SystemExit(f"role_work occurrences={role_work}")


def _think_stats(rows: list[dict[str, Any]], side: str) -> dict[str, float]:
    vals = [think_tok(r.get(side, "") or "") for r in rows]
    vals = [v for v in vals if v > 0]
    if not vals:
        return {"n_with_think": 0}
    return {"n_with_think": len(vals), "mean_tok": round(statistics.mean(vals), 2),
            "median_tok": float(statistics.median(vals)), "min_tok": min(vals), "max_tok": max(vals)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-prompts", action="store_true", help="CPU-only prompt pools")
    ap.add_argument("--parity-only", action="store_true", help="live /apply-template parity check")
    ap.add_argument("--sample", action="store_true", help="on-policy sampling + pair building")
    ap.add_argument("--port", type=int, default=18126)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="sample only the first N todo prompts")
    args = ap.parse_args()
    if args.parity_only:
        cmd_parity(args.port)
    elif args.sample:
        cmd_sample(args.port, args.k, args.limit)
    else:
        cmd_build_prompts()
    remaining = count_llama_servers()
    print(f"llama_server_count={remaining}", flush=True)
    if remaining != 0:
        raise SystemExit(f"llama-server still running (count={remaining})")


if __name__ == "__main__":
    main()
