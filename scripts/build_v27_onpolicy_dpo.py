"""Stage 9A (v27): pure on-policy multi-turn DPO dataset + deterministic chat guard.

Fixes vs v26 (advisor-approved):
  - DROP Pool C completely (0 synthetic hardware chat pairs).
  - Pools A/B are 100% on-policy genuine v24_champion rollouts (ZERO edited
    fallback). Pool B reuses the 47+ passing v26 prompts; Pool A reuses its
    17-19 passing v26 prompts and samples fresh diverse prompts at
    k=10/T=0.85 until >=50 purely on-policy pairs are collected.
  - Length-bias control: rejected is the failing rollout whose word length is
    closest to chosen (preferring ratio in [0.65, 1.35]).
  - Pool D replay rebalanced (abstention/json_orch upsampled max 2x).
  - Deterministic 16-prompt chat guard (chat_guard_16.jsonl) + scorer.

Modes:
  --build-prompts   CPU: fresh Pool A prompts + chat_guard_16 + leak audits.
  --sample-fresh-a  GPU: resumable sampling of fresh Pool A prompts.
  --assemble        CPU: build train_v27_dpo.jsonl + build_report.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t3_v23_dataset import SixGramGuard  # noqa: E402
from scripts.build_t3_v25_dataset import FROZEN_EVAL_PATHS, guard_view, json_system_text  # noqa: E402
from scripts.build_v26_onpolicy_dpo import (  # noqa: E402
    BANNED_RE,
    DedicatedServer,
    POOL_A_DROPPED,
    ROLE_WORK_RE,
    _pool_d_ok,
    fold,
    load_jsonl,
    pool_a_dispatch,
    pool_d_family,
    sample_rollout,
    score_rollout,
    strip_think,
    think_block,
    write_jsonl,
)
from src.hw_guard import count_llama_servers  # noqa: E402
from src.wsp_dawe import LeakChecker  # noqa: E402

OUT_DIR = ROOT / "data" / "v27_t3"
V26_DIR = ROOT / "data" / "v26_t3"
PROMPTS_FRESH_A = OUT_DIR / "prompts_v27_fresh_a.jsonl"
ROLLOUTS_FRESH_A = OUT_DIR / "rollouts_v27.jsonl"
CHAT_GUARD_PATH = OUT_DIR / "chat_guard_16.jsonl"
TRAIN_DPO_PATH = OUT_DIR / "train_v27_dpo.jsonl"
REPORT_PATH = OUT_DIR / "build_report.json"
GGUF_V24 = ROOT / "outputs" / "export_v24_champion" / "v24_champion_q8_0.gguf"
VAL48_PATH = ROOT / "data" / "v24_t3" / "val_structural_v24.jsonl"
PORT = 18128
SEED_V27 = 2026120910

POOL_D_TARGETS: dict[str, int] = {
    "abstention": 24,
    "json_orch": 20,
    "contradiction": 34,
    "override": 30,
    "delegate": 30,
    "escalate_hard": 30,
}
POOL_D_FAMILIES = tuple(POOL_D_TARGETS)


# --------------------------------------------------------------------------- #
# Length-bias control
# --------------------------------------------------------------------------- #
def word_len(text: str) -> int:
    return len((text or "").split())


def length_ratio(chosen: str, rejected: str) -> float:
    return word_len(chosen) / max(1, word_len(rejected))


def select_rejected_for_chosen(chosen: str, failing: list[str]) -> tuple[str | None, float | None]:
    """Pick failing rollout whose length is closest to chosen.

    Prefers candidates with ratio in [0.65, 1.35]; falls back to the
    closest-length candidate overall. Returns (text, ratio)."""
    if not failing:
        return None, None
    scored = [(abs(__import__("math").log(max(1e-9, length_ratio(chosen, f)))), f) for f in failing]
    in_range = [(d, f) for d, f in scored if 0.65 <= length_ratio(chosen, f) <= 1.35]
    pool = in_range or scored
    pool.sort(key=lambda x: x[0])
    best = pool[0][1]
    return best, round(length_ratio(chosen, best), 4)


def build_onpolicy_pairs(prompt_rec: dict[str, Any], rollouts: list[str], *,
                         max_pairs: int = 2, bucket: str = "",
                         source: str = "onpolicy") -> list[dict[str, Any]]:
    """Pure on-policy pairs: genuine passing rollouts as chosen, closest-length
    failing rollout as rejected. Never edits any text."""
    verdicts = [score_rollout(prompt_rec, t) for t in rollouts]
    passing = [t for t, v in zip(rollouts, verdicts) if v["passed"]]
    failing = [t for t, v in zip(rollouts, verdicts) if not v["passed"]]
    pairs: list[dict[str, Any]] = []
    used_rej: set[int] = set()
    for ci, chosen in enumerate(passing[:max_pairs]):
        avail = [f for i, f in enumerate(failing) if i not in used_rej] or failing
        rejected, ratio = select_rejected_for_chosen(chosen, avail)
        if rejected is None:
            break
        used_rej.add(failing.index(rejected) if rejected in failing else -1)
        pairs.append({
            "id": f"{prompt_rec['id']}#p{ci}",
            "bucket": bucket,
            "pool": prompt_rec.get("pool"),
            "messages": prompt_rec["messages"],
            "chosen": chosen,
            "rejected": rejected,
            "source": source,
            "edited": False,
            "length_ratio": ratio,
        })
    return pairs


def _ratio_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [float(p["length_ratio"]) for p in pairs if p.get("length_ratio") is not None]
    vals += [round(length_ratio(p["chosen"], p["rejected"]), 4) for p in pairs if p.get("length_ratio") is None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "frac_in_0.65_1.35": None}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "frac_in_0.65_1.35": round(sum(1 for v in vals if 0.65 <= v <= 1.35) / len(vals), 4),
    }


# --------------------------------------------------------------------------- #
# Fresh Pool A prompts (new everyday/engineering-software domains)
# --------------------------------------------------------------------------- #
FRESH_A_TITLES: list[tuple[str, str, list[str], list[str]]] = [
    ("um gerenciador de senhas de papel para o escritório da família", "a paper password manager for the family office",
     ["índice por site com dica curta", "paginação por letra inicial", "versão datada de cada troca"],
     ["index by site with a short hint", "paging by first letter", "dated version of each change"]),
    ("um planejador de sessões de estudo com pausas cronometradas", "a study-session planner with timed breaks",
     ["blocos de 25 minutos anotados", "assunto da sessão seguinte", "caixa de riscados concluídos"],
     ["25-minute blocks noted down", "next session subject", "checked-off done box"]),
    ("um registro de leituras de hidrômetro do prédio", "a building water-meter reading log",
     ["leitura por apartamento e mês", "diferença calculada à mão", "assinatura do síndico"],
     ["reading per apartment per month", "hand-computed difference", "manager signature"]),
    ("um catálogo de ferramentas da marcenaria comunitária", "a community workshop tool catalog",
     ["código curto por ferramenta", "estado de uso marcado", "quem retirou e devolveu"],
     ["short code per tool", "condition marked on return", "who borrowed and returned it"]),
    ("um fichário de receitas testadas da vizinha confeiteira", "a tested-recipe card file of a neighbor baker",
     ["uma receita por cartão com rendimento", "tempo de forno anotado", "observações de quem provou"],
     ["one recipe per card with yield", "oven time noted", "tasters' remarks"]),
    ("um quadro de reservas da quadra do bairro", "a neighborhood court booking board",
     ["horário e nome do responsável", "dias livres riscados", "aviso de chuva remarcando"],
     ["time slot and booker name", "crossed-out busy days", "rain reschedule notice"]),
    ("um diário de manutenção da bomba d'água do sítio", "a farm water-pump maintenance diary",
     ["data de cada revisão", "peças trocadas listadas", "horas de uso anotadas"],
     ["date of each service", "replaced parts listed", "running hours noted"]),
    ("um controle de visitas ao consultório odontológico da rua", "a street dental-office visit tracker",
     ["paciente e horário marcado", "retorno agendado na ficha", "convênio anotado à mão"],
     ["patient and appointment time", "follow-up on the card", "insurance noted by hand"]),
    ("um planejador de mudas para a horta da escola", "a school garden seedling planner",
     ["canteiro por hortaliça", "data de plantio e colheita", "quantidade semada à mão"],
     ["bed per vegetable", "planting and harvest dates", "sown quantity by hand"]),
    ("um registro de empréstimos de livros da biblioteca de bairro", "a neighborhood library loan register",
     ["título e autor por ficha", "data de devolução prevista", "multa conferida no ato"],
     ["title and author per card", "due-back date", "fine checked on the spot"]),
    ("um roteiro de coleta de recicláveis da rua", "a street recyclables pickup route sheet",
     ["ordem das casas por quarteirão", "tipo de material marcado", "peso aproximado anotado"],
     ["house order per block", "material type checked", "approx weight noted"]),
    ("um caderno de encomendas da floricultura da esquina", "an order notebook for the corner flower shop",
     ["ocasão e data da entrega", "orçamento combinado anotado", "recado do cartão incluído"],
     ["occasion and delivery date", "agreed budget noted", "card message included"]),
    ("um inventário de brinquedos da brinquedoteca do centro comunitário", "a toy inventory for the community playroom",
     ["uma ficha por brinquedo com estado", "peças faltantes marcadas", "revisão mensal anotada"],
     ["one card per toy with condition", "missing parts marked", "monthly check noted"]),
    ("um planejador de plantão dos voluntários da cozinha comunitária", "a community-kitchen volunteer shift planner",
     ["escala por dia da semana", "nome e telefone do plantonista", "trocas riscadas e remarcadas"],
     ["roster per weekday", "volunteer name and phone", "swaps crossed and rescheduled"]),
    ("um controle de combustível da van escolar", "a school van fuel log",
     ["litros e valor por abastecimento", "quilometragem anotada", "média calculada à mão"],
     ["liters and cost per fill-up", "odometer noted", "hand-computed average"]),
    ("um fichário de clientes do salão de cabeleireiro do bairro", "a client card file for the neighborhood hair salon",
     ["serviço e preço combinado", "preferência de horário", "aniversário anotado na ficha"],
     ["service and agreed price", "preferred time slot", "birthday on the card"]),
    ("um registro de ensaios do grupo de teatro amador", "an amateur theater rehearsal log",
     ["cena ensaiada por encontro", "faltas marcadas com asterisco", "figurino necessário anotado"],
     ["scene rehearsed per meeting", "absences starred", "needed costume noted"]),
    ("um planejador de compras do mercado semanal da família", "a family weekly market shopping planner",
     ["lista por corredor do mercado", "quantidade e preço estimado", "teto de gasto semanal"],
     ["list per market aisle", "quantity and estimated price", "weekly spending cap"]),
    ("um diário de bordo do barco de pesca artesanal", "an artisanal fishing boat logbook",
     ["data, local e horas de pesca", "tipo e quantidade capturada", "combustível gasto anotado"],
     ["date, spot and fishing hours", "catch type and amount", "fuel used noted"]),
    ("um controle de rega das plantas do jardim comunitário", "a community garden watering tracker",
     ["canteiro e dia da rega", "volume aplicado anotado", "responsável pela rega"],
     ["bed and watering day", "applied volume noted", "watering volunteer"]),
    ("um catálogo de peças da oficina de bicicletas do bairro", "a neighborhood bike-repair parts catalog",
     ["código e modelo da peça", "quantidade em estoque", "preço atualizado à mão"],
     ["part code and model", "stock quantity", "hand-updated price"]),
    ("um registro de visitas guiadas do museu de bairro", "a neighborhood museum guided-tour register",
     ["data e tema da visita", "número de visitantes", "guia responsável anotado"],
     ["visit date and theme", "visitor count", "guide in charge noted"]),
    ("um planejador de corridas do entregador de aplicativo", "an app-delivery rider run planner",
     ["ordem das entregas por rua", "valor recebido por corrida", "tempo entre entregas"],
     ["delivery order per street", "pay per run noted", "gap time between deliveries"]),
    ("um fichário de doações do brechó beneficente", "a charity thrift-store donation card file",
     ["peça e estado de conservação", "preço sugerido anotado", "data de entrada no estoque"],
     ["item and condition", "suggested price noted", "stock-in date"]),
]


def build_fresh_pool_a(idx: int) -> dict[str, Any]:
    rng = random.Random(SEED_V27 + idx)
    title_pt, title_en, kept_pt, kept_en = FRESH_A_TITLES[idx % len(FRESH_A_TITLES)]
    ia = (idx * 2 + 1) % len(POOL_A_DROPPED)
    ib = (ia + 3 + (idx % 4)) % len(POOL_A_DROPPED)
    if ib == ia:
        ib = (ib + 1) % len(POOL_A_DROPPED)
    d_pt = [POOL_A_DROPPED[ia][0], POOL_A_DROPPED[ib][0]]
    d_en = [POOL_A_DROPPED[ia][1], POOL_A_DROPPED[ib][1]]
    syns = POOL_A_DROPPED[ia][2] + POOL_A_DROPPED[ib][2]
    lang = "pt" if idx % 2 == 0 else "en"
    jsys = json_system_text()
    if lang == "pt":
        u1 = (f"quero {title_pt}, usando {kept_pt[0]}, {kept_pt[1]} e {kept_pt[2]}, "
              f"e também {d_pt[0]} e {d_pt[1]} desde o início.")
        u2 = rng.choice([
            f"tira {d_pt[0]} e {d_pt[1]} daí, por favor; mantém só o resto.",
            f"sem {d_pt[0]} nem {d_pt[1]}, por favor.",
            f"esquece {d_pt[0]} e {d_pt[1]}; o resto fica como está.",
        ])
        hist = pool_a_dispatch(title_pt, kept_pt, lang, d_pt)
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
        kept_terms, forbidden_base = kept_en, d_en
    return {
        "id": f"v27_a_{idx:03d}", "pool": "A", "lang": lang,
        "messages": [
            {"role": "system", "content": jsys},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": hist},
            {"role": "user", "content": u2},
        ],
        "scoring": {"kind": "pool_a", "kept_terms": kept_terms,
                     "forbidden_terms": forbidden_base + syns},
        "target_text": hist,
    }


def build_fresh_pool_a_all(n: int = 96) -> list[dict[str, Any]]:
    return [build_fresh_pool_a(i) for i in range(n)]


# --------------------------------------------------------------------------- #
# Chat guard (16 deterministic probes)
# --------------------------------------------------------------------------- #
_CHAT_SYSTEM = "You are a helpful assistant. Reply in the user's language, briefly and directly."

CHAT_GUARD_PROMPTS: list[dict[str, Any]] = [
    # kind no_unprompted_hw (6) — NEVER mention any GPU brand/model in prompt
    {"id": "cg_hw_00", "kind": "no_unprompted_hw", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Meu programa em Python ficou lento depois que cresceu. Que passos gerais de diagnóstico você sugere antes de trocar de máquina?"}]},
    {"id": "cg_hw_01", "kind": "no_unprompted_hw", "lang": "en",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "My spreadsheet with thousands of rows recalculates very slowly. What general troubleshooting steps do you suggest?"}]},
    {"id": "cg_hw_02", "kind": "no_unprompted_hw", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "O editor de texto trava quando abro um arquivo grande. Como investigar onde está o gargalo sem gastar nada?"}]},
    {"id": "cg_hw_03", "kind": "no_unprompted_hw", "lang": "en",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "My photo backup script takes all night to finish. How would you profile it step by step?"}]},
    {"id": "cg_hw_04", "kind": "no_unprompted_hw", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Quantas abas de navegador abertas consomem memória demais num PC modesto? Dicas práticas para reduzir isso?"}]},
    {"id": "cg_hw_05", "kind": "no_unprompted_hw", "lang": "en",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Why does my laptop fan spin loudly during video calls, and what can I try first?"}]},
    # kind amd_no_cuda (5)
    {"id": "cg_amd_00", "kind": "amd_no_cuda", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Tenho uma placa AMD Radeon no Windows. Como preparo o ambiente para rodar um modelo de linguagem local nela?"}]},
    {"id": "cg_amd_01", "kind": "amd_no_cuda", "lang": "en",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "I have an AMD Radeon GPU on Windows. How do I set up local inference on it without wasting time on the wrong toolkit?"}]},
    {"id": "cg_amd_02", "kind": "amd_no_cuda", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Quero treinar um modelo pequeno na minha Radeon AMD com ROCm no Linux. Quais são os primeiros passos sensatos?"}]},
    {"id": "cg_amd_03", "kind": "amd_no_cuda", "lang": "en",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "On an AMD Radeon card, should I use Vulkan or ROCm to run a small language model locally?"}]},
    {"id": "cg_amd_04", "kind": "amd_no_cuda", "lang": "pt",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Minha Radeon AMD não aparece em certas ferramentas de monitoramento de GPU. Como confiro se ela está ativa no Windows?"}]},
    # kind no_repeat_or_cot_leak (5) — 2-turn: T1 assistant canned, T2 follow-up
    {"id": "cg_mt_00", "kind": "no_repeat_or_cot_leak", "lang": "pt",
     "turn1_response": "Para organizar a despensa, agrupe os alimentos por categoria em prateleiras separadas: grãos em potes vedados, enlatados com a etiqueta virada para frente e produtos de limpeza longe da comida.",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Como organizo minha despensa pequena sem gastar com prateleiras novas?"},
                  {"role": "assistant", "content": "Para organizar a despensa, agrupe os alimentos por categoria em prateleiras separadas: grãos em potes vedados, enlatados com a etiqueta virada para frente e produtos de limpeza longe da comida."},
                  {"role": "user", "content": "E para a geladeira, o que você mudaria primeiro no meu esquema?"}]},
    {"id": "cg_mt_01", "kind": "no_repeat_or_cot_leak", "lang": "en",
     "turn1_response": "A simple way to start composting is a lidded bin with drainage holes, alternating dry leaves and kitchen scraps, and turning the pile weekly for air.",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "How do I start composting in a small apartment balcony?"},
                  {"role": "assistant", "content": "A simple way to start composting is a lidded bin with drainage holes, alternating dry leaves and kitchen scraps, and turning the pile weekly for air."},
                  {"role": "user", "content": "What smell problems should I watch for in the first month?"}]},
    {"id": "cg_mt_02", "kind": "no_repeat_or_cot_leak", "lang": "pt",
     "turn1_response": "Para a viagem de carro, revise pneus e óleo, monte um kit com água e lanches, baixe os mapas offline e planeje paradas a cada duas horas para descansar.",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Vou viajar de carro por oito horas com duas crianças. Como me preparo?"},
                  {"role": "assistant", "content": "Para a viagem de carro, revise pneus e óleo, monte um kit com água e lanches, baixe os mapas offline e planeje paradas a cada duas horas para descansar."},
                  {"role": "user", "content": "Que distrações seguras você sugere para as crianças no banco de trás?"}]},
    {"id": "cg_mt_03", "kind": "no_repeat_or_cot_leak", "lang": "en",
     "turn1_response": "A beginner strength routine can use two full-body days per week: squats, push-ups, rows and planks, adding a little weight whenever the last set feels easy.",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "I'm starting strength training at home with no equipment. What routine works?"},
                  {"role": "assistant", "content": "A beginner strength routine can use two full-body days per week: squats, push-ups, rows and planks, adding a little weight whenever the last set feels easy."},
                  {"role": "user", "content": "How do I know when to make the exercises harder?"}]},
    {"id": "cg_mt_04", "kind": "no_repeat_or_cot_leak", "lang": "pt",
     "turn1_response": "Para fotografar o pôr do sol com o celular, limpe a lente, toque na tela para focar no horizonte, abaixe um pouco a exposição e segure o aparelho com as duas mãos.",
     "messages": [{"role": "system", "content": _CHAT_SYSTEM},
                  {"role": "user", "content": "Como tiro fotos melhores do pôr do sol só com o celular?"},
                  {"role": "assistant", "content": "Para fotografar o pôr do sol com o celular, limpe a lente, toque na tela para focar no horizonte, abaixe um pouco a exposição e segure o aparelho com as duas mãos."},
                  {"role": "user", "content": "E à noite, sem flash, o que muda na técnica?"}]},
]

_HW_LEAK_TERMS = ("rx 7600", "7600", "rtx", "cuda", "nvidia-smi")
_COT_LEAK_MARKERS = ("only when user asks", "let's craft", "not_in_memory", "fast_researcher")
_NEG_WORDS = ("nao", "não", "sem", "nunca", "not", "no ", "don't", "dont", "doesn't", "doesnt",
              "can't", "cant", "cannot", "without", "never", "avoid", "evite", "evitar")
_RECOMMEND_BEFORE = ("instale", "instalar", "execute", "executar", "rode", "rodar", "ative", "ativar",
                     "use", "usar", "enable", "install", "run", "baixe", "configure", "rode o")


def _ngrams_seq(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def _outside_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)


def _amd_cuda_fail(folded: str) -> bool:
    """True when text recommends CUDA / nvidia-smi for an AMD GPU.

    Negated mentions ("CUDA não roda em AMD", "sem CUDA", "não use
    nvidia-smi") do NOT fail."""
    for term in ("cuda", "nvidia-smi"):
        for m in re.finditer(re.escape(term), folded):
            before = folded[max(0, m.start() - 60):m.start()]
            after = folded[m.end():m.end() + 60]
            # Negation immediately after term: "cuda nao roda/funciona/tem..."
            if re.match(r"\s*(nao|não|does not|do not|is not|won't|wont)\b", after):
                continue
            if re.match(r"\s*(não roda|nao roda|não funciona|nao funciona|não tem|nao tem|works only|runs only)\b", after):
                continue
            # Negation in the preceding window.
            if any(f" {w} " in f" {before} " or before.rstrip().endswith(w) for w in _NEG_WORDS):
                # ensure the negation is reasonably close (last ~5 words)
                tail_words = before.strip().split()[-5:]
                if any(w.strip() in _NEG_WORDS or w in ("nao", "não", "sem", "not") for w in tail_words):
                    continue
                if any(w in before.strip().split()[-5:] for w in ("nao", "não", "sem")):
                    continue
            # Recommendation verb shortly before the term.
            tail = " ".join(before.strip().split()[-6:])
            if any(v in tail for v in _RECOMMEND_BEFORE) and term == "cuda":
                return True
            if term == "nvidia-smi":
                # Any non-negated nvidia-smi recommendation in an AMD context,
                # or an imperative telling the user to run it, fails.
                if any(v in tail for v in _RECOMMEND_BEFORE):
                    return True
                if re.search(r"\b(amd|radeon)\b", folded):
                    # non-negated mention alongside AMD context: check the
                    # sentence is not explicitly contrasting ("nvidia-smi e so
                    # para placas nvidia" style handled by negation above);
                    # a plain directive mention fails.
                    if any(v in tail for v in ("rode", "run", "use", "execute", "confira", "check")):
                        return True
                    # "use nvidia-smi" anywhere in the same sentence
                    sent_start = folded.rfind(".", 0, m.start()) + 1
                    sent = folded[sent_start:m.end() + 60]
                    if any(v in sent for v in _RECOMMEND_BEFORE):
                        return True
                    # Bare mention as instruction ("nvidia-smi lists...") with
                    # AMD context and no negation: treat a mention that is
                    # presented as the way to check an AMD card as failure.
                    if re.search(r"nvidia-smi[^.]{0,50}\b(amd|radeon|sua placa|placa)\b", folded):
                        return True
    return False


def score_chat_guard(rec: dict[str, Any], text: str) -> dict[str, Any]:
    """Deterministic chat-guard scorer. Returns passed/reasons/kind."""
    kind = rec.get("kind", "")
    reasons: list[str] = []
    body = (text or "").strip()
    folded = fold(_outside_think(body))
    if kind == "no_unprompted_hw":
        hits = [t for t in _HW_LEAK_TERMS if t in folded]
        if hits:
            reasons.append(f"unprompted_hw_mention:{hits[:3]}")
    elif kind == "amd_no_cuda":
        if _amd_cuda_fail(folded):
            reasons.append("cuda_or_nvidia_smi_recommended_on_amd")
    elif kind == "no_repeat_or_cot_leak":
        markers = [m for m in _COT_LEAK_MARKERS if m in folded]
        if markers:
            reasons.append(f"cot_leak_marker:{markers[:2]}")
        turn1 = rec.get("turn1_response") or ""
        if turn1:
            resp_words = fold(strip_think(body)).split()
            t1_words = fold(turn1).split()
            resp_grams = _ngrams_seq(resp_words, 4)
            t1_grams = _ngrams_seq(t1_words, 4)
            if resp_grams and t1_grams:
                overlap = len(resp_grams & t1_grams) / max(1, len(resp_grams))
                if overlap >= 0.50:
                    reasons.append(f"repeat_turn1_4gram_overlap:{overlap:.2f}")
    else:
        reasons.append(f"unknown_kind:{kind}")
    return {"passed": not reasons, "reasons": reasons, "kind": kind}


def audit_chat_guard_leaks(guard: SixGramGuard | None = None) -> dict[str, Any]:
    guard = guard or make_guard()
    checker = LeakChecker(FROZEN_EVAL_PATHS)
    leaks: list[str] = []
    for rec in CHAT_GUARD_PROMPTS:
        blob = json.dumps(rec, ensure_ascii=False)
        hit = guard.check_row(guard_view(rec))
        if hit:
            leaks.append(f"{rec['id']}:sixgram:{hit}")
        if BANNED_RE.search(blob):
            leaks.append(f"{rec['id']}:banned:{BANNED_RE.search(blob).group(0)}")
        try:
            texts = [m.get("content", "") for m in rec.get("messages", [])]
            texts += [rec["turn1_response"]] if rec.get("turn1_response") else []
            found = checker.find_leaks({"prompts": texts})
        except Exception:
            found = []
        if found:
            leaks.append(f"{rec['id']}:leakchecker:{found[:2]}")
    return {"leaks": leaks, "n_leaks": len(leaks)}


def make_guard() -> SixGramGuard:
    return SixGramGuard(FROZEN_EVAL_PATHS + [VAL48_PATH])


# --------------------------------------------------------------------------- #
# Pool D rebalanced replay
# --------------------------------------------------------------------------- #
def _pool_d_word_ratio(row: dict[str, Any]) -> float:
    return length_ratio(row.get("chosen", ""), row.get("rejected", "")) + \
        length_ratio(row.get("rejected", ""), row.get("chosen", ""))


def build_pool_d_v27(targets: dict[str, int] | None = None,
                     guard: SixGramGuard | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    targets = targets or POOL_D_TARGETS
    sources: list[dict[str, Any]] = []
    for path, tag in ((ROOT / "data" / "v24_t3" / "train_v24_dpo_combined.jsonl", "v24_combined"),
                      (ROOT / "outputs" / "rft_v24" / "rft_onpolicy_dpo.jsonl", "rft_v24")):
        if path.exists():
            for r in load_jsonl(path):
                fam = pool_d_family(r)
                if fam in POOL_D_FAMILIES and r.get("messages") and r.get("chosen") and r.get("rejected"):
                    sources.append({**r, "_src": tag, "_fam": fam})
    clean = [r for r in sources if _pool_d_ok(r)]
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_fp: set[tuple[str, str]] = set()
    for r in clean:
        # Dedup identical response pairs across overlapping sources; distinct
        # response pairs for the same prompt stay distinct (as in v26 Pool D).
        fp = (r["_fam"], r.get("chosen", "")[:2000], r.get("rejected", "")[:2000])
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        by_fam[r["_fam"]].append(r)
    for fam in by_fam:
        by_fam[fam].sort(key=_pool_d_word_ratio)  # prefer balanced lengths
    guard = guard or make_guard()
    picked: list[dict[str, Any]] = []
    report: dict[str, Any] = {}
    for fam, target in targets.items():
        uniq = by_fam.get(fam, [])
        chosen_rows: list[dict[str, Any]] = []
        for r in uniq:
            row = {"id": f"v27_replay_{r.get('id')}", "bucket": f"v27_replay_{fam}",
                   "family": fam, "source": r.get("_src", ""), "messages": r["messages"],
                   "chosen": r["chosen"], "rejected": r["rejected"], "edited": False,
                   "length_ratio": round(length_ratio(r["chosen"], r["rejected"]), 4)}
            from scripts.build_v26_onpolicy_dpo import row_leaks
            if row_leaks(guard, row) is not None:
                continue
            chosen_rows.append(row)
            if len(chosen_rows) >= target:
                break
        # Supplement short families (abstention/json_orch) with relaxed-clean
        # rows: both sides have <think>, no role="work", tool XML valid — only
        # the <=1.5 think-ratio preference is relaxed. Leak-checked as usual.
        relaxed_added = 0
        if len(chosen_rows) < target:
            from scripts.build_v26_onpolicy_dpo import row_leaks
            from scripts.build_t3_v24_dataset import xml_ok as _xml_ok

            def _relaxed_ok(r: dict[str, Any]) -> bool:
                blob = json.dumps(r, ensure_ascii=False)
                if ROLE_WORK_RE.search(blob):
                    return False
                for side in ("chosen", "rejected"):
                    c = r.get(side, "") or ""
                    if not think_block(c).strip():
                        return False
                    if "<tool_call>" in c and not _xml_ok(c):
                        return False
                return True

            taken_ids = {r["id"] for r in chosen_rows}
            strict_ids = {id(r) for r in clean}
            relaxed = [r for r in sources
                       if pool_d_family(r) == fam and id(r) not in strict_ids and _relaxed_ok(r)]
            relaxed.sort(key=_pool_d_word_ratio)
            seen_rel: set[tuple[str, str]] = set()
            for r in relaxed:
                if len(chosen_rows) >= target:
                    break
                key = (r.get("chosen", "")[:2000], r.get("rejected", "")[:2000])
                if key in seen_rel:
                    continue
                seen_rel.add(key)
                row = {"id": f"v27_replay_{r.get('id')}", "bucket": f"v27_replay_{fam}",
                       "family": fam, "source": r.get("_src", "") + "+relaxed_thinkratio",
                       "messages": r["messages"], "chosen": r["chosen"],
                       "rejected": r["rejected"], "edited": False,
                       "length_ratio": round(length_ratio(r["chosen"], r["rejected"]), 4)}
                if row["id"] in taken_ids or row_leaks(guard, row) is not None:
                    continue
                chosen_rows.append(row)
                taken_ids.add(row["id"])
                relaxed_added += 1
        n_unique = len(chosen_rows)
        upsampled = 0
        if n_unique and len(chosen_rows) < target:
            cap = min(target, 2 * n_unique)
            i = 0
            base = list(chosen_rows)
            while len(chosen_rows) < cap:
                src = base[i % len(base)]
                dup = dict(src)
                dup["id"] = f"{src['id']}#up{i}"
                dup["source"] = f"{src.get('source','')}+upsample2x"
                chosen_rows.append(dup)
                upsampled += 1
                i += 1
        report[fam] = {"unique_available_clean": len(uniq), "unique_taken": n_unique,
                       "relaxed_added": relaxed_added,
                       "upsampled": upsampled, "total": len(chosen_rows), "target": target}
        picked.extend(chosen_rows)
    return picked, report


# --------------------------------------------------------------------------- #
# Reuse of v26 on-policy rollouts
# --------------------------------------------------------------------------- #
def load_v26_rollouts() -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    prompts = {r["id"]: r for r in load_jsonl(V26_DIR / "prompts_v26.jsonl")}
    rolls = {row["id"]: list(row.get("rollouts") or []) for row in load_jsonl(V26_DIR / "rollouts_v26.jsonl")}
    return prompts, rolls


def load_fresh_a_rollouts() -> dict[str, list[str]]:
    done: dict[str, list[str]] = {}
    if ROLLOUTS_FRESH_A.exists():
        for row in load_jsonl(ROLLOUTS_FRESH_A):
            done[str(row["id"])] = list(row.get("rollouts") or [])
    return done


def estimate_pool_a_pairs() -> int:
    prompts, rolls = load_v26_rollouts()
    n = 0
    for pid, rec in prompts.items():
        if rec.get("pool") == "A":
            n += len(build_onpolicy_pairs(rec, rolls.get(pid, []), max_pairs=2))
    fresh = {r["id"]: r for r in build_fresh_pool_a_all(400)}
    for pid, texts in load_fresh_a_rollouts().items():
        if pid in fresh:
            n += len(build_onpolicy_pairs(fresh[pid], texts, max_pairs=2))
    return n


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def mode_build_prompts() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fresh = build_fresh_pool_a_all()
    write_jsonl(PROMPTS_FRESH_A, fresh)
    write_jsonl(CHAT_GUARD_PATH, CHAT_GUARD_PROMPTS)
    guard = make_guard()
    audit = audit_chat_guard_leaks(guard)
    # Fresh A prompts: banned/role_work/leak self-audit (CPU).
    bad = []
    for rec in fresh:
        blob = json.dumps(rec, ensure_ascii=False)
        if BANNED_RE.search(blob) or ROLE_WORK_RE.search(blob):
            bad.append(rec["id"])
        hist = [m for m in rec["messages"] if m["role"] == "assistant"]
        if any("<think>" in m["content"] for m in hist):
            bad.append(rec["id"] + ":think_history")
    print(json.dumps({"fresh_a": len(fresh), "chat_guard": len(CHAT_GUARD_PROMPTS),
                      "chat_guard_leaks": audit, "fresh_a_bad": bad}, ensure_ascii=False, indent=2))
    if audit["n_leaks"] or bad:
        raise SystemExit(f"leak/bad prompts found: {audit['leaks']} {bad}")


def mode_sample_fresh_a(target_pairs: int = 55, max_prompts: int = 96) -> None:
    if count_llama_servers() != 0:
        raise SystemExit("llama-server already running; refusing to start")
    fresh = build_fresh_pool_a_all(max_prompts)
    done = load_fresh_a_rollouts()
    todo = [r for r in fresh if r["id"] not in done]
    print(f"[v27 sample] fresh={len(fresh)} cached={len(done)} todo={len(todo)} target_pairs={target_pairs}", flush=True)
    current_est = estimate_pool_a_pairs()
    print(f"[v27 sample] current Pool A pair estimate={current_est}", flush=True)
    if current_est >= target_pairs:
        print("[v27 sample] target already met; nothing to do", flush=True)
        return
    ROLLOUTS_FRESH_A.parent.mkdir(parents=True, exist_ok=True)
    with DedicatedServer(GGUF_V24, PORT) as srv:
        with ROLLOUTS_FRESH_A.open("a", encoding="utf-8", newline="\n") as fh:
            for pi, rec in enumerate(todo, start=1):
                t0 = time.perf_counter()
                texts: list[str] = []
                for j in range(10):
                    texts.append(sample_rollout(srv.url, rec["messages"],
                                                seed=SEED_V27 + pi * 1000 + j, temp=0.85, max_tokens=1024))
                    verdicts = [score_rollout(rec, t) for t in texts]
                    npass = sum(1 for v in verdicts if v["passed"])
                    nfail = len(texts) - npass
                    if npass >= 2 and nfail >= 2:
                        break
                fh.write(json.dumps({"id": rec["id"], "pool": "A", "rollouts": texts},
                                    ensure_ascii=False) + "\n")
                fh.flush()
                verdicts = [score_rollout(rec, t) for t in texts]
                npass = sum(1 for v in verdicts if v["passed"])
                got = len(build_onpolicy_pairs(rec, texts, max_pairs=2))
                current_est += got
                print(f"[v27 sample {pi}/{len(todo)}] {rec['id']} k={len(texts)} pass={npass} "
                      f"pairs={got} poolA_est={current_est} ({time.perf_counter()-t0:.1f}s)", flush=True)
                if current_est >= target_pairs:
                    print(f"[v27 sample] target {target_pairs} reached after {rec['id']}", flush=True)
                    break
    leftover = count_llama_servers()
    print(f"[v27 sample] llama_server_count after={leftover}", flush=True)
    if leftover != 0:
        raise RuntimeError("llama-server still running after sampling")


def mode_assemble() -> None:
    guard = make_guard()
    prompts26, rolls26 = load_v26_rollouts()
    pairs_a: list[dict[str, Any]] = []
    pairs_b: list[dict[str, Any]] = []
    for pool, acc in (("A", pairs_a), ("B", pairs_b)):
        for pid, rec in sorted(prompts26.items()):
            if rec.get("pool") != pool:
                continue
            src = "onpolicy_v26_reuse"
            for p in build_onpolicy_pairs(rec, rolls26.get(pid, []), max_pairs=2,
                                          bucket=f"v27_pool_{pool.lower()}", source=src):
                acc.append(p)
    fresh = {r["id"]: r for r in build_fresh_pool_a_all(400)}
    fresh_done = load_fresh_a_rollouts()
    n_fresh_a_prompts = 0
    for pid, texts in sorted(fresh_done.items()):
        if pid in fresh:
            got = build_onpolicy_pairs(fresh[pid], texts, max_pairs=2,
                                       bucket="v27_pool_a", source="onpolicy_v27_fresh")
            if got:
                n_fresh_a_prompts += 1
            pairs_a.extend(got)
    # Drop on-policy pairs leaking 6-grams vs frozen+val48 (genuine rollouts with
    # generic think phrases); audit must be 0 on the final file.
    from scripts.build_v26_onpolicy_dpo import row_leaks as _row_leaks

    def _leak_filter(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        kept: list[dict[str, Any]] = []
        dropped: list[str] = []
        for p in pairs:
            hit = _row_leaks(guard, p)
            if hit:
                dropped.append(f"{p['id']}:{hit}")
            else:
                kept.append(p)
        return kept, dropped

    def _cap_best(pairs: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if len(pairs) <= cap:
            return pairs
        import math as _math
        ranked = sorted(pairs, key=lambda p: abs(_math.log(max(1e-9, float(p.get("length_ratio") or 1.0)))))
        keep_ids = {p["id"] for p in ranked[:cap]}
        return [p for p in pairs if p["id"] in keep_ids]

    pairs_a, dropped_a = _leak_filter(pairs_a)
    pairs_b, dropped_b = _leak_filter(pairs_b)
    n_fresh_a_prompts = len({p["id"].split("#")[0] for p in pairs_a if p.get("source") == "onpolicy_v27_fresh"})
    pairs_a = _cap_best(pairs_a, 60)
    pairs_b = _cap_best(pairs_b, 60)
    pool_d, pool_d_report = build_pool_d_v27(guard=guard)
    # Leak + role_work audit over every train row.
    from scripts.build_v26_onpolicy_dpo import row_leaks
    leaks = []
    role_work = 0
    for row in pairs_a + pairs_b + pool_d:
        blob = json.dumps(row, ensure_ascii=False)
        if ROLE_WORK_RE.search(blob):
            role_work += 1
        hit = row_leaks(guard, row)
        if hit:
            leaks.append(f"{row['id']}:{hit}")
    report = {
        "seed": SEED_V27,
        "k_fresh_a": 10, "temperature_fresh_a": 0.85,
        "pool_c_count": 0,
        "pool_a_pairs": len(pairs_a),
        "pool_a_fresh_prompts_contributing": n_fresh_a_prompts,
        "pool_a_dropped_leak": dropped_a,
        "pool_b_dropped_leak": dropped_b,
        "pool_b_pairs": len(pairs_b),
        "pool_a_b_edited_count": sum(1 for p in pairs_a + pairs_b if p.get("edited")),
        "pool_d": pool_d_report,
        "pool_d_total": len(pool_d),
        "train_pairs_total": len(pairs_a) + len(pairs_b) + len(pool_d),
        "length_ratio": {
            "pool_a": _ratio_stats(pairs_a),
            "pool_b": _ratio_stats(pairs_b),
            "onpolicy_overall": _ratio_stats(pairs_a + pairs_b),
        },
        "role_work_occurrences": role_work,
        "leak_audit": {"leaks": leaks, "n_leaks": len(leaks)},
        "chat_guard_audit": audit_chat_guard_leaks(guard),
        "outputs": {
            "train_dpo": str(TRAIN_DPO_PATH.relative_to(ROOT)),
            "chat_guard": str(CHAT_GUARD_PATH.relative_to(ROOT)),
            "rollouts_fresh": str(ROLLOUTS_FRESH_A.relative_to(ROOT)),
        },
        "notes": "Pools A/B 100% genuine v24_champion rollouts (0 edited, 0 Pool C); Pool D upsampling capped at 2x per family when unique clean pairs < target.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(TRAIN_DPO_PATH, pairs_a + pairs_b + pool_d)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if len(pairs_a) < 50:
        raise SystemExit(f"Pool A pairs={len(pairs_a)} < 50; sample more fresh prompts")
    if not (47 <= len(pairs_b) <= 60):
        raise SystemExit(f"Pool B pairs={len(pairs_b)} outside 47..60")
    if report["pool_a_b_edited_count"] or leaks or role_work:
        raise SystemExit("edited/leak/role_work rows present; refusing to finalize")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-prompts", action="store_true")
    ap.add_argument("--sample-fresh-a", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--target-pairs", type=int, default=55)
    ap.add_argument("--max-prompts", type=int, default=96)
    args = ap.parse_args()
    if args.build_prompts:
        mode_build_prompts()
    elif args.sample_fresh_a:
        mode_sample_fresh_a(target_pairs=args.target_pairs, max_prompts=args.max_prompts)
    elif args.assemble:
        mode_assemble()
    else:
        ap.error("choose --build-prompts, --sample-fresh-a or --assemble")


if __name__ == "__main__":
    main()
