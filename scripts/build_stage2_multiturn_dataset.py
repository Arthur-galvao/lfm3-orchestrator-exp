"""Build the Stage-2 Multi-Turn Incremental Clarification SFT dataset.

Dataset: ``data/train_stage2_multiturn.jsonl`` (~180 rows, schema
``{"id", "bucket", "messages", "target"}``), ready for
``scripts/train_stage1_sft_rocm.py``.

Buckets
-------
* ``orch_mt_partial``     : vague Turn 1 -> partial Turn 2 answers -> assistant
  preserves every answered detail in <think>/draft_understanding and asks ONLY
  the still-blocking slots (``mode="clarify"``).
* ``orch_mt_conflict``    : Turn 2 introduces a NEW contradiction. The assistant
  names it explicitly in <think> and asks how to resolve it (no rubber-stamp).
* ``orch_mt_resolved``    : 3 user turns + 2 prior assistant turns -> final
  ``mode="dispatch"`` preserving 100% of the accumulated details verbatim,
  with exact ``parallel_group`` and correct specialist roles.
* ``chat_mt_open`` / ``chat_mt_conflict`` / ``chat_mt_undecided`` /
  ``chat_mt_plan`` : natural assistant replies (plain system prompt, NO JSON
  contract) for broad ideas, numbered choices with a contradiction,
  "ainda nao decidi" and final execution plans.
* replay buckets (``conflict_unresolved``, ``exact_fidelity_dispatch``,
  ``conflict_resolved``, ``seed_clarify_replay``, ``seed_dispatch_replay``):
  75 clean anchors sampled from ``data/train_stage1_v10_sft.jsonl``.

Every ``orch`` row (including replays) is validated with
``src.contract.parse_model_output`` (json_valid, schema_valid, <think> >= 50).
All user messages are disjoint from the three immutable eval sets with zero
exact/normalized collisions and token-Jaccard < 0.50. Sequence length is
verified with the real local tokenizer (<= 1280 tokens).

CPU only: this script never loads model weights, starts a server or touches
``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contract import (  # noqa: E402
    ID_TO_OOD_ROLE,
    MODEL_ID,
    ROSTER_ID,
    ROSTER_OOD,
    build_system_prompt,
    parse_model_output,
)

MAX_LEN = 1280
MAX_JACCARD = 0.50
REPLAY_SOURCE = "data/train_stage1_v10_sft.jsonl"
EVAL_FILES = (
    "data/eval_immutable_id.jsonl",
    "data/eval_immutable_ood.jsonl",
    "data/eval_stress_perturb.jsonl",
)

CHAT_SYS_PT = (
    "Voce e um assistente tecnico util e conciso. Responda em PT-BR, pense criticamente "
    "antes de responder e respeite exatamente as restricoes do usuario. Nao invente escopo extra."
)
CHAT_SYS_EN = (
    "You are a helpful, concise technical assistant. Reply in the user's language, think "
    "critically before answering, and honor the user's exact constraints without inventing extra scope."
)

BANNED_BOILERPLATE = (
    "tema dark/light",
    "dark/light",
    "responsivo mobile",
    "documentacao",
    "testes unitarios",
    "unit tests",
)


# ---------------------------------------------------------------------------
# Small shared helpers (same semantics as scripts/build_stage1_seed_dataset.py)
# ---------------------------------------------------------------------------
def _norm_tokens(text: str) -> set[str]:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return set(re.findall(r"[a-z0-9_/\-\.]+", stripped))


def token_jaccard(a: str, b: str) -> float:
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def user_text(messages: list[dict[str, str]]) -> str:
    return " ".join(m["content"] for m in messages if m.get("role") == "user")


def _roster_for(messages: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    sys_text = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
    return ROSTER_OOD if "scout_reader" in sys_text else ROSTER_ID


def _pick_roster(rng: random.Random, use_ood: bool) -> tuple[str, dict[str, dict[str, Any]], dict[str, str]]:
    base = ROSTER_OOD if use_ood else ROSTER_ID
    keys = list(base.keys())
    rng.shuffle(keys)
    roster = {k: base[k] for k in keys}
    role_map = {k: (ID_TO_OOD_ROLE[k] if use_ood else k) for k in ROSTER_ID}
    return ("ood_shuffled" if use_ood else "id_shuffled"), roster, role_map


def _orch_messages(roster: dict[str, dict[str, Any]], turns: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}] + [
        {"role": role, "content": text} for role, text in turns
    ]


def _chat_messages(lang: str, rng: random.Random, turns: list[tuple[str, str]]) -> list[dict[str, str]]:
    sys_prompt = rng.choice((CHAT_SYS_PT if lang == "pt" else CHAT_SYS_EN),)
    return [{"role": "system", "content": sys_prompt}] + [
        {"role": role, "content": text} for role, text in turns
    ]


def _target(think: str, obj: dict[str, Any] | None = None, answer: str | None = None) -> str:
    body = json.dumps(obj, ensure_ascii=False) if obj is not None else (answer or "")
    return f"<think>\n{think}\n</think>\n{body}"


def _row(uid: str, bucket: str, messages: list[dict[str, str]], target: str) -> dict[str, Any]:
    return {"id": uid, "bucket": bucket, "messages": messages, "target": target}


def _q_from_note(note: str, lang: str) -> str:
    return f"Qual e sua escolha para {note}?" if lang == "pt" else f"What is your choice for {note}?"


def _clarify(think: str, draft: str, questions: list[dict[str, str]]) -> str:
    return _target(think, {"mode": "clarify", "draft_understanding": draft, "questions": questions})


# ---------------------------------------------------------------------------
# ORCH: partial-answer incremental clarification (10 scenarios x 2 variants)
# ---------------------------------------------------------------------------
# fields: key, lang, idea, notes[3], answers[3], questions[3]
ORCH_PARTIAL: list[dict[str, Any]] = [
    {
        "key": "market", "lang": "pt", "idea": "um marketplace de ceramica artesanal",
        "notes": ["o nicho e o publico", "a stack de front e back", "a hospedagem"],
        "answers": ["1) so ceramica para decoracao", "2) React no front e Node no back", "3) deploy no Netlify"],
        "questions": ["Qual e o nicho e o publico alvo?", "Quer React no front e Node no back ou outra stack?", "Onde vai hospedar o front e o back?"],
    },
    {
        "key": "study", "lang": "pt", "idea": "um app de flashcards para estudos",
        "notes": ["o publico alvo", "o formato das questoes", "onde salvar os dados"],
        "answers": ["1) estudantes de vestibular de medicina", "2) multipla escolha com explicacao curta", "3) salvar tudo local no celular"],
        "questions": ["Quem e o publico alvo do app?", "Quer multipla escolha com explicacao ou outro formato?", "Os dados ficam locais ou em nuvem?"],
    },
    {
        "key": "invoices", "lang": "pt", "idea": "uma API de emissao de recibos",
        "notes": ["a linguagem do backend", "o banco de dados", "a forma de cobranca"],
        "answers": ["1) backend em Python", "2) banco PostgreSQL", "3) cobranca por recibo emitido"],
        "questions": ["Qual linguagem para o backend?", "Qual banco de dados prefere?", "Como quer cobrar: por recibo ou assinatura?"],
    },
    {
        "key": "greenhouse", "lang": "pt", "idea": "um painel de clima para minha estufa",
        "notes": ["a fonte dos dados", "a tecnologia do painel", "o canal de alerta"],
        "answers": ["1) sensor local via MQTT", "2) painel em Vue", "3) alerta no Telegram"],
        "questions": ["De onde vem a telemetria: sensor local ou API externa?", "Quer painel em Vue, React ou outro?", "Por onde receber alertas?"],
    },
    {
        "key": "photos", "lang": "pt", "idea": "uma galeria de fotos para clientes",
        "notes": ["como enviar as fotos", "a hospedagem", "a protecao de acesso"],
        "answers": ["1) upload pelo navegador", "2) hospedagem no Cloudflare Pages", "3) area com senha por cliente"],
        "questions": ["Como os clientes enviam as fotos?", "Onde vai hospedar a galeria?", "Quer login por cliente ou link privado?"],
    },
    {
        "key": "aisell", "lang": "pt", "idea": "um portal para vender modelos de IA",
        "notes": ["o catalogo", "o checkout", "a hospedagem da API"],
        "answers": ["1) catalogo de modelos GGUF com benchmarks", "2) checkout via Stripe", "3) API em Rust Axum no Fly.io"],
        "questions": ["O catalogo tera benchmarks e filtros?", "Qual meio de pagamento quer usar?", "Onde roda a API do portal?"],
    },
    {
        "key": "reports", "lang": "pt", "idea": "um gerador de relatorios semanais",
        "notes": ["a origem dos dados", "o formato de saida", "a entrega"],
        "answers": ["1) dados de um CSV local", "2) saida em PDF", "3) envio por email toda segunda"],
        "questions": ["De onde vem o dado: CSV, banco ou API?", "Quer PDF, XLSX ou Markdown?", "Como entregar o relatorio?"],
    },
    {
        "key": "shortener", "lang": "en", "idea": "a link shortener with click analytics",
        "notes": ["the data store", "the web framework", "the billing model"],
        "answers": ["1) SQLite for the links", "2) SvelteKit for the UI", "3) a monthly subscription"],
        "questions": ["Where should links and click data be stored?", "Which framework do you want for the UI?", "Monthly subscription or pay per click?"],
    },
    {
        "key": "reading", "lang": "en", "idea": "a reading-list app for tech articles",
        "notes": ["the platform", "the sync strategy", "the source of articles"],
        "answers": ["1) a web app", "2) local-first with no cloud", "3) manual URL entry"],
        "questions": ["Web, mobile, or desktop app?", "Should the list sync across devices?", "Manual links or automatic feed import?"],
    },
    {
        "key": "pdfgen", "lang": "en", "idea": "a PDF invoice generator",
        "notes": ["the template source", "the delivery channel", "the language"],
        "answers": ["1) HTML templates", "2) download from the browser", "3) English only"],
        "questions": ["Where do templates live: HTML or LaTeX?", "How should users receive the PDF?", "Which languages must the PDF support?"],
    },
]


def build_orch_partial(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in ORCH_PARTIAL:
        lang, idea, notes, answers, questions = (
            spec["lang"], spec["idea"], spec["notes"], spec["answers"], spec["questions"]
        )
        for variant, answered in enumerate(((0, 2), (0, 1))):
            roster_name, roster, _ = _pick_roster(rng, use_ood=(variant == 1 and lang == "pt"))
            u1 = (
                f"quero montar {idea}, mas nao decidi: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}? me ajuda a destravar"
                if lang == "pt"
                else f"I want to build {idea}, but I have not decided: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}? help me unblock"
            )
            first_think = (
                f"Turno 1 vago sobre {idea}; nenhum conflito, mas faltam tres decisoes: {notes[0]}, {notes[1]}, {notes[2]}. "
                "Vou perguntar essas tres e nao repetir o que ja vier depois."
                if lang == "pt"
                else f"Turn 1 is vague about {idea}; no conflict, but three decisions are open: {notes[0]}, {notes[1]}, {notes[2]}. "
                "I will ask exactly those three and never repeat answers given later."
            )
            first = _clarify(
                first_think,
                (f"Ainda nao definimos {notes[0]}, {notes[1]} e {notes[2]}." if lang == "pt"
                 else f"Still open: {notes[0]}, {notes[1]} and {notes[2]}."),
                [{"slot": f"s{i + 1}", "question": q} for i, q in enumerate(questions)],
            )
            chosen = [answers[i] for i in answered]
            remaining = [i for i in range(3) if i not in answered]
            tail = "o resto ainda nao decidi" if lang == "pt" else "the rest I have not decided yet"
            u2 = ", ".join(chosen) + f". {tail}"
            draft = (
                "Ate aqui entendi: " + "; ".join(chosen) + ". Faltam: " + ", ".join(notes[i] for i in remaining) + "."
                if lang == "pt"
                else "So far I have: " + "; ".join(chosen) + ". Still open: " + ", ".join(notes[i] for i in remaining) + "."
            )
            think = (
                f"Turno 1 abriu tres pontos: {notes[0]}, {notes[1]}, {notes[2]}. Turno 2 respondeu somente os itens "
                f"{', '.join(str(i + 1) for i in answered)}: {'; '.join(chosen)}. Preservo cada detalhe e NAO repergunto o que "
                f"ja foi respondido. Restam bloqueantes: {', '.join(notes[i] for i in remaining)}. Modo clarify com {len(remaining)} pergunta(s)."
                if lang == "pt"
                else f"Turn 1 opened three points: {notes[0]}, {notes[1]}, {notes[2]}. Turn 2 answered only items "
                f"{', '.join(str(i + 1) for i in answered)}: {'; '.join(chosen)}. I keep every detail and do NOT re-ask what "
                f"was answered. Still blocking: {', '.join(notes[i] for i in remaining)}. Clarify mode with {len(remaining)} question(s)."
            )
            target = _clarify(think, draft, [{"slot": f"s{i + 1}", "question": questions[i]} for i in remaining])
            uid = f"s2_orch_partial_{spec['key']}_{lang}_{variant}"
            rows.append(_row(uid, "orch_mt_partial", _orch_messages(roster, [("user", u1), ("assistant", first), ("user", u2)]), target))
    return rows


# ---------------------------------------------------------------------------
# ORCH: mid-conversation contradiction on Turn 2 (20 scenarios)
# ---------------------------------------------------------------------------
# fields: key, lang, idea, notes[3], answers[2], clash, explain, resolve_q
ORCH_CONFLICT: list[dict[str, Any]] = [
    {"key": "node_fastapi", "lang": "pt", "idea": "um app de agendamento", "notes": ["a linguagem do backend", "o banco", "a tela"],
     "answers": ["backend em Node", "PostgreSQL"], "clash": "alias usa FastAPI nesse mesmo backend Node",
     "explain": "Node.js e JavaScript e FastAPI e Python: sao runtimes diferentes para um mesmo servico",
     "resolve_q": "Quer o backend em Node (Express/Fastify) ou em Python (FastAPI)? Escolha um runtime."},
    {"key": "pg_netlify", "lang": "pt", "idea": "um painel com API", "notes": ["a API", "o banco", "o deploy"],
     "answers": ["API em Python", "Postgres"], "clash": "e roda tudo no Netlify estatico",
     "explain": "Netlify estatico so entrega assets ao navegador e nao executa Python nem Postgres",
     "resolve_q": "Move API e Postgres para Fly.io/Render ou deixa so o frontend estatico no Netlify?"},
    {"key": "sqlite_multi", "lang": "pt", "idea": "um app de notas", "notes": ["o armazenamento", "a escala", "o deploy"],
     "answers": ["SQLite local", "rodar em tres regioes"], "clash": "sem replicacao entre as regioes",
     "explain": "SQLite local em varias regioes sem replicacao gera divergencia de escrita entre instancias",
     "resolve_q": "Quer um banco compartilhado gerenciado ou replicacao explicita do SQLite?"},
    {"key": "swift_ubuntu", "lang": "pt", "idea": "um app de desktop", "notes": ["a plataforma", "a interface", "o deploy"],
     "answers": ["interface SwiftUI", "servidor Ubuntu"], "clash": "com Metal nativo e sem macOS",
     "explain": "SwiftUI e Metal dependem de macOS/Xcode e nao compilam em Ubuntu headless",
     "resolve_q": "Quer alvo macOS nativo ou interface web/GTK/Qt para rodar no Ubuntu?"},
    {"key": "tauri_pages", "lang": "pt", "idea": "um gerenciador de arquivos", "notes": ["a entrega", "o runtime", "o acesso local"],
     "answers": ["app Tauri", "ler arquivos locais"], "clash": "publicado so no Cloudflare Pages estatico",
     "explain": "Tauri e um binario desktop com acesso ao filesystem, incompativel com hospedagem estatica no navegador",
     "resolve_q": "Quer distribuir o binario Tauri para download ou refazer como app web com upload?"},
    {"key": "cron_pages", "lang": "pt", "idea": "uma rotina de limpeza", "notes": ["a linguagem", "o agendamento", "o host"],
     "answers": ["script Python", "cron a cada 5 min"], "clash": "dentro do GitHub Pages sem actions",
     "explain": "GitHub Pages serve arquivos estaticos e nao executa cron nem processos Python",
     "resolve_q": "Quer rodar o cron em VPS/Fly.io ou usar GitHub Actions agendado?"},
    {"key": "ws_s3", "lang": "pt", "idea": "um chat ao vivo", "notes": ["o tempo real", "o backend", "o host"],
     "answers": ["Socket.io", "Redis Pub/Sub"], "clash": "hospedado so num bucket S3",
     "explain": "S3 entrega arquivos estaticos e nao mantem conexoes WebSocket nem Redis",
     "resolve_q": "Quer Socket.io e Redis em EC2/Fly.io ou um servico realtime gerenciado?"},
    {"key": "cuda_amd", "lang": "pt", "idea": "inferencia local", "notes": ["o modelo", "o runtime", "a GPU"],
     "answers": ["modelo 8B", "engine llama.cpp"], "clash": "com kernels CUDA/TensorRT na RX 7600",
     "explain": "CUDA e TensorRT sao exclusivos de NVIDIA e nao executam em GPU AMD RDNA3",
     "resolve_q": "Quer usar Vulkan/ROCm na RX 7600 ou trocar para uma GPU NVIDIA?"},
    {"key": "e2ee_search", "lang": "pt", "idea": "um app de mensagens", "notes": ["a privacidade", "a busca", "o banco"],
     "answers": ["E2EE zero-knowledge", "PostgreSQL"], "clash": "com busca regex em texto claro no servidor",
     "explain": "com E2EE o servidor nao tem a chave nem o texto claro e nao pode indexar nem buscar",
     "resolve_q": "Quer busca local apos decifrar no cliente ou criptografia gerenciada no servidor?"},
    {"key": "worm_purge", "lang": "pt", "idea": "um sistema de auditoria", "notes": ["a retencao", "o acesso", "a limpeza"],
     "answers": ["tabela WORM imutavel", "linhas de auditoria"], "clash": "com job que apaga linhas com mais de 7 dias",
     "explain": "WORM imutavel probe exclusoes, mas o job de 7 dias exige apagar linhas",
     "resolve_q": "Mantem retencao indefinida ou autoriza exclusao apos 7 dias como excecao explicita?"},
    {"key": "70b_8gb", "lang": "pt", "idea": "um assistente local", "notes": ["o modelo", "a precisao", "o hardware"],
     "answers": ["Llama 70B", "BF16"], "clash": "em 8 GB de VRAM da RX 7600",
     "explain": "70B em BF16 pesa cerca de 140 GB e nao cabe em 8 GB sem quantizacao ou offload",
     "resolve_q": "Quer modelo menor quantizado na VRAM ou 70B em Q4 com offload CPU/RAM?"},
    {"key": "docker_pages", "lang": "pt", "idea": "uma API de pedidos", "notes": ["a linguagem", "o container", "o deploy"],
     "answers": ["API Go", "Docker"], "clash": "rodando o container no GitHub Pages",
     "explain": "GitHub Pages nao executa containers, apenas arquivos estaticos",
     "resolve_q": "Quer publicar a imagem em Fly.io/Render ou reduzir a um frontend estatico?"},
    {"key": "ssr_s3", "lang": "pt", "idea": "um site de noticias", "notes": ["o framework", "o render", "o host"],
     "answers": ["Next.js", "SSR"], "clash": "servido direto de bucket S3 estatico",
     "explain": "SSR exige runtime Node no servidor, enquanto S3 estatico so entrega HTML pre-renderizado",
     "resolve_q": "Quer exportar estatico (SSG) no S3 ou hospedar o Next.js com servidor?"},
    {"key": "webrtc_cam", "lang": "pt", "idea": "uma sala de video", "notes": ["a comunicacao", "o cliente", "as permissoes"],
     "answers": ["WebRTC", "video bidirecional"], "clash": "sem permissao de camera ou microfone",
     "explain": "video bidirecional via WebRTC exige getUserMedia, que depende de camera e microfone",
     "resolve_q": "Quer sala somente leitura/texto ou liberar camera e microfone mediante consentimento?"},
    {"key": "node_fastapi_en", "lang": "en", "idea": "a booking app", "notes": ["the backend language", "the database", "the frontend"],
     "answers": ["backend in Node", "Postgres"], "clash": "but also FastAPI in that same Node backend",
     "explain": "Node.js is JavaScript and FastAPI is Python; they are different runtimes for one service",
     "resolve_q": "Do you want the backend in Node (Express/Fastify) or Python (FastAPI)? Pick one runtime."},
    {"key": "pg_netlify_en", "lang": "en", "idea": "a dashboard with an API", "notes": ["the API", "the database", "the hosting"],
     "answers": ["Python API", "Postgres"], "clash": "all inside Netlify static hosting",
     "explain": "Netlify static hosting serves only browser assets and cannot run Python or Postgres",
     "resolve_q": "Should the API and Postgres move to Fly.io/Render, or should Netlify host only a static frontend?"},
    {"key": "sqlite_multi_en", "lang": "en", "idea": "a notes app", "notes": ["the storage", "the scale", "the deployment"],
     "answers": ["local SQLite", "deployed in three regions"], "clash": "with no replication between regions",
     "explain": "local SQLite in multiple regions without replication causes divergent writes",
     "resolve_q": "Do you want a shared managed database or explicit replication of SQLite?"},
    {"key": "metal_win_en", "lang": "en", "idea": "a compute tool", "notes": ["the language", "the shader platform", "the OS"],
     "answers": ["C++ app", "Metal compute shaders"], "clash": "running natively on Windows with an AMD GPU",
     "explain": "Metal exists only on Apple platforms and does not run on Windows or AMD drivers",
     "resolve_q": "Should we port the shaders to Vulkan/DX12/WebGPU or target macOS?"},
    {"key": "airgap_live_en", "lang": "en", "idea": "a price monitor", "notes": ["the network", "the data source", "the runtime"],
     "answers": ["air-gapped server", "live OpenAI and Binance APIs"], "clash": "with zero external network access",
     "explain": "calling live external APIs is impossible in an air-gapped environment",
     "resolve_q": "Should we allow egress to those APIs or switch to local models and cached data?"},
    {"key": "worm_purge_en", "lang": "en", "idea": "an audit log", "notes": ["the retention", "the integrity", "the cleanup"],
     "answers": ["immutable WORM table", "append-only audit rows"], "clash": "plus a cron job deleting rows older than 7 days",
     "explain": "strict WORM immutability forbids deletion, which the 7-day cron requires",
     "resolve_q": "Keep indefinite WORM retention or allow 7-day TTL deletion as an explicit exception?"},
]


def build_orch_conflict(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(ORCH_CONFLICT):
        lang, idea, notes = spec["lang"], spec["idea"], spec["notes"]
        a0, a1, clash, explain, resolve_q = spec["answers"] + [spec["clash"], spec["explain"], spec["resolve_q"]]
        u1 = (
            f"quero {idea}. ainda nao decidi: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}?"
            if lang == "pt"
            else f"I want {idea}. Still undecided: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}?"
        )
        first = _clarify(
            (f"Turno 1 vago: {idea}; faltam {notes[0]}, {notes[1]}, {notes[2]}. Pergunto os tres." if lang == "pt"
             else f"Turn 1 is vague: {idea}; open: {notes[0]}, {notes[1]}, {notes[2]}. Asking all three."),
            (f"Nao definimos {notes[0]}, {notes[1]} e {notes[2]}." if lang == "pt"
             else f"Open: {notes[0]}, {notes[1]} and {notes[2]}."),
            [{"slot": f"s{i + 1}", "question": _q_from_note(n, lang)} for i, n in enumerate(notes)],
        )
        u2 = f"1) {a0}, 2) {a1}. Mas {clash}."
        draft = (
            f"Registrado: 1) {a0}; 2) {a1}. Porem o turno 2 adicionou {clash}, que conflita com essas escolhas."
            if lang == "pt"
            else f"Noted: 1) {a0}; 2) {a1}. But turn 2 added {clash}, which conflicts with those choices."
        )
        think = (
            f"Turno 2 CONFIRMOU 1) {a0} e 2) {a1}, mas INTRODUZIU UM CONFLITO NOVO: {explain}. "
            f"Nao vou validar a combinacao. Preservo os itens respondidos e pergunto apenas como resolver."
            if lang == "pt"
            else f"Turn 2 CONFIRMED 1) {a0} and 2) {a1}, but INTRODUCED A NEW CONFLICT: {explain}. "
            "I will not rubber-stamp it. I keep the answered items and ask only how to resolve the clash."
        )
        target = _clarify(think, draft, [{"slot": "conflict_resolution", "question": resolve_q}])
        roster_name, roster, _ = _pick_roster(rng, use_ood=(idx % 3 == 0))
        uid = f"s2_orch_conflict_{spec['key']}_{lang}"
        rows.append(_row(uid, "orch_mt_conflict", _orch_messages(roster, [("user", u1), ("assistant", first), ("user", u2)]), target))
    return rows


# ---------------------------------------------------------------------------
# ORCH: 3-turn resolved -> exact-fidelity dispatch (10 scenarios x 2 variants)
# ---------------------------------------------------------------------------
# fields: key, lang, idea, notes[3], answers[3], clash, explain, resolution,
#         goal, scope, done, steps[(task, role, pg, deps)], preserve
ORCH_RESOLVED: list[dict[str, Any]] = [
    {
        "key": "market", "lang": "pt", "idea": "um marketplace de ceramica",
        "notes": ["o nicho", "o front", "a hospedagem"],
        "answers": ["so ceramica de decoracao", "React + Vite", "Netlify estatico"],
        "clash": "back em Node com FastAPI", "explain": "Node e JavaScript e FastAPI e Python",
        "resolution": "backend em Python FastAPI no Fly.io",
        "goal": "Portal de ceramica com catalogo e pedidos.",
        "scope": "Frontend React + Vite no Netlify e API FastAPI no Fly.io.",
        "done": "Portal no ar com catalogo e pedidos funcionando.",
        "steps": [("Construir UI React + Vite para o Netlify", "ui_visual_specialist", 1, []),
                  ("Implementar API FastAPI no Fly.io", "code_implementer", 1, [])],
        "preserve": ["ceramica", "React", "Vite", "Netlify", "FastAPI", "Fly.io"],
    },
    {
        "key": "study", "lang": "pt", "idea": "um app de flashcards",
        "notes": ["o publico", "o formato", "o armazenamento"],
        "answers": ["vestibular de medicina", "multipla escolha com explicacao", "dados locais no dispositivo"],
        "clash": "sincronizar tudo em nuvem sem conta", "explain": "nuvem exige conta e servico remoto",
        "resolution": "sem nuvem: dados apenas no dispositivo",
        "goal": "App de flashcards para vestibular de medicina.",
        "scope": "App local-first com questoes de multipla escolha.",
        "done": "App com questoes e explicacoes salvas no dispositivo.",
        "steps": [("Implementar telas e cadastro de flashcards", "ui_visual_specialist", 1, []),
                  ("Implementar persistencia local e formato de questoes", "code_implementer", 1, [])],
        "preserve": ["flashcards", "vestibular", "medicina", "multipla escolha", "explicacao", "dispositivo"],
    },
    {
        "key": "invoices", "lang": "pt", "idea": "uma API de recibos",
        "notes": ["a linguagem", "o banco", "a cobranca"],
        "answers": ["FastAPI em Python", "PostgreSQL", "por recibo emitido"],
        "clash": "rodar tudo no Netlify estatico", "explain": "Netlify estatico nao executa Python nem Postgres",
        "resolution": "API no Fly.io e Postgres no Neon",
        "goal": "API de recibos com cobranca por emissao.",
        "scope": "FastAPI no Fly.io e Postgres no Neon.",
        "done": "Recibos gerados e cobranca por emissao ativa.",
        "steps": [("Implementar endpoints FastAPI e cobranca por recibo", "code_implementer", 1, []),
                  ("Configurar schema Postgres no Neon", "code_implementer", 2, [1])],
        "preserve": ["recibos", "FastAPI", "PostgreSQL", "Neon", "Fly.io"],
    },
    {
        "key": "greenhouse", "lang": "pt", "idea": "um painel de estufa",
        "notes": ["a fonte", "o painel", "o alerta"],
        "answers": ["sensor MQTT local", "Vue", "Telegram"],
        "clash": "dados tambem em nuvem paga", "explain": "nuvem paga exige conta e egress fora do escopo local",
        "resolution": "sem nuvem: MQTT local e alerta Telegram",
        "goal": "Painel local de clima para estufa.",
        "scope": "Frontend Vue, ingestao MQTT e alerta Telegram.",
        "done": "Telemetria local no painel com alertas no Telegram.",
        "steps": [("Construir painel Vue de telemetria", "ui_visual_specialist", 1, []),
                  ("Implementar ingestao MQTT e alertas Telegram", "code_implementer", 1, [])],
        "preserve": ["estufa", "MQTT", "Vue", "Telegram"],
    },
    {
        "key": "gallery", "lang": "pt", "idea": "uma galeria de fotos",
        "notes": ["upload", "hospedagem", "acesso"],
        "answers": ["upload pelo navegador", "Cloudflare Pages", "senha por cliente"],
        "clash": "acesso publico sem senha", "explain": "publico sem senha conflita com area protegida",
        "resolution": "area protegida por senha por cliente",
        "goal": "Galeria de fotos por cliente.",
        "scope": "Upload no navegador, Cloudflare Pages e login por cliente.",
        "done": "Clientes enviam e veem fotos em area protegida.",
        "steps": [("Construir UI de upload e galeria", "ui_visual_specialist", 1, []),
                  ("Implementar autenticacao por cliente e storage", "code_implementer", 1, [])],
        "preserve": ["fotos", "upload", "Cloudflare Pages", "senha"],
    },
    {
        "key": "aiportal", "lang": "pt", "idea": "um portal de modelos de IA",
        "notes": ["o catalogo", "o pagamento", "a API"],
        "answers": ["catalogo GGUF com benchmarks", "Stripe", "Rust Axum"],
        "clash": "checkout no frontend sem backend", "explain": "validar webhook Stripe exige servidor",
        "resolution": "backend Axum no Fly.io processa webhooks",
        "goal": "Portal de venda de modelos GGUF.",
        "scope": "Frontend estatico e API Rust Axum no Fly.io.",
        "done": "Catalogo, checkout Stripe e webhooks funcionando.",
        "steps": [("Construir catalogo e UI de checkout", "ui_visual_specialist", 1, []),
                  ("Implementar API Axum, Stripe e webhooks", "code_implementer", 1, [])],
        "preserve": ["GGUF", "benchmarks", "Stripe", "Axum", "Fly.io", "webhooks"],
    },
    {
        "key": "reports", "lang": "pt", "idea": "um gerador de relatorios",
        "notes": ["a origem", "o formato", "a entrega"],
        "answers": ["CSV local", "PDF", "email toda segunda"],
        "clash": "enviar por WhatsApp tambem", "explain": "segundo canal exigiria integracao extra nao pedida",
        "resolution": "apenas email, sem WhatsApp",
        "goal": "Relatorio semanal em PDF a partir de CSV.",
        "scope": "Leitura de CSV local e geracao de PDF.",
        "done": "PDF enviado por email toda segunda.",
        "steps": [("Implementar leitura CSV e geracao PDF", "code_implementer", 1, []),
                  ("Agendar envio por email toda segunda", "code_implementer", 2, [1])],
        "preserve": ["CSV", "PDF", "email", "segunda"],
    },
    {
        "key": "shortener", "lang": "en", "idea": "a link shortener",
        "notes": ["the storage", "the framework", "the billing"],
        "answers": ["SQLite", "SvelteKit", "monthly plan"],
        "clash": "click analytics only in memory", "explain": "in-memory analytics vanish on restart",
        "resolution": "persist clicks in SQLite",
        "goal": "Link shortener with persisted click analytics.",
        "scope": "SvelteKit app with SQLite and monthly billing.",
        "done": "Short links and click counts survive restarts.",
        "steps": [("Build SvelteKit UI for links and stats", "ui_visual_specialist", 1, []),
                  ("Implement SQLite redirects and click tracking", "code_implementer", 1, [])],
        "preserve": ["SQLite", "SvelteKit", "click", "monthly"],
    },
    {
        "key": "pdfgen", "lang": "en", "idea": "a PDF invoice tool",
        "notes": ["the template", "the delivery", "the language"],
        "answers": ["HTML templates", "browser download", "English only"],
        "clash": "also auto-sync to Google Drive", "explain": "Drive sync adds a cloud dependency not agreed before",
        "resolution": "no Drive sync: browser download only",
        "goal": "PDF invoice tool with HTML templates.",
        "scope": "Browser-side PDF generation, English only.",
        "done": "Users download PDF invoices from the browser.",
        "steps": [("Build the invoice form and preview UI", "ui_visual_specialist", 1, []),
                  ("Implement HTML-to-PDF generation", "code_implementer", 1, [])],
        "preserve": ["HTML", "PDF", "browser", "English", "Drive"],
    },
    {
        "key": "reading", "lang": "en", "idea": "a reading-list app",
        "notes": ["the platform", "the sync", "the source"],
        "answers": ["web app", "local-first", "manual URLs"],
        "clash": "automatic RSS ingest in the cloud", "explain": "cloud RSS ingest breaks local-first and needs a server",
        "resolution": "keep manual URLs, no cloud sync",
        "goal": "Local-first reading-list web app.",
        "scope": "Web UI with manual URL entry and local storage.",
        "done": "Saved links persist locally without an account.",
        "steps": [("Build the web UI for saved articles", "ui_visual_specialist", 1, []),
                  ("Implement local persistence and URL entry", "code_implementer", 1, [])],
        "preserve": ["local-first", "web", "manual", "URLs"],
    },
]


def build_orch_resolved(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in ORCH_RESOLVED:
        lang, idea, notes, answers = spec["lang"], spec["idea"], spec["notes"], spec["answers"]
        for variant, second in enumerate(((0, 2), (0, 1))):
            roster_name, roster, role_map = _pick_roster(rng, use_ood=(variant == 1 and lang == "pt"))
            u1 = (
                f"quero {idea}. nao decidi: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}?"
                if lang == "pt"
                else f"I want {idea}. Undecided: 1) {notes[0]}? 2) {notes[1]}? 3) {notes[2]}?"
            )
            a1 = _clarify(
                (f"Turno 1 vago: {idea}; faltam {notes[0]}, {notes[1]}, {notes[2]}." if lang == "pt"
                 else f"Turn 1 vague: {idea}; open: {notes[0]}, {notes[1]}, {notes[2]}."),
                (f"Nada definido ainda sobre {notes[0]}, {notes[1]}, {notes[2]}." if lang == "pt"
                 else f"Nothing decided yet about {notes[0]}, {notes[1]}, {notes[2]}."),
                [{"slot": f"s{i + 1}", "question": _q_from_note(n, lang)} for i, n in enumerate(notes)],
            )
            chosen2 = [answers[i] for i in second]
            chosen2_txt = ", ".join(f"{i + 1}) {answers[i]}" for i in second)
            u2 = chosen2_txt + (f". Mas {spec['clash']}." if lang == "pt" else f". But {spec['clash']}.")
            left = [i for i in range(3) if i not in second]
            a2 = _clarify(
                (f"Turno 2 confirmou {'; '.join(chosen2)} e trouxe conflito: {spec['explain']}. "
                 f"Preservo esses itens e nao os repito. Falta {notes[left[0]]} e a resolucao." if lang == "pt"
                 else f"Turn 2 confirmed {'; '.join(chosen2)} and added a conflict: {spec['explain']}. "
                 f"I keep those items without repeating them. Open: {notes[left[0]]} and the resolution."),
                (f"Registrado: {'; '.join(chosen2)}. Conflito: {spec['clash']}." if lang == "pt"
                 else f"Noted: {'; '.join(chosen2)}. Conflict: {spec['clash']}."),
                [{"slot": "conflict_resolution", "question": ("Como resolve isso?" if lang == "pt" else "How do you want to resolve it?")},
                 {"slot": "last_slot", "question": _q_from_note(notes[left[0]], lang)}],
            )
            u3 = (
                f"{left[0] + 1}) {answers[left[0]]}. Sobre o conflito: {spec['resolution']}. Pode seguir."
                if lang == "pt"
                else f"{left[0] + 1}) {answers[left[0]]}. On the conflict: {spec['resolution']}. Go ahead."
            )
            constraints = [answers[0], answers[1], answers[2], spec["resolution"]]
            plan = []
            for step_id, (task, abstract_role, pg, deps) in enumerate(spec["steps"], start=1):
                plan.append({
                    "step_id": step_id,
                    "task": task,
                    "agent_role": role_map[abstract_role],
                    "parallel_group": pg,
                    "depends_on": deps,
                    "reason": ("Tarefa independente." if pg == 1 and not deps else "Depende da etapa anterior."),
                })
            target_obj = {
                "mode": "dispatch",
                "structured_brief": {
                    "goal": spec["goal"],
                    "scope": spec["scope"],
                    "constraints": constraints,
                    "done_criteria": spec["done"],
                },
                "plan": plan,
            }
            think = (
                f"Turnos 1 a 3 fechados. Preservo verbatim: {'; '.join(constraints)}. "
                f"Sem conflito restante e sem escopo extra. Modo dispatch com {len(plan)} passo(s), grupos e papeis exatos."
                if lang == "pt"
                else f"Turns 1-3 are closed. Preserving verbatim: {'; '.join(constraints)}. "
                "No remaining conflict and no extra scope. Dispatch with exact groups and roles."
            )
            target = _target(think, target_obj)
            uid = f"s2_orch_resolved_{spec['key']}_{lang}_{variant}"
            rows.append(_row(uid, "orch_mt_resolved", _orch_messages(
                roster,
                [("user", u1), ("assistant", a1), ("user", u2), ("assistant", a2), ("user", u3)],
            ), target))
    return rows


# ---------------------------------------------------------------------------
# CHAT: natural assistant, no JSON contract (45 rows)
# ---------------------------------------------------------------------------
CHAT_OPEN: list[dict[str, Any]] = [
    {"key": "ai_site", "lang": "pt", "idea": "quero fazer um site de venda de modelos de IA",
     "qs": ["qual e o nicho e o publico: pesquisadores, devs ou empresas?", "voce quer vender modelos proprios ou catalogo de terceiros?", "vai usar stack propria (React + API) ou plataforma pronta (Shopify/Gumroad)?"]},
    {"key": "study_app", "lang": "pt", "idea": "quero criar um app de estudos",
     "qs": ["publico alvo e vestibular, concurso ou faculdade?", "formato: flashcards, simulados ou resumos?", "quer app local, web com conta ou sincronizacao entre dispositivos?"]},
    {"key": "pdf_tools", "lang": "pt", "idea": "quero montar uma ferramenta para extrair dados de PDFs",
     "qs": ["os PDFs tem texto selecionavel ou sao scans que exigem OCR?", "quais campos exatos extrair e em que volume?", "a saida deve ser CSV, XLSX ou integrada a um banco?"]},
    {"key": "home_lab", "lang": "pt", "idea": "quero montar um servidor caseiro para rodar meus modelos",
     "qs": ["qual hardware e VRAM/RAM voce tem hoje?", "prioriza velocidade de decode ou contexto longo?", "quer interface OpenAI-compatible para todos os apps?"]},
    {"key": "job_scraper", "lang": "pt", "idea": "quero um coletor de vagas pra acompanhar todo dia",
     "qs": ["quais sites ou APIs de vagas entram na coleta?", "filtros por cargo, stack e regiao importam?", "onde entregar: CSV local, painel web ou alerta no Telegram?"]},
    {"key": "photo_site", "lang": "pt", "idea": "quero um site para vender minhas fotos",
     "qs": ["vende licenca digital, impressoes ou ambos?", "quer checkout proprio ou Stripe/Payhip?", "hospedagem estatica ou backend com area de cliente?"]},
    {"key": "notes_app", "lang": "pt", "idea": "quero um app de notas com busca rapida",
     "qs": ["as notas ficam locais ou precisam sincronizar?", "busca lexical full-text ou semantica por embeddings?", "quer markdown com links ou editor WYSIWYG?"]},
    {"key": "ci_speed", "lang": "pt", "idea": "quero acelerar nossa CI que demora 18 minutos por PR",
     "qs": ["qual plataforma: GitHub Actions, GitLab CI ou outro?", "qual etapa consome mais tempo: install, Docker build ou testes?", "pode paralelizar jobs e cachear dependencias?"]},
    {"key": "ai_site_en", "lang": "en", "idea": "I want to build a site selling AI models",
     "qs": ["who is the buyer: researchers, indie devs or companies?", "are the models yours or a curated third-party catalog?", "custom React + API stack or a ready platform like Gumroad?"]},
    {"key": "study_en", "lang": "en", "idea": "I want to create a study app",
     "qs": ["is the audience exam prep, certifications or university?", "format: flashcards, timed quizzes or summaries?", "local-first, web account or sync across devices?"]},
    {"key": "reading_en", "lang": "en", "idea": "I want an app to save tech articles for later",
     "qs": ["which platform: web, mobile or desktop?", "manual links or automatic RSS import?", "local-only storage or cross-device sync?"]},
    {"key": "bench_en", "lang": "en", "idea": "I want a dashboard to benchmark my local models",
     "qs": ["which runtime: llama.cpp, vLLM or Ollama?", "metrics: decode tok/s, prefill tok/s, TTFT or all?", "single machine or multi-GPU comparisons?"]},
]

CHAT_CONFLICT: list[dict[str, Any]] = [
    {"key": "node_fastapi", "lang": "pt", "idea": "um app de agendamento",
     "choices": ["frontend em React", "backend em Node", "banco PostgreSQL"],
     "clash": "alias o backend em Node roda FastAPI",
     "explain": "Node.js e JavaScript e FastAPI e Python: nao e o mesmo runtime de servico",
     "fixes": ["manter Node e trocar FastAPI por Express/Fastify", "manter FastAPI e usar Python no backend, deixando so React no front"],
     "open_q": "qual dos dois runtimes prefere para o backend?"},
    {"key": "netlify_pg", "lang": "pt", "idea": "um painel com API e banco",
     "choices": ["frontend React no Netlify", "API Python", "banco Postgres"],
     "clash": "quero a API e o Postgres dentro do Netlify estatico",
     "explain": "Netlify estatico entrega apenas arquivos ao navegador e nao executa Python nem Postgres",
     "fixes": ["deixar so o React no Netlify e subir API + Postgres em Fly.io/Neon", "mudar o projeto inteiro para uma plataforma com backend, como Render"],
     "open_q": "quer manter o frontend no Netlify ou migrar tudo?"},
    {"key": "sqlite_multi", "lang": "pt", "idea": "um app de notas compartilhado",
     "choices": ["SQLite local", "tres regioes", "sem conta de usuario"],
     "clash": "e o SQLite local escala para as tres regioes sem replicacao",
     "explain": "sem replicacao, cada regiao grava um estado diferente e os dados divergem",
     "fixes": ["trocar por um banco gerenciado compartilhado (Supabase/Neon)", "manter SQLite e implementar replicacao explicita com sincronizacao"],
     "open_q": "prefere banco gerenciado ou replicacao do SQLite?"},
    {"key": "swift_ubuntu", "lang": "pt", "idea": "uma interface desktop",
     "choices": ["SwiftUI", "Apple Metal", "deploy em Ubuntu headless"],
     "clash": "compilar e rodar isso nativamente no Ubuntu sem macOS",
     "explain": "SwiftUI e Metal existem so no ecossistema Apple e nao compilam em Linux",
     "fixes": ["alvo macOS nativo com Xcode", "reimplementar a interface em React/GTK/Qt para Ubuntu"],
     "open_q": "o alvo final e macOS ou Ubuntu?"},
    {"key": "heavy_llm_netlify", "lang": "pt", "idea": "um site com inferencia de LLM local pesada",
     "choices": ["React + Supabase", "Netlify para hospedar", "modelo proprio de 8B"],
     "clash": "e quero a inferencia do modelo rodando junto no Netlify",
     "explain": "Netlify estatico nao tem GPU nem runtime para inferencia de modelo proprio; Supabase e só banco/auth",
     "fixes": ["chamar uma API de inferencia em GPU separada (RunPod/Fly.io GPU) pelo React", "trocar o modelo proprio por uma API gerenciada (OpenAI/Groq) e manter so frontend no Netlify"],
     "open_q": "quer GPU propria dedicada ou API gerenciada de inferencia?"},
    {"key": "webrtc_no_cam", "lang": "pt", "idea": "uma sala de videochamada",
     "choices": ["WebRTC", "video bidirecional", "sem permissoes de camera"],
     "clash": "mas ninguem deve autorizar camera ou microfone",
     "explain": "getUserMedia exige consentimento explicito de camera e microfone para publicar video",
     "fixes": ["sala somente leitura/texto, sem publicar midia", "pedir camera/microfone apenas ao participante que quiser transmitir"],
     "open_q": "a sala e somente para assistir ou tambem para transmitir?"},
    {"key": "worm_purge", "lang": "pt", "idea": "um log de auditoria",
     "choices": ["tabela WORM imutavel", "append-only", "limpeza automatica"],
     "clash": "com um cron que apaga tudo com mais de 7 dias",
     "explain": "imutabilidade WORM probe exclusao, mas o cron de 7 dias exige apagar linhas",
     "fixes": ["manter WORM indefinido e arquivar em storage frio", "permitir TTL de 7 dias como excecao explicita a imutabilidade"],
     "open_q": "retencao indefinida ou TTL de 7 dias?"},
    {"key": "e2ee_sql", "lang": "pt", "idea": "um app de mensagens privadas",
     "choices": ["E2EE zero-knowledge", "Postgres", "busca rapida"],
     "clash": "e buscar por regex no texto claro direto no Postgres",
     "explain": "com E2EE o servidor nao tem chave nem plaintext e nao pode indexar o conteudo",
     "fixes": ["buscar localmente no cliente depois de decifrar", "abrir mao do zero-knowledge e usar criptografia em repouso no servidor"],
     "open_q": "prefere busca no cliente ou criptografia gerenciada?"},
    {"key": "node_fastapi_en", "lang": "en", "idea": "a booking app",
     "choices": ["React frontend", "Node backend", "Postgres database"],
     "clash": "but the Node backend also runs FastAPI",
     "explain": "Node.js is JavaScript while FastAPI is Python; one service cannot be both runtimes",
     "fixes": ["keep Node and use Express/Fastify instead of FastAPI", "keep FastAPI with a Python backend and leave React only on the frontend"],
     "open_q": "which runtime should the backend use?"},
    {"key": "netlify_pg_en", "lang": "en", "idea": "a dashboard with API and database",
     "choices": ["React on Netlify", "Python API", "Postgres"],
     "clash": "and I want the API and Postgres inside static Netlify",
     "explain": "static Netlify only serves browser files and cannot run Python or Postgres",
     "fixes": ["keep React on Netlify and move the API + Postgres to Fly.io/Neon", "move the whole app to a platform with a backend such as Render"],
     "open_q": "keep the frontend on Netlify or migrate everything?"},
    {"key": "sqlite_multi_en", "lang": "en", "idea": "a shared notes app",
     "choices": ["local SQLite", "three regions", "no user accounts"],
     "clash": "and local SQLite scales to all regions without replication",
     "explain": "without replication each region writes a different state and the data diverges",
     "fixes": ["switch to a managed shared database (Supabase/Neon)", "keep SQLite and add explicit replication with synchronization"],
     "open_q": "managed database or SQLite replication?"},
    {"key": "metal_win_en", "lang": "en", "idea": "a GPU compute utility",
     "choices": ["C++ app", "Metal shaders", "Windows + AMD GPU"],
     "clash": "running the Metal shaders natively on that setup",
     "explain": "Metal only exists on Apple platforms and has no Windows or AMD driver support",
     "fixes": ["port shaders to Vulkan or DX12", "target macOS with Metal and keep C++ for the host app"],
     "open_q": "is the final target Windows or macOS?"},
]

CHAT_UNDECIDED: list[dict[str, Any]] = [
    {"key": "ai_site", "lang": "pt", "idea": "site de venda de modelos de IA", "options": "Gumroad ou stack propria React + Stripe",
     "rec": "Gumroad primeiro, com React + Stripe depois", "why": "valida a demanda sem infra de checkout e webhooks no inicio",
     "tradeoffs": ["Gumroad cobra taxa e limita o design", "stack propria da controle total mas exige manter pagamentos e webhooks"]},
    {"key": "study_app", "lang": "pt", "idea": "app de estudos", "options": "local-first ou web com conta",
     "rec": "local-first com sync opcional depois", "why": "o valor esta em resolver questoes rapido, sem friccao de cadastro",
     "tradeoffs": ["local-first complica sincronizacao futura", "web com conta entrega analytics mas cria barreira de entrada"]},
    {"key": "rag_store", "lang": "pt", "idea": "busca para meu dataset de texto", "options": "SQLite FTS5 ou embeddings com pgvector",
     "rec": "SQLite FTS5 primeiro", "why": "e determinístico, barato e resolve busca lexical sem custo de embedding",
     "tradeoffs": ["FTS5 nao entende sinonimos", "pgvector exige servico de embedding e reindexacao"]},
    {"key": "quant", "lang": "pt", "idea": "quantizacao de um modelo 8B para casa", "options": "Q4_K_M ou Q8_0",
     "rec": "Q4_K_M em llama.cpp Vulkan", "why": "cabe na VRAM e deixa contexto maior com perda pequena",
     "tradeoffs": ["Q4 perde um pouco de qualidade em tarefas sensiveis", "Q8 e mais fiel mas ocupa o dobro da memoria"]},
    {"key": "deploy", "lang": "pt", "idea": "deploy de uma API Python", "options": "Fly.io ou VPS Hetzner",
     "rec": "Fly.io para comecar", "why": "deploy rapido e sem gerenciar sistema operacional",
     "tradeoffs": ["Fly.io tem custo maior por hora", "VPS da controle total mas exige atualizacoes e backup manuais"]},
    {"key": "frontend", "lang": "pt", "idea": "frontend do painel", "options": "React + Vite ou SvelteKit",
     "rec": "React + Vite", "why": "ecosistema maior e contratação mais facil para manter",
     "tradeoffs": ["React tem mais boilerplate", "SvelteKit e mais enxuto mas tem menos libs prontas"]},
    {"key": "hosting", "lang": "pt", "idea": "hospedagem do site estatico", "options": "Netlify ou Cloudflare Pages",
     "rec": "Cloudflare Pages", "why": "limite generoso e integracao simples com Workers",
     "tradeoffs": ["Cloudflare tem curva de configuracao de Workers", "Netlify e mais simples para editar por interface"]},
    {"key": "ai_site_en", "lang": "en", "idea": "site selling AI models", "options": "Gumroad or a custom React + Stripe stack",
     "rec": "Gumroad first, custom React + Stripe later", "why": "validates demand without building checkout and webhooks up front",
     "tradeoffs": ["Gumroad charges fees and limits the design", "a custom stack gives full control but requires maintaining payments"]},
    {"key": "study_en", "lang": "en", "idea": "study app", "options": "local-first or web with accounts",
     "rec": "local-first with optional sync later", "why": "the value is fast practice with no signup friction",
     "tradeoffs": ["local-first complicates future sync", "web accounts add analytics but raise the entry barrier"]},
    {"key": "quant_en", "lang": "en", "idea": "quantizing an 8B model for home use", "options": "Q4_K_M or Q8_0",
     "rec": "Q4_K_M with llama.cpp Vulkan", "why": "fits VRAM and leaves room for a longer context with a small quality loss",
     "tradeoffs": ["Q4 loses a little quality on sensitive tasks", "Q8 is more faithful but uses twice the memory"]},
]

CHAT_PLAN: list[dict[str, Any]] = [
    {"key": "ai_site", "lang": "pt", "idea": "site de venda de modelos de IA",
     "choices": ["nicho de modelos GGUF", "catalogo proprio", "React + Vite no front"],
     "clash": "back em Node com FastAPI", "explain": "Node e JS e FastAPI e Python, nao da para ser o mesmo servico",
     "resolution": "back em Python FastAPI no Fly.io",
     "steps": ["montar o catalogo e as paginas de modelo em React + Vite", "implementar a API FastAPI no Fly.io com busca e checkout", "integrar o front a API e validar o fluxo de compra"]},
    {"key": "study", "lang": "pt", "idea": "app de estudos",
     "choices": ["vestibular de medicina", "multipla escolha com explicacao", "dados salvos no celular"],
     "clash": "sincronizar em nuvem sem conta", "explain": "nuvem sem conta nao identifica de quem sao os dados",
     "resolution": "sem nuvem, tudo local no celular",
     "steps": ["desenhar telas de questoes e revisao", "implementar persistencia local no dispositivo", "gerar as primeiras questoes com explicacao"]},
    {"key": "pdf", "lang": "pt", "idea": "ferramenta de extracao de PDFs",
     "choices": ["PDFs com texto selecionavel", "colunas CNPJ, data e valor", "saida XLSX"],
     "clash": "processar tudo em memoria num container de 2 GB", "explain": "o volume de PDFs estoura 2 GB de RAM sem streaming",
     "resolution": "processamento em lotes com streaming",
     "steps": ["implementar leitura de PDF em lotes", "extrair e validar CNPJ, data e valor", "exportar cada lote para XLSX"]},
    {"key": "lab", "lang": "pt", "idea": "servidor caseiro de modelos",
     "choices": ["RX 7600 com 8 GB", "llama.cpp Vulkan", "modelo 8B em Q4_K_M"],
     "clash": "rodar 70B em BF16 na mesma placa", "explain": "70B em BF16 nao cabe em 8 GB de VRAM",
     "resolution": "manter o 8B em Q4_K_M",
     "steps": ["configurar llama-server Vulkan com contexto de 8192", "baixar e validar o GGUF 8B Q4_K_M", "medir tok/s de prefill e decode"]},
    {"key": "scraper", "lang": "pt", "idea": "coletor de vagas",
     "choices": ["vagas remotas de engenharia", "alerta no Telegram", "execucao diaria"],
     "clash": "mandar email tambem para todo mundo", "explain": "segundo canal exigiria lista e consentimento extra",
     "resolution": "apenas Telegram",
     "steps": ["implementar coleta das fontes de vagas", "filtrar vagas remotas de engenharia", "enviar o resumo diario no Telegram"]},
    {"key": "photos", "lang": "pt", "idea": "site de venda de fotos",
     "choices": ["licencas digitais", "checkout via Stripe", "galeria no Cloudflare Pages"],
     "clash": "entregar as fotos direto do bucket publico", "explain": "bucket publico permite download sem pagamento",
     "resolution": "entrega por link assinado apos o pagamento",
     "steps": ["montar galeria no Cloudflare Pages", "integrar checkout Stripe por licenca", "gerar links assinados apos pagamento"]},
    {"key": "notes", "lang": "pt", "idea": "app de notas com busca",
     "choices": ["notas locais", "markdown com links", "busca full-text"],
     "clash": "busca semantica com embeddings na nuvem", "explain": "embeddings na nuvem quebram a regra de dados locais",
     "resolution": "busca full-text local com FTS5",
     "steps": ["implementar editor markdown com links", "criar indice FTS5 local", "ligar a busca a interface"]},
    {"key": "ci", "lang": "pt", "idea": "acelerar a CI de 18 minutos",
     "choices": ["GitHub Actions", "gargalo no Docker build", "cache de dependencias"],
     "clash": "rodar testes E2E em todas as etapas", "explain": "E2E em cada etapa repete trabalho e aumenta o tempo total",
     "resolution": "E2E apenas uma vez por PR",
     "steps": ["adicionar cache de dependencias no workflow", "paralelizar o build Docker por camada", "mover E2E para um job unico por PR"]},
    {"key": "ai_site_en", "lang": "en", "idea": "site selling AI models",
     "choices": ["GGUF models niche", "own catalog", "React + Vite frontend"],
     "clash": "backend in Node with FastAPI", "explain": "Node is JS and FastAPI is Python, not one runtime",
     "resolution": "Python FastAPI backend on Fly.io",
     "steps": ["build the model catalog UI in React + Vite", "implement the FastAPI backend on Fly.io", "wire checkout into the catalog"]},
    {"key": "study_en", "lang": "en", "idea": "study app",
     "choices": ["exam prep audience", "multiple choice with explanations", "data on device"],
     "clash": "sync everything to the cloud with no account", "explain": "cloud sync without an account cannot identify whose data it is",
     "resolution": "local-only storage on the device",
     "steps": ["design quiz and review screens", "implement local persistence", "seed the first questions with explanations"]},
    {"key": "reading_en", "lang": "en", "idea": "reading-list app",
     "choices": ["web app", "manual URLs", "local-first storage"],
     "clash": "automatic cloud RSS ingest", "explain": "cloud RSS ingest breaks local-first and needs a server",
     "resolution": "manual URLs only, no cloud sync",
     "steps": ["build the web UI for saved links", "implement local storage", "add URL entry and tagging"]},
]


def _chat_qs(qs: list[str], lang: str) -> str:
    head = "Antes de montar qualquer guia, preciso de 3 respostas:" if lang == "pt" else "Before writing a guide, I need 3 answers:"
    return head + "\n" + "\n".join(f"{i + 1}) {q}" for i, q in enumerate(qs))


def build_chat_rows(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CHAT_OPEN:
        lang, idea, qs = spec["lang"], spec["idea"], spec["qs"]
        think = (
            f"Ideia ampla: {idea}. Um guiao generico e longo nao ajudaria; falta saber nicho, escopo e stack. "
            "Vou perguntar tres pontos de alto impacto e nunca repetir essas perguntas depois."
            if lang == "pt"
            else f"Broad idea: {idea}. A generic 500-token guide would not help; the missing pieces are niche, scope and stack. "
            "I will ask three sharp questions and never repeat them later."
        )
        uid = f"s2_chat_open_{spec['key']}_{lang}"
        rows.append(_row(uid, "chat_mt_open", _chat_messages(lang, rng, [("user", idea)]),
                         _target(think, answer=_chat_qs(qs, lang))))

    for idx, spec in enumerate(CHAT_CONFLICT):
        lang, idea, choices = spec["lang"], spec["idea"], spec["choices"]
        chosen = "; ".join(f"{i + 1}) {c}" for i, c in enumerate(choices))
        qs = [f"qual e o publico de {idea}?" if lang == "pt" else f"who is the audience for {idea}?",
              f"qual escopo inicial de {idea}?" if lang == "pt" else f"what is the initial scope of {idea}?",
              f"qual stack prefere para {idea}?" if lang == "pt" else f"which stack do you prefer for {idea}?"]
        first = _target(
            (f"Turno 1 amplo sobre {idea}; vou perguntar publico, escopo e stack." if lang == "pt"
             else f"Turn 1 is broad about {idea}; asking audience, scope and stack."),
            answer=_chat_qs(qs, lang),
        )
        u2 = chosen + (f". Mas {spec['clash']}." if lang == "pt" else f". But {spec['clash']}.")
        think = (
            f"Turno 2 confirmou {chosen}. CONFLITO NOVO: {spec['explain']}. Nao vou aceitar a combinacao: "
            "confirmo os pontos aprovados, aponto o problema, sugiro duas saidas e pergunto so o que falta."
            if lang == "pt"
            else f"Turn 2 confirmed {chosen}. NEW CONFLICT: {spec['explain']}. I will not rubber-stamp it: "
            "I confirm the approved points, flag the exact gap, suggest two fixes and ask only what is still open."
        )
        answer = (
            f"Anotado: {chosen}. O problema e {spec['clash']}: {spec['explain']}. Duas saidas limpas:\n"
            f"- {spec['fixes'][0]}\n- {spec['fixes'][1]}\nFalta saber: {spec['open_q']}"
            if lang == "pt"
            else f"Noted: {chosen}. The issue is {spec['clash']}: {spec['explain']}. Two clean fixes:\n"
            f"- {spec['fixes'][0]}\n- {spec['fixes'][1]}\nStill open: {spec['open_q']}"
        )
        uid = f"s2_chat_conflict_{spec['key']}_{lang}"
        rows.append(_row(uid, "chat_mt_conflict", _chat_messages(
            lang, rng, [("user", idea), ("assistant", first), ("user", u2)]
        ), _target(think, answer=answer)))

    for spec in CHAT_UNDECIDED:
        lang, idea = spec["lang"], spec["idea"]
        u1 = f"quero fazer {idea}" if lang == "pt" else f"I want to build {idea}"
        first = _target(
            ("Turno 1 vago; perguntei publico, escopo e stack." if lang == "pt" else "Turn 1 was vague; I asked audience, scope and stack."),
            answer=("Publico, escopo e stack?" if lang == "pt" else "Audience, scope and stack?"),
        )
        u2 = (
            f"ainda nao decidi, me ajuda a escolher entre {spec['options']} para {idea}"
            if lang == "pt"
            else f"I still have not decided, help me choose between {spec['options']} for {idea}"
        )
        think = (
            f"O usuario nao decidiu entre {spec['options']}. Nao vou repetir perguntas: dou uma recomendacao "
            "clara com trade-offs reais e deixo a decisao com ele."
            if lang == "pt"
            else f"The user is torn between {spec['options']}. No repeat loop: give one opinionated recommendation "
            "with real trade-offs and leave the choice with them."
        )
        answer = (
            f"Eu iria de {spec['rec']}. {spec['why']}\nTrade-offs:\n- {spec['tradeoffs'][0]}\n- {spec['tradeoffs'][1]}\n"
            "Se discordar, diga que eu ajusto o plano."
            if lang == "pt"
            else f"I would go with {spec['rec']}. {spec['why']}\nTrade-offs:\n- {spec['tradeoffs'][0]}\n- {spec['tradeoffs'][1]}\n"
            "If you disagree, tell me and I will adjust the plan."
        )
        uid = f"s2_chat_undecided_{spec['key']}_{lang}"
        rows.append(_row(uid, "chat_mt_undecided", _chat_messages(
            lang, rng, [("user", u1), ("assistant", first), ("user", u2)]
        ), _target(think, answer=answer)))

    for spec in CHAT_PLAN:
        lang, idea, choices = spec["lang"], spec["idea"], spec["choices"]
        chosen = "; ".join(f"{i + 1}) {c}" for i, c in enumerate(choices))
        u1 = f"quero montar {idea}, me ajuda a pensar" if lang == "pt" else f"I want to build {idea}, help me think it through"
        first_qs = [
            f"qual e o publico e o nicho de {idea}?" if lang == "pt" else f"who is the audience and niche for {idea}?",
            f"qual escopo e stack para {idea}?" if lang == "pt" else f"what scope and stack for {idea}?",
            f"como pretende entregar {idea}?" if lang == "pt" else f"how will you deliver {idea}?",
        ]
        first = _target(("Perguntas de publico, escopo e stack." if lang == "pt" else "Questions about audience, scope and stack."),
                        answer=_chat_qs(first_qs, lang))
        u2 = chosen + (f". Mas {spec['clash']}." if lang == "pt" else f". But {spec['clash']}.")
        second = _target(
            (f"Turno 2 trouxe {spec['explain']}; aponto o conflito e peco a escolha final." if lang == "pt"
             else f"Turn 2 added {spec['explain']}; flagging the conflict and asking for the final call."),
            answer=(
                f"Essas tres choices estao anotadas. O conflito e {spec['clash']}: {spec['explain']}. "
                f"Saidas: (1) ajustar; (2) manter. Qual prefere?" if lang == "pt"
                else f"Those three choices are noted. The conflict is {spec['clash']}: {spec['explain']}. "
                "Options: (1) adjust, or (2) keep it. Which do you prefer?"
            ),
        )
        u3 = (
            f"Sobre o conflito: {spec['resolution']}. Pode seguir com essas tres escolhas."
            if lang == "pt"
            else f"On the conflict: {spec['resolution']}. Go ahead with those three choices."
        )
        # Derive the preserved constraints straight from the user turns: every
        # detail confirmed in Turns 1-3 is carried over verbatim, nothing extra.
        constraints = list(choices) + [spec["resolution"]]
        think = (
            f"Turnos 1 a 3 fechados. Preservo: {'; '.join(constraints)}. "
            "Sem perguntas repetidas e sem requisitos inventados."
            if lang == "pt"
            else f"Turns 1-3 are closed. Preserving: {'; '.join(constraints)}. "
            "No repeated questions and no invented requirements."
        )
        answer = (
            "Plano de execucao:\n" + "\n".join(f"{i + 1}) {s}" for i, s in enumerate(spec["steps"]))
            + "\nRestricoes mantidas: " + "; ".join(constraints)
            if lang == "pt"
            else "Execution plan:\n" + "\n".join(f"{i + 1}) {s}" for i, s in enumerate(spec["steps"]))
            + "\nConstraints preserved: " + "; ".join(constraints)
        )
        uid = f"s2_chat_plan_{spec['key']}_{lang}"
        rows.append(_row(uid, "chat_mt_plan", _chat_messages(
            lang, rng, [("user", u1), ("assistant", first), ("user", u2), ("assistant", second), ("user", u3)]
        ), _target(think, answer=answer)))
    return rows


# ---------------------------------------------------------------------------
# Replay anchors from the clean Stage-1 v10 SFT set
# ---------------------------------------------------------------------------
def build_replay_rows(root: Path, rng: random.Random) -> list[dict[str, Any]]:
    src = root / REPLAY_SOURCE
    if not src.exists():
        raise FileNotFoundError(f"Missing replay source: {src}")
    rows_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows_by_bucket.setdefault(row["bucket"], []).append(row)

    plan = (
        ("conflict_unresolved", 25),
        ("exact_fidelity_dispatch", 19),
        ("conflict_resolved", 6),
        ("seed_clarify_replay", 13),
        ("seed_dispatch_replay", 12),
    )
    out: list[dict[str, Any]] = []
    for bucket, n in plan:
        pool = rows_by_bucket.get(bucket, [])
        if len(pool) < n:
            raise ValueError(f"Not enough replay rows in {bucket}: {len(pool)} < {n}")
        picked = rng.sample(pool, n)
        for row in picked:
            out.append(_row(row["id"], row["bucket"], row["messages"], row["target"]))
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_orch_row(row: dict[str, Any], check_boilerplate: bool = True) -> None:
    parsed = parse_model_output(row["target"], roster=_roster_for(row["messages"]))
    if not parsed.json_valid:
        raise ValueError(f"{row['id']}: invalid JSON after <think>: {parsed.schema_errors}")
    if not parsed.schema_valid:
        raise ValueError(f"{row['id']}: contract schema failure: {parsed.schema_errors}")
    if len(parsed.think_text.strip()) < 50:
        raise ValueError(f"{row['id']}: <think> too short ({len(parsed.think_text.strip())})")

    if check_boilerplate:
        user_low = user_text(row["messages"]).lower()
        target_low = row["target"].lower()
        for phrase in BANNED_BOILERPLATE:
            if phrase in target_low and phrase not in user_low:
                if phrase in ("testes unitarios", "unit tests") and any(
                    k in user_low for k in ("pytest", "test", "vitest", "cargo test", "go test")
                ):
                    continue
                raise ValueError(f"{row['id']}: unrequested boilerplate {phrase!r}")

    if row["bucket"] in ("orch_mt_resolved", "exact_fidelity_dispatch", "conflict_resolved", "seed_dispatch_replay"):
        obj = parsed.parsed_json or {}
        blob = json.dumps(obj, ensure_ascii=False).lower()
        if obj.get("mode") != "dispatch":
            raise ValueError(f"{row['id']}: expected dispatch, got {obj.get('mode')}")
        for step in obj.get("plan", []):
            if step.get("agent_role") not in _roster_for(row["messages"]):
                raise ValueError(f"{row['id']}: invalid agent_role {step.get('agent_role')}")


def load_eval_refs(root: Path) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for rel in EVAL_FILES:
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing required eval file: {path}")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                row = json.loads(line)
                refs.append((f"{rel}:{row.get('id', '?')}", user_text(row["messages"])))
    return refs


def check_disjointness(rows: list[dict[str, Any]], refs: list[tuple[str, str]]) -> float:
    max_j = 0.0
    for row in rows:
        full = user_text(row["messages"]).strip().lower()
        full_norm = " ".join(sorted(_norm_tokens(full)))
        turns = [m["content"] for m in row["messages"] if m.get("role") == "user"]
        for ref_id, ref in refs:
            if full == ref.strip().lower():
                raise ValueError(f"Exact collision: {row['id']} == {ref_id}")
            if full_norm and full_norm == " ".join(sorted(_norm_tokens(ref))):
                raise ValueError(f"Normalized collision: {row['id']} == {ref_id}")
            for candidate in [full] + turns:
                j = token_jaccard(candidate, ref)
                max_j = max(max_j, j)
                if j >= MAX_JACCARD:
                    raise ValueError(
                        f"Jaccard {j:.3f} >= {MAX_JACCARD:.2f} between {row['id']} and {ref_id}:\n"
                        f"  train: {candidate}\n  eval:  {ref}"
                    )
    return max_j


def _load_tokenizer() -> Any | None:
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except Exception as exc:  # pragma: no cover - exercised only if the cache is missing
        print(f"[warn] local tokenizer unavailable ({exc}); using word-count heuristic")
        return None


def sequence_length(row: dict[str, Any], tokenizer: Any | None) -> int:
    if tokenizer is None:
        text = " ".join(m["content"] for m in row["messages"]) + "\n" + row["target"]
        return int(len(text.split()) * 1.45) + 16
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    n = len(tokenizer.encode(prompt, add_special_tokens=False)) + len(tokenizer.encode(row["target"], add_special_tokens=False))
    return n + (1 if tokenizer.eos_token_id is not None else 0)


def build_rows(seed: int = 20261204) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    rows = build_orch_partial(rng) + build_orch_conflict(rng) + build_orch_resolved(rng) + build_chat_rows(rng)
    rows += build_replay_rows(ROOT, rng)

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate row ids in Stage-2 dataset")

    for row in rows:
        if row["bucket"].startswith("chat_"):
            continue  # natural chat rows have no JSON contract
        # Replay rows are already boilerplate-verified in train_stage1_v10_sft.jsonl.
        validate_orch_row(row, check_boilerplate=not row["id"].startswith("v9_"))

    max_j = check_disjointness(rows, load_eval_refs(ROOT))

    tokenizer = _load_tokenizer()
    lengths = [(r["id"], sequence_length(r, tokenizer)) for r in rows]
    over = [(uid, n) for uid, n in lengths if n > MAX_LEN]
    if over:
        raise ValueError(f"Sequence length > {MAX_LEN}: {over[:10]}")

    from collections import Counter
    counts = Counter(r["bucket"] for r in rows)
    stats = {
        "total": len(rows),
        "buckets": dict(sorted(counts.items())),
        "pt_count": sum(1 for r in rows if "_pt" in r["id"] or r["id"].endswith("_pt")),
        "max_token_length": max(n for _, n in lengths),
        "max_jaccard_vs_evals": round(max_j, 4),
        "tokenizer": "local" if tokenizer is not None else "word-count-heuristic",
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/train_stage2_multiturn.jsonl")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    rows, stats = build_rows(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {stats['total']} Stage-2 multi-turn rows to {args.out}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
