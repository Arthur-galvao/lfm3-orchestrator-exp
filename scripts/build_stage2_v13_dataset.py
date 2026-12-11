"""Build the Stage-2 v13 Multi-Turn SFT dataset (PT-BR / EN).

Output: ``data/train_stage2_v13.jsonl`` (255 rows, schema
``{"id", "bucket", "messages", "target"}``), compatible with
``scripts/train_stage1_sft_rocm.py``.

Fixes all defects diagnosed in ``stage2_v12``:
1. Restores ``orch`` dispatch/clarify balance (~62% dispatch / ~38% clarify) via
   85 verified ``stage1_dispatch_replay`` + 30 ``orch_mt_resolved`` rows.
2. Natural, idiomatic PT-BR (~65%) and EN (~35%) in all ``chat`` and ``orch``
   turns — zero robotic templates or Portunhol.
3. Explicit runtime/framework, hosting/compute, and config contradiction checks
   in both ``orch_mt_conflict`` and ``chat_mt_t2_*_conflict``.
4. Full 3-turn incremental flows in ``orch_mt_resolved`` including anti-false-
   conflict cases (local CSV/JSON/Excel import, single-user local SQLite, etc.).

CPU only: never loads model weights, starts llama-server, or touches ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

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
MAX_JACCARD = 0.35
MIN_THINK_LEN = 60
REPLAY_SOURCE = "data/train_stage1_v10_sft.jsonl"
EVAL_FILES = (
    "data/eval_immutable_id.jsonl",
    "data/eval_immutable_ood.jsonl",
    "data/eval_stress_perturb.jsonl",
)

LIVE_PROBE_PROMPTS = (
    "tauri rust com react e tailwind hospedado direto no netlify",
    "back em node com fastAPI",
    "Netlify + Supabase, sem servidor GPU",
    "dashboard financeiro pessoal",
    "CSV do Nubank",
    "PORT=3000 e PORT=8080",
)

BANNED_V12_PHRASES = (
    "Modo tal",
    "Modo especial",
    "PRODUCIR",
    "Preservo:",
    "Perguntas restritas",
    "oriente de UI",
    "infraestricoes",
    "aposentando a ideia",
    "explicacao de arquivo",
)

BANNED_BOILERPLATE = (
    "tema dark/light",
    "dark/light",
    "responsivo mobile",
    "documentacao",
    "testes unitarios",
    "unit tests",
)

CHAT_SYS_PT = (
    "Voce e um assistente tecnico util e conciso. Responda em PT-BR, pense criticamente "
    "antes de responder e respeite exatamente as restricoes do usuario. Nao invente escopo extra."
)
CHAT_SYS_EN = (
    "You are a helpful, concise technical assistant. Reply in the user's language, think "
    "critically before answering, and honor the user's exact constraints without inventing extra scope."
)


# ---------------------------------------------------------------------------
# Helpers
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


def _pick_roster(rng: random.Random, use_ood: bool) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    base = ROSTER_OOD if use_ood else ROSTER_ID
    keys = list(base.keys())
    rng.shuffle(keys)
    roster = {k: base[k] for k in keys}
    role_map = {k: (ID_TO_OOD_ROLE[k] if use_ood else k) for k in ROSTER_ID}
    return roster, role_map


def _orch_messages(roster: dict[str, dict[str, Any]], turns: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}] + [
        {"role": role, "content": text} for role, text in turns
    ]


def _chat_messages(lang: str, turns: list[tuple[str, str]]) -> list[dict[str, str]]:
    sys_prompt = CHAT_SYS_PT if lang == "pt" else CHAT_SYS_EN
    return [{"role": "system", "content": sys_prompt}] + [
        {"role": role, "content": text} for role, text in turns
    ]


def _target(think: str, obj: dict[str, Any] | None = None, answer: str | None = None) -> str:
    body = json.dumps(obj, ensure_ascii=False) if obj is not None else (answer or "")
    return f"<think>\n{think.strip()}\n</think>\n{body}"


def _clarify_json(draft: str, questions: list[dict[str, str]]) -> dict[str, Any]:
    return {"mode": "clarify", "draft_understanding": draft, "questions": questions}


def _dispatch_json(
    goal: str,
    scope: str,
    constraints: list[str],
    done_criteria: str,
    plan: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "mode": "dispatch",
        "structured_brief": {
            "goal": goal,
            "scope": scope,
            "constraints": constraints,
            "done_criteria": done_criteria,
        },
        "plan": plan,
    }


def _row(uid: str, bucket: str, messages: list[dict[str, str]], target: str) -> dict[str, Any]:
    return {"id": uid, "bucket": bucket, "messages": messages, "target": target}


# ---------------------------------------------------------------------------
# 1A. ORCH_MT_PARTIAL (25 rows: 16 PT-BR, 9 EN)
# T1 asks 2-3 critical slots -> T2 answers only 1-2 -> assistant asks ONLY
# what is still missing (never repeats answered items, never premature dispatch).
# ---------------------------------------------------------------------------
ORCH_PARTIAL_SPECS: list[dict[str, Any]] = [
    # --- PT-BR (16) ---
    {
        "key": "petshop_agenda", "lang": "pt",
        "u1": "quero fazer um sistema de agendamento pra banho e tosa de petshop",
        "t1_draft": "Voce quer um sistema de agendamento de banho e tosa para petshop.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual stack prefere para o front e o back?"},
            {"slot": "canal", "question": "O agendamento sera so interno da recepcao ou tambem pelo cliente na web?"},
            {"slot": "notificacao", "question": "Precisa de lembrete automatico por WhatsApp ou e-mail?"},
        ],
        "u2": "vai ser web pro cliente agendar sozinho, e quero lembrete por e-mail",
        "answered": "agendamento web pelo cliente e lembrete por e-mail",
        "missing": "stack de front e back",
        "t2_draft": "Entendi que o cliente agenda direto pela web e recebe lembrete por e-mail. Falta definir a stack.",
        "t2_qs": [{"slot": "stack", "question": "Qual stack de frontend e backend voce quer usar?"}],
    },
    {
        "key": "estoque_bar", "lang": "pt",
        "u1": "preciso de um controle de estoque simples pro bar de um amigo",
        "t1_draft": "Voce quer um controle de estoque simples para um bar.",
        "t1_qs": [
            {"slot": "plataforma", "question": "Vai rodar no navegador, celular ou desktop?"},
            {"slot": "banco", "question": "Quer salvar em banco local (SQLite) ou nuvem (Postgres/Supabase)?"},
            {"slot": "entrada", "question": "A baixa de estoque sera manual ou lendo codigo de barras?"},
        ],
        "u2": "roda no navegador com SQLite local mesmo",
        "answered": "rodar no navegador com SQLite local",
        "missing": "forma de entrada/baixa de estoque (manual ou codigo de barras)",
        "t2_draft": "Anotado: controle de estoque no navegador usando SQLite local. Falta definir como sera feita a baixa.",
        "t2_qs": [{"slot": "entrada", "question": "A entrada e baixa dos produtos sera manual ou via leitor de codigo de barras?"}],
    },
    {
        "key": "cardapio_qr", "lang": "pt",
        "u1": "quero montar um cardapio digital com QR code pra hamburgueria",
        "t1_draft": "Voce quer um cardapio digital com QR code para hamburgueria.",
        "t1_qs": [
            {"slot": "pedidos", "question": "O cliente so visualiza o cardapio ou tambem fecha pedido pela tela?"},
            {"slot": "edicao", "question": "Os itens serao editados por painel admin ou arquivo JSON/planilha?"},
            {"slot": "hospedagem", "question": "Onde pretende hospedar?"},
        ],
        "u2": "so visualizacao por enquanto, editando por um JSON no repo",
        "answered": "somente visualizacao e edicao via JSON no repositorio",
        "missing": "hospedagem",
        "t2_draft": "Fechado: cardapio so de visualizacao com itens em JSON no repositorio. Falta so a hospedagem.",
        "t2_qs": [{"slot": "hospedagem", "question": "Onde voce quer hospedar o cardapio estatico (Cloudflare Pages, Vercel, GitHub Pages)? "}],
    },
    {
        "key": "rifa_beneficente", "lang": "pt",
        "u1": "preciso de uma pagina pra organizar uma rifa beneficente da igreja",
        "t1_draft": "Voce quer uma pagina para organizar uma rifa beneficente.",
        "t1_qs": [
            {"slot": "pagamento", "question": "O pagamento sera confirmado manualmente via Pix ou integrado a gateway?"},
            {"slot": "numeros", "question": "Quantos numeros tera a rifa e precisa de sorteio automatico?"},
            {"slot": "stack", "question": "Qual stack ou plataforma quer usar?"},
        ],
        "u2": "serao 500 numeros com confirmacao manual de Pix",
        "answered": "500 numeros e confirmacao manual de Pix",
        "missing": "sorteio automatico e stack/plataforma",
        "t2_draft": "Anotado: rifa de 500 numeros com confirmacao manual de Pix. Faltam o sorteio e a stack.",
        "t2_qs": [
            {"slot": "sorteio", "question": "Quer o sorteio dentro do proprio sistema ou vai usar a Loteria Federal?"},
            {"slot": "stack", "question": "Qual stack prefere (ex: Next.js + SQLite, Vite + Supabase)?"},
        ],
    },
    {
        "key": "monitor_preco_gpu", "lang": "pt",
        "u1": "quero um bot pra monitorar preco de placa de video nas lojas BR",
        "t1_draft": "Voce quer um bot para monitorar precos de placas de video em lojas brasileiras.",
        "t1_qs": [
            {"slot": "lojas", "question": "Quais lojas especificas quer monitorar?"},
            {"slot": "alerta", "question": "Onde quer receber o alerta quando o preco cair (Telegram, Discord, e-mail)?"},
            {"slot": "execucao", "question": "Vai rodar no seu PC ou em servidor/GitHub Actions?"},
        ],
        "u2": "manda alerta no Telegram e roda no meu PC mesmo",
        "answered": "alerta via Telegram e execucao local no PC",
        "missing": "quais lojas monitorar",
        "t2_draft": "Anotado: bot rodando no seu PC com alertas no Telegram. Falta definir as lojas alvo.",
        "t2_qs": [{"slot": "lojas", "question": "Quais lojas voce quer monitorar (ex: Kabum, Pichau, Terabyte)?"}],
    },
    {
        "key": "portal_freela", "lang": "pt",
        "u1": "to pensando em criar um portal de orcamentos pra minha grafica rapida",
        "t1_draft": "Voce quer um portal de orcamentos para grafica rapida.",
        "t1_qs": [
            {"slot": "produtos", "question": "Quais produtos entram no calculo (cartao, banner, adesivo)?"},
            {"slot": "upload", "question": "O cliente precisa subir o arquivo da arte (PDF/PNG) no orcamento?"},
            {"slot": "stack", "question": "Qual stack prefere para desenvolver?"},
        ],
        "u2": "sim, o cliente sobe PDF da arte, e a stack pode ser React + FastAPI",
        "answered": "upload de PDF da arte e stack React + FastAPI",
        "missing": "quais produtos e variaveis entram no calculo",
        "t2_draft": "Registrado: React + FastAPI com upload de PDF da arte. Falta definir os produtos do calculo.",
        "t2_qs": [{"slot": "produtos", "question": "Quais produtos e variaveis (papel, tamanho, tiragem) precisam estar no calculador?"}],
    },
    {
        "key": "diario_treino", "lang": "pt",
        "u1": "quero um app simples pra anotar meus treinos de musculacao",
        "t1_draft": "Voce quer um app simples para registrar treinos de musculacao.",
        "t1_qs": [
            {"slot": "plataforma", "question": "Prefere PWA web, app mobile nativo ou desktop?"},
            {"slot": "dados", "question": "Os dados ficam so locais no aparelho ou sincronizam na nuvem?"},
            {"slot": "metricas", "question": "Quer grafico de progressao de carga ou so historico por exercicio?"},
        ],
        "u2": "PWA web com grafico de progressao de carga",
        "answered": "PWA web e grafico de progressao de carga",
        "missing": "armazenamento local vs sincronizacao na nuvem",
        "t2_draft": "Fechado: PWA web com grafico de progressao de carga. Falta definir onde salvar os dados.",
        "t2_qs": [{"slot": "dados", "question": "Quer salvar tudo local no navegador (IndexedDB) ou sincronizar em conta na nuvem?"}],
    },
    {
        "key": "biblioteca_turma", "lang": "pt",
        "u1": "preciso de um site pra compartilhar apostilas e provas antigas da turma",
        "t1_draft": "Voce quer um site para compartilhar apostilas e provas antigas da turma.",
        "t1_qs": [
            {"slot": "acesso", "question": "O acesso sera aberto, por senha unica da turma ou login individual?"},
            {"slot": "storage", "question": "Onde os PDFs vao ficar armazenados (disco local, S3/R2, Google Drive)?"},
            {"slot": "upload", "question": "Qualquer aluno pode subir arquivo ou so administradores?"},
        ],
        "u2": "so admins sobem arquivos e o acesso pode ser por senha unica da turma",
        "answered": "upload restrito a admins e acesso com senha unica da turma",
        "missing": "armazenamento dos PDFs",
        "t2_draft": "Entendi: upload so por admins e acesso via senha unica da turma. Falta definir o storage dos PDFs.",
        "t2_qs": [{"slot": "storage", "question": "Onde os PDFs ficarao salvos (ex: Cloudflare R2, S3, disco da VPS ou links do Drive)?"}],
    },
    {
        "key": "gerador_etiqueta", "lang": "pt",
        "u1": "quero uma ferramenta pra gerar etiquetas de envio em lote",
        "t1_draft": "Voce quer uma ferramenta para gerar etiquetas de envio em lote.",
        "t1_qs": [
            {"slot": "entrada", "question": "Os pedidos vem de planilha CSV/Excel ou de alguma API (Shopify, Bling)?"},
            {"slot": "impressora", "question": "O formato e PDF A4 ou ZPL pra impressora termica?"},
            {"slot": "interface", "question": "Prefere CLI local ou interface web?"},
        ],
        "u2": "os pedidos vem de um CSV e quero CLI em Python",
        "answered": "entrada via CSV e CLI em Python",
        "missing": "formato da etiqueta (PDF A4 vs ZPL termica)",
        "t2_draft": "Anotado: CLI em Python lendo pedidos de CSV. Falta definir o formato de saida da etiqueta.",
        "t2_qs": [{"slot": "impressora", "question": "A saida deve ser PDF (A4/folha de etiquetas) ou ZPL para impressora termica?"}],
    },
    {
        "key": "painel_chamados", "lang": "pt",
        "u1": "preciso de um painel interno de chamados de TI pra empresa pequena",
        "t1_draft": "Voce quer um painel interno de chamados de TI.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual stack prefere (ex: Next.js, Laravel, Django)?"},
            {"slot": "auth", "question": "Os funcionarios entram com login proprio ou SSO (Google/Microsoft)?"},
            {"slot": "banco", "question": "Qual banco de dados vai usar?"},
        ],
        "u2": "vamos de Django com PostgreSQL",
        "answered": "stack Django e banco PostgreSQL",
        "missing": "metodo de autenticacao dos funcionarios",
        "t2_draft": "Registrado: painel de chamados em Django com PostgreSQL. Falta definir a autenticacao.",
        "t2_qs": [{"slot": "auth", "question": "Os usuarios vao fazer login com e-mail/senha no Django ou via SSO (Google/Microsoft)?"}],
    },
    {
        "key": "resumo_reuniao", "lang": "pt",
        "u1": "quero um script que transcreve reunioes gravadas e gera ata automatica",
        "t1_draft": "Voce quer um script para transcrever gravacoes de reuniao e gerar ata.",
        "t1_qs": [
            {"slot": "motor", "question": "A transcricao e o resumo vao rodar 100% locais ou via API (OpenAI/Gemini)?"},
            {"slot": "formato_audio", "question": "Qual formato de entrada (MP3, WAV, MP4)?"},
            {"slot": "saida", "question": "A ata sai em Markdown, DOCX ou direto no Notion?"},
        ],
        "u2": "entrada em MP4 e saida em Markdown",
        "answered": "entrada MP4 e saida em Markdown",
        "missing": "execucao local vs API externa para transcricao e resumo",
        "t2_draft": "Anotado: entrada MP4 e ata em Markdown. Falta definir se o processamento sera local ou por API.",
        "t2_qs": [{"slot": "motor", "question": "Quer rodar transcricao e resumo localmente (ex: Whisper + Ollama) ou usar API externa?"}],
    },
    {
        "key": "catalogo_imoveis", "lang": "pt",
        "u1": "quero refazer o site de catalogo de imoveis da imobiliaria do meu tio",
        "t1_draft": "Voce quer refazer o site de catalogo de imoveis.",
        "t1_qs": [
            {"slot": "cms", "question": "Os corretores vao cadastrar imoveis por painel proprio ou CMS pronto (Strapi/Sanity)?"},
            {"slot": "filtros", "question": "Quais filtros sao obrigatorios na busca?"},
            {"slot": "hospedagem", "question": "Onde o site sera hospedado?"},
        ],
        "u2": "filtros por bairro, faixa de preco e quartos; hospedagem na Vercel",
        "answered": "filtros (bairro, preco, quartos) e hospedagem na Vercel",
        "missing": "como os corretores cadastram os imoveis (painel proprio vs CMS)",
        "t2_draft": "Fechado: filtros de bairro, preco e quartos, com deploy na Vercel. Falta definir o cadastro de imoveis.",
        "t2_qs": [{"slot": "cms", "question": "Os corretores vao cadastrar os imoveis em painel proprio ou num CMS headless?"}],
    },
    {
        "key": "bot_ponto", "lang": "pt",
        "u1": "quero um bot no Slack pro time bater ponto remoto",
        "t1_draft": "Voce quer um bot no Slack para registro de ponto remoto.",
        "t1_qs": [
            {"slot": "linguagem", "question": "Qual linguagem prefere pro bot (Node/TS ou Python)?"},
            {"slot": "relatorio", "question": "Como o RH vai consultar os horarios (export CSV, Google Sheets ou painel)?"},
            {"slot": "hospedagem", "question": "Onde o bot vai ficar rodando?"},
        ],
        "u2": "em Python e exportando CSV mensal pro RH",
        "answered": "bot em Python com exportacao CSV mensal",
        "missing": "onde o bot ficara hospedado",
        "t2_draft": "Registrado: bot Slack em Python com export CSV mensal. Falta definir a hospedagem.",
        "t2_qs": [{"slot": "hospedagem", "question": "Onde voce pretende hospedar o bot (VPS, Fly.io, Railway ou servidor interno)?"}],
    },
    {
        "key": "check_uptime", "lang": "pt",
        "u1": "preciso de um monitor de uptime pros meus servicos caseiros",
        "t1_draft": "Voce quer um monitor de uptime para servicos self-hosted.",
        "t1_qs": [
            {"slot": "protocolos", "question": "Vai checar so HTTP/HTTPS ou tambem TCP/ping?"},
            {"slot": "alerta", "question": "Qual canal de alerta prefere (Discord, Telegram, e-mail)?"},
            {"slot": "stack", "question": "Quer em Go, Python ou Node?"},
        ],
        "u2": "HTTP e TCP, escrito em Go",
        "answered": "checagem HTTP e TCP em Go",
        "missing": "canal de alerta",
        "t2_draft": "Anotado: monitor de uptime em Go checando HTTP e TCP. Falta definir onde enviar os alertas.",
        "t2_qs": [{"slot": "alerta", "question": "Por qual canal voce quer receber os alertas de queda (Discord, Telegram, e-mail)?"}],
    },
    {
        "key": "lista_casamento", "lang": "pt",
        "u1": "quero fazer um site de confirmacao de presenca e lista de presentes pro meu casamento",
        "t1_draft": "Voce quer um site de RSVP e lista de presentes para casamento.",
        "t1_qs": [
            {"slot": "presentes", "question": "A lista de presentes tera cotas via Pix ou links pra lojas externas?"},
            {"slot": "rsvp", "question": "A confirmacao salva em Google Sheets ou banco de dados?"},
            {"slot": "stack", "question": "Qual stack prefere usar?"},
        ],
        "u2": "cotas via Pix mesmo, e prefiro Astro no front",
        "answered": "cotas via Pix e frontend em Astro",
        "missing": "onde salvar as confirmacoes de presenca (RSVP)",
        "t2_draft": "Entendi: frontend em Astro com cotas via Pix. Falta definir onde gravar as confirmacoes de RSVP.",
        "t2_qs": [{"slot": "rsvp", "question": "Onde quer salvar as confirmacoes de presenca (Google Sheets, Supabase ou SQLite)?"}],
    },
    {
        "key": "organizador_fotos", "lang": "pt",
        "u1": "preciso de um script pra organizar 20 mil fotos antigas da familia",
        "t1_draft": "Voce quer um script para organizar um acervo grande de fotos.",
        "t1_qs": [
            {"slot": "regra", "question": "Quer organizar por data EXIF (ano/mes), remover duplicadas ou ambos?"},
            {"slot": "modo", "question": "Deve copiar pra uma pasta nova (seguro) ou mover no lugar?"},
            {"slot": "linguagem", "question": "Prefere Python ou Rust?"},
        ],
        "u2": "por ano/mes usando EXIF e removendo duplicadas exatas",
        "answered": "organizar por ano/mes via EXIF e remover duplicadas exatas",
        "missing": "copiar vs mover arquivos e linguagem preferida",
        "t2_draft": "Anotado: organizar por ano/mes via EXIF e deduplicar fotos exatas. Faltam o modo de operacao e a linguagem.",
        "t2_qs": [
            {"slot": "modo", "question": "Prefere copiar para uma pasta de destino (preservando os originais) ou mover no lugar?"},
            {"slot": "linguagem", "question": "Quer o script em Python ou Rust?"},
        ],
    },
    # --- EN (9) ---
    {
        "key": "podcast_clips", "lang": "en",
        "u1": "I want a small tool to cut highlight clips from my podcast episodes",
        "t1_draft": "You want a tool to cut highlight clips from podcast episodes.",
        "t1_qs": [
            {"slot": "selection", "question": "Will you pass manual timestamps or detect highlights automatically?"},
            {"slot": "output", "question": "Do you need audio-only clips or vertical video with captions?"},
            {"slot": "interface", "question": "Should this be a local CLI or a web UI?"},
        ],
        "u2": "manual timestamps and a local CLI is fine",
        "answered": "manual timestamps and a local CLI",
        "missing": "output format (audio-only vs vertical video with captions)",
        "t2_draft": "Got it: local CLI using manual timestamps. Only the output format is still open.",
        "t2_qs": [{"slot": "output", "question": "Should the CLI output audio-only clips (MP3/WAV) or vertical video with burned-in captions?"}],
    },
    {
        "key": "changelog_gen", "lang": "en",
        "u1": "build a changelog generator for our internal repos",
        "t1_draft": "You want a changelog generator for internal repositories.",
        "t1_qs": [
            {"slot": "source", "question": "Should it parse conventional commits, PR titles, or both?"},
            {"slot": "runtime", "question": "Which language/runtime should it use (Node, Python, Go)?"},
            {"slot": "trigger", "question": "Will it run locally on demand or inside GitHub Actions on tag push?"},
        ],
        "u2": "conventional commits and run in GitHub Actions on tag push",
        "answered": "conventional commits triggered in GitHub Actions on tag push",
        "missing": "implementation language/runtime",
        "t2_draft": "Noted: parse conventional commits via GitHub Actions on tag push. Still missing the language.",
        "t2_qs": [{"slot": "runtime", "question": "Which language do you want the generator written in (Node/TS, Python, or Go)?"}],
    },
    {
        "key": "habit_tracker", "lang": "en",
        "u1": "I want to build a minimal daily habit tracker",
        "t1_draft": "You want a minimal daily habit tracker.",
        "t1_qs": [
            {"slot": "platform", "question": "Web app, mobile app, or desktop?"},
            {"slot": "storage", "question": "Local-only storage or cloud sync across devices?"},
            {"slot": "stack", "question": "Any preferred frontend framework?"},
        ],
        "u2": "web app with local-only storage",
        "answered": "web app with local-only storage",
        "missing": "frontend framework preference",
        "t2_draft": "Locked in: web app with local-only storage. Just need your framework preference.",
        "t2_qs": [{"slot": "stack", "question": "Which frontend stack do you prefer (React/Vite, Svelte, or plain HTML/JS)?"}],
    },
    {
        "key": "invoice_parser", "lang": "en",
        "u1": "help me build a parser that extracts totals from supplier PDF invoices",
        "t1_draft": "You want a parser to extract totals from supplier PDF invoices.",
        "t1_qs": [
            {"slot": "pdf_type", "question": "Are the PDFs digital text or scanned images needing OCR?"},
            {"slot": "export", "question": "Where should extracted rows go (CSV, SQLite, or Google Sheets)?"},
            {"slot": "language", "question": "Python CLI or web upload tool?"},
        ],
        "u2": "digital text PDFs and export to CSV",
        "answered": "digital text PDFs exporting to CSV",
        "missing": "CLI vs web upload interface",
        "t2_draft": "Got it: digital text PDFs exported to CSV. Still need the delivery interface.",
        "t2_qs": [{"slot": "language", "question": "Do you want a local Python CLI script or a small web upload tool?"}],
    },
    {
        "key": "doc_search", "lang": "en",
        "u1": "I need a fast search tool over our markdown engineering docs",
        "t1_draft": "You need a fast search tool for markdown engineering docs.",
        "t1_qs": [
            {"slot": "search_type", "question": "Keyword/BM25 search, semantic vector search, or hybrid?"},
            {"slot": "interface", "question": "Terminal CLI, local web UI, or MCP server?"},
            {"slot": "stack", "question": "Preferred language (Rust, Python, or Node)?"},
        ],
        "u2": "BM25 keyword search in Rust",
        "answered": "BM25 keyword search in Rust",
        "missing": "interface (CLI, local web UI, or MCP server)",
        "t2_draft": "Noted: Rust-based BM25 keyword search. Only the interface is still undecided.",
        "t2_qs": [{"slot": "interface", "question": "Should it expose a terminal CLI, a local web UI, or an MCP server?"}],
    },
    {
        "key": "booking_tutor", "lang": "en",
        "u1": "I want a simple booking page for my private math tutoring sessions",
        "t1_draft": "You want a simple booking page for math tutoring sessions.",
        "t1_qs": [
            {"slot": "calendar", "question": "Does it need Google Calendar sync or just store slots in a database?"},
            {"slot": "payments", "question": "Will students pay online (Stripe) or settle offline?"},
            {"slot": "stack", "question": "Which stack and hosting do you want?"},
        ],
        "u2": "students pay offline, and I want Google Calendar sync",
        "answered": "offline payments and Google Calendar sync",
        "missing": "stack and hosting",
        "t2_draft": "Got it: offline payments with Google Calendar sync. Still missing stack and hosting.",
        "t2_qs": [{"slot": "stack", "question": "Which stack and hosting platform do you want to use (e.g., Next.js on Vercel, FastAPI on Fly.io)?"}],
    },
    {
        "key": "log_viewer", "lang": "en",
        "u1": "build a local viewer for structured JSONL application logs",
        "t1_draft": "You want a local viewer for structured JSONL logs.",
        "t1_qs": [
            {"slot": "ui", "question": "Terminal TUI or local web app?"},
            {"slot": "size", "question": "How large are the files (a few MB or multi-GB needing streaming)?"},
            {"slot": "language", "question": "Preferred language?"},
        ],
        "u2": "terminal TUI in Python",
        "answered": "terminal TUI in Python",
        "missing": "typical file size / streaming requirement",
        "t2_draft": "Acknowledged: Python terminal TUI for JSONL logs. Still need to know file size expectations.",
        "t2_qs": [{"slot": "size", "question": "Are log files small (under ~50 MB) or multi-GB requiring streaming/indexed reads?"}],
    },
    {
        "key": "status_page", "lang": "en",
        "u1": "we need a public status page for our SaaS API",
        "t1_draft": "You need a public status page for your SaaS API.",
        "t1_qs": [
            {"slot": "checks", "question": "Should it run active health checks or just display manual incident updates?"},
            {"slot": "hosting", "question": "Where will it be hosted?"},
            {"slot": "stack", "question": "Preferred tech stack?"},
        ],
        "u2": "active HTTP health checks every minute, hosted on Fly.io",
        "answered": "active 1-minute HTTP health checks hosted on Fly.io",
        "missing": "preferred tech stack",
        "t2_draft": "Noted: 1-minute HTTP health checks hosted on Fly.io. Only the tech stack is left.",
        "t2_qs": [{"slot": "stack", "question": "Which stack do you want for the status page and worker (e.g., Go, Node/TS, Python)?"}],
    },
    {
        "key": "quiz_builder", "lang": "en",
        "u1": "I want to make a trivia quiz app for team Fridays",
        "t1_draft": "You want a trivia quiz app for team Fridays.",
        "t1_qs": [
            {"slot": "multiplayer", "question": "Real-time multiplayer with live leaderboard or async link sharing?"},
            {"slot": "questions", "question": "Loaded from a JSON/YAML file or created via an admin UI?"},
            {"slot": "stack", "question": "Preferred stack?"},
        ],
        "u2": "questions loaded from a YAML file, real-time multiplayer",
        "answered": "YAML question bank and real-time multiplayer",
        "missing": "preferred stack",
        "t2_draft": "Locked in: real-time multiplayer trivia backed by a YAML question file. Still missing the stack.",
        "t2_qs": [{"slot": "stack", "question": "Which stack do you want to build it with (e.g., React + Node/Socket.io or SvelteKit)?"}],
    },
]


def build_orch_partial(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(ORCH_PARTIAL_SPECS):
        lang = spec["lang"]
        roster, _ = _pick_roster(rng, use_ood=(idx % 4 == 0))
        t1_think = (
            f"O pedido inicial esta aberto demais. Faltam {len(spec['t1_qs'])} definicoes criticas antes de despachar. "
            "Vou fazer perguntas curtas e diretas."
            if lang == "pt"
            else f"The initial request is too broad. {len(spec['t1_qs'])} critical decisions are missing before dispatching. "
            "I will ask concise, high-impact questions."
        )
        t1_resp = _target(t1_think, _clarify_json(spec["t1_draft"], spec["t1_qs"]))
        t2_think = (
            f"Analisando o turno 2: o usuario ja respondeu ({spec['answered']}). "
            f"Nao ha conflito tecnico nessas escolhas, mas ainda falta definir: {spec['missing']}. "
            "Nao devo despachar ainda nem repetir o que ja foi respondido; vou perguntar apenas o que falta."
            if lang == "pt"
            else f"Reviewing turn 2: the user answered ({spec['answered']}). "
            f"No technical conflict found, but critical slot(s) remain open: {spec['missing']}. "
            "Do not dispatch prematurely and do not repeat answered items; ask only what is still missing."
        )
        t2_target = _target(t2_think, _clarify_json(spec["t2_draft"], spec["t2_qs"]))
        uid = f"v13_orch_partial_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "orch_mt_partial",
                _orch_messages(roster, [("user", spec["u1"]), ("assistant", t1_resp), ("user", spec["u2"])]),
                t2_target,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 1B. ORCH_MT_CONFLICT (25 rows: 16 PT-BR, 9 EN)
# T1 broad -> T2 introduces a real contradiction across runtime/framework,
# hosting/compute, or config/architecture.
# ---------------------------------------------------------------------------
ORCH_CONFLICT_SPECS: list[dict[str, Any]] = [
    # --- Runtime / Framework mismatches (PT-BR) ---
    {
        "key": "express_django", "lang": "pt",
        "u1": "quero montar uma API de pedidos pra uma distribuidora",
        "t1_draft": "Voce quer uma API de pedidos para uma distribuidora.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem/framework quer no backend?"},
            {"slot": "banco", "question": "Qual banco de dados prefere?"},
        ],
        "u2": "faz o backend em Node com Express usando Django ORM no mesmo servico, e Postgres",
        "check": "Compatibilidade de runtime/framework: Express roda em Node.js (JS/TS), enquanto Django ORM e exclusivo de Python. Nao funcionam no mesmo processo/servico.",
        "t2_draft": "Anotado o Postgres, mas houve um conflito de stack: Express (Node.js) e Django ORM (Python) sao runtimes diferentes.",
        "t2_q": "Voce prefere o backend em Node.js (Express + Prisma/Drizzle) ou em Python (Django + Django ORM)?",
    },
    {
        "key": "go_laravel", "lang": "pt",
        "u1": "preciso de um sistema de reservas pra pousada",
        "t1_draft": "Voce quer um sistema de reservas para pousada.",
        "t1_qs": [
            {"slot": "backend", "question": "Qual stack de backend prefere?"},
            {"slot": "deploy", "question": "Onde vai hospedar?"},
        ],
        "u2": "quero backend em Go usando Laravel Eloquent, hospedado na DigitalOcean",
        "check": "Compatibilidade de runtime/framework: Go e uma linguagem compilada independente, enquanto Laravel/Eloquent e um framework PHP. Nao podem coexistir no mesmo backend.",
        "t2_draft": "Hospedagem na DigitalOcean anotada, mas Go e Laravel Eloquent (PHP) sao ecossistemas incompativeis para o mesmo backend.",
        "t2_q": "Prefere construir o backend em Go (com GORM/sqlc) ou em PHP com Laravel?",
    },
    {
        "key": "rust_flask", "lang": "pt",
        "u1": "quero fazer um servico de encurtador de URLs interno",
        "t1_draft": "Voce quer um servico interno de encurtador de URLs.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem/framework quer usar?"},
            {"slot": "banco", "question": "Onde vai guardar os links?"},
        ],
        "u2": "escreve em Rust usando Flask com Redis",
        "check": "Compatibilidade de runtime/framework: Flask e um microframework Python, incompativel com um servico escrito em Rust.",
        "t2_draft": "Redis esta ok, mas Rust e Flask (Python) sao runtimes diferentes e nao se misturam no mesmo servico.",
        "t2_q": "Quer o encurtador em Rust (ex: Axum ou Actix-web) ou em Python com Flask?",
    },
    {
        "key": "spring_fastapi", "lang": "pt",
        "u1": "preciso de um backend de catalogo de cursos",
        "t1_draft": "Voce quer um backend de catalogo de cursos.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual framework de backend prefere?"},
            {"slot": "banco", "question": "Qual banco de dados?"},
        ],
        "u2": "Java com Spring Boot rodando rotas do FastAPI no mesmo jar, banco MySQL",
        "check": "Compatibilidade de runtime/framework: Spring Boot roda na JVM (Java) e FastAPI e um framework Python ASGI; nao rodam dentro do mesmo JAR.",
        "t2_draft": "MySQL anotado, mas Spring Boot (Java) e FastAPI (Python) pertencem a runtimes diferentes e nao rodam no mesmo JAR.",
        "t2_q": "Voce quer o backend em Java (Spring Boot) ou em Python (FastAPI)?",
    },
    {
        "key": "ruby_fastify", "lang": "pt",
        "u1": "quero um servico de webhooks pra integrar nosso ERP",
        "t1_draft": "Voce quer um servico de webhooks para integrar o ERP.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem e framework prefere?"},
            {"slot": "fila", "question": "Vai usar fila (Redis/RabbitMQ) ou processar sincrono?"},
        ],
        "u2": "Ruby usando Fastify e Redis pra fila",
        "check": "Compatibilidade de runtime/framework: Fastify e um framework Node.js (JS/TS), nao funciona em Ruby.",
        "t2_draft": "Redis para fila anotado, mas Ruby e Fastify (Node.js) sao runtimes incompativeis.",
        "t2_q": "Prefere implementar o servico em Ruby (Sinatra/Rails) ou em Node.js com Fastify?",
    },
    {
        "key": "php_gin", "lang": "pt",
        "u1": "preciso de uma API de autenticacao pra varios sites nossos",
        "t1_draft": "Voce quer uma API central de autenticacao.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual stack de backend prefere?"},
            {"slot": "token", "question": "Vai usar JWT ou sessao em banco?"},
        ],
        "u2": "PHP 8 com framework Gin e JWT",
        "check": "Compatibilidade de runtime/framework: Gin e um framework web em Go, incompativel com PHP 8.",
        "t2_draft": "JWT anotado, mas PHP 8 e Gin (Go) sao linguagens e runtimes diferentes.",
        "t2_q": "Quer seguir com PHP 8 (Laravel/Slim) ou com Go usando Gin?",
    },
    {
        "key": "dotnet_express", "lang": "pt",
        "u1": "quero montar uma API de emissao de boletos",
        "t1_draft": "Voce quer uma API de emissao de boletos.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem/framework quer usar?"},
            {"slot": "banco", "question": "Qual banco de dados?"},
        ],
        "u2": "C# .NET 8 com middleware Express.js e SQL Server",
        "check": "Compatibilidade de runtime/framework: Express.js e do ecossistema Node.js, nao roda como middleware nativo em C#/.NET 8.",
        "t2_draft": "SQL Server anotado, mas C#/.NET 8 e Express.js (Node.js) sao plataformas diferentes.",
        "t2_q": "Prefere o backend em C#/.NET 8 (ASP.NET Core) ou em Node.js com Express?",
    },
    # --- Hosting / Compute mismatches (PT-BR) ---
    {
        "key": "ghpages_gpu", "lang": "pt",
        "u1": "quero publicar um removedor de fundo de imagens com IA",
        "t1_draft": "Voce quer publicar um removedor de fundo de imagens com IA.",
        "t1_qs": [
            {"slot": "modelo", "question": "Vai rodar um modelo pesado em GPU ou API externa?"},
            {"slot": "hospedagem", "question": "Onde pretende hospedar?"},
        ],
        "u2": "roda o modelo PyTorch em GPU direto no GitHub Pages",
        "check": "Compatibilidade de hospedagem/compute: GitHub Pages serve apenas arquivos estaticos (HTML/CSS/JS) e nao oferece backend Python nem GPU.",
        "t2_draft": "GitHub Pages hospeda apenas arquivos estaticos e nao executa PyTorch em GPU.",
        "t2_q": "Quer deixar so o frontend no GitHub Pages chamando uma API com GPU (Modal/RunPod/VPS) ou rodar um modelo leve ONNX no navegador?",
    },
    {
        "key": "cfpages_desktop", "lang": "pt",
        "u1": "quero um editor de legendas SRT rapido",
        "t1_draft": "Voce quer um editor de legendas SRT.",
        "t1_qs": [
            {"slot": "plataforma", "question": "Vai ser app desktop nativo ou web?"},
            {"slot": "distribuicao", "question": "Como pretende distribuir?"},
        ],
        "u2": "faz um executavel nativo em Rust com acesso direto ao disco, rodando dentro do Cloudflare Pages",
        "check": "Compatibilidade de hospedagem/compute: Cloudflare Pages serve apps web estaticos/Workers e nao executa binarios desktop nativos com acesso ao disco do usuario.",
        "t2_draft": "Um binario desktop nativo em Rust nao roda dentro do Cloudflare Pages (que entrega conteudo web).",
        "t2_q": "Voce quer distribuir o executavel desktop para download (ex: GitHub Releases) ou fazer um editor web no Cloudflare Pages com upload do SRT?",
    },
    {
        "key": "vercel_ws_daemon", "lang": "pt",
        "u1": "preciso de um painel de cotacoes em tempo real",
        "t1_draft": "Voce quer um painel de cotacoes em tempo real.",
        "t1_qs": [
            {"slot": "realtime", "question": "Vai usar WebSocket persistente ou polling?"},
            {"slot": "hospedagem", "question": "Onde vai hospedar?"},
        ],
        "u2": "daemon WebSocket persistente em Node mantendo 5 mil conexoes abertas na hospedagem estatica/serverless da Vercel",
        "check": "Compatibilidade de hospedagem/compute: funcoes serverless da Vercel sao efemeras com timeout curto e nao suportam daemon WebSocket persistente.",
        "t2_draft": "A Vercel serverless nao suporta um daemon WebSocket persistente com conexoes de longa duracao.",
        "t2_q": "Quer hospedar o servidor WebSocket em Fly.io/Railway/VPS (mantendo o front na Vercel) ou usar um servico realtime gerenciado?",
    },
    {
        "key": "s3_postgres", "lang": "pt",
        "u1": "quero subir um blog com comentarios e painel admin",
        "t1_draft": "Voce quer um blog com comentarios e painel admin.",
        "t1_qs": [
            {"slot": "banco", "question": "Onde vai salvar posts e comentarios?"},
            {"slot": "hospedagem", "question": "Onde quer hospedar tudo?"},
        ],
        "u2": "roda o servidor PostgreSQL e o backend Python dentro de um bucket S3 estatico",
        "check": "Compatibilidade de hospedagem/compute: Amazon S3 e armazenamento de objetos estaticos; nao executa processos Python nem servidor PostgreSQL.",
        "t2_draft": "Um bucket S3 so serve arquivos estaticos e nao executa backend Python nem banco PostgreSQL.",
        "t2_q": "Quer subir backend e Postgres em uma VPS/Render/RDS (deixando so assets no S3) ou transformar o blog em site estatico?",
    },
    {
        "key": "firebase_cuda", "lang": "pt",
        "u1": "quero um site onde usuarios sobem fotos pra fazer fine-tuning de LoRA",
        "t1_draft": "Voce quer um site para usuarios treinarem LoRA a partir de fotos.",
        "t1_qs": [
            {"slot": "treino", "question": "Onde o treino da GPU vai rodar?"},
            {"slot": "hospedagem", "question": "Onde fica o site?"},
        ],
        "u2": "tudo no Firebase Hosting sem nenhum servidor externo de GPU",
        "check": "Compatibilidade de hospedagem/compute: Firebase Hosting entrega arquivos estaticos e nao possui GPUs CUDA para treino de LoRA.",
        "t2_draft": "Firebase Hosting nao tem GPU para rodar fine-tuning de LoRA.",
        "t2_q": "Quer manter o frontend no Firebase Hosting e despachar o treino para um worker GPU (RunPod/Modal/Replicate)?",
    },
    # --- Config / Architecture contradictions (PT-BR) ---
    {
        "key": "dup_env_db", "lang": "pt",
        "u1": "preciso configurar o .env de producao da nossa API",
        "t1_draft": "Voce quer configurar o .env de producao da API.",
        "t1_qs": [
            {"slot": "vars", "question": "Quais variaveis e valores precisam entrar no .env?"},
        ],
        "u2": "coloca DB_HOST=10.0.0.5 e tambem DB_HOST=10.0.0.9 no mesmo .env pra API usar os dois ao mesmo tempo",
        "check": "Compatibilidade de configuracao: definir a mesma chave DB_HOST duas vezes no mesmo .env sobrescreve a primeira; nao habilita uso simultaneo.",
        "t2_draft": "Definir DB_HOST duas vezes no mesmo .env faz o segundo valor sobrescrever o primeiro.",
        "t2_q": "Voce quer usar um unico DB_HOST ou separar em chaves distintas (ex: DB_PRIMARY_HOST e DB_REPLICA_HOST)?",
    },
    {
        "key": "offline_realtime", "lang": "pt",
        "u1": "quero um app de notas pra equipe de campo",
        "t1_draft": "Voce quer um app de notas para equipe de campo.",
        "t1_qs": [
            {"slot": "rede", "question": "Precisa funcionar offline ou sempre conectado?"},
            {"slot": "colab", "question": "Varias pessoas editam a mesma nota ao mesmo tempo?"},
        ],
        "u2": "tem que ser 100% offline sem nenhum acesso a rede, mas com edicao colaborativa em tempo real entre usuarios remotos",
        "check": "Compatibilidade arquitetural: colaboracao em tempo real entre usuarios remotos exige troca de rede; um app 100% offline sem rede nao consegue sincronizar ao vivo.",
        "t2_draft": "Um app 100% sem rede nao consegue fazer edicao colaborativa em tempo real entre usuarios remotos.",
        "t2_q": "Voce prefere modo offline-first com sincronizacao quando houver internet, ou colaboracao em tempo real exigindo conexao?",
    },
    {
        "key": "ro_db_migrations", "lang": "pt",
        "u1": "preciso automatizar a atualizacao de schema do nosso banco",
        "t1_draft": "Voce quer automatizar atualizacoes de schema no banco.",
        "t1_qs": [
            {"slot": "credencial", "question": "Qual usuario/permissao de banco o script vai usar?"},
            {"slot": "ferramenta", "question": "Usa Alembic, Flyway ou SQL puro?"},
        ],
        "u2": "usa Alembic rodando CREATE TABLE e ALTER TABLE com um usuario estritamente READ-ONLY no Postgres",
        "check": "Compatibilidade de permissoes/config: um usuario READ-ONLY no Postgres nao tem permissao DDL para executar CREATE TABLE ou ALTER TABLE.",
        "t2_draft": "Um usuario estritamente READ-ONLY no Postgres e bloqueado ao tentar rodar CREATE TABLE/ALTER TABLE via Alembic.",
        "t2_q": "Quer usar uma credencial separada com permissao de DDL para as migracoes ou apenas gerar o SQL para revisao manual?",
    },
    {
        "key": "e2ee_server_search", "lang": "pt",
        "u1": "quero um cofre de documentos confidenciais na web",
        "t1_draft": "Voce quer um cofre web para documentos confidenciais.",
        "t1_qs": [
            {"slot": "cripto", "question": "A criptografia sera ponta a ponta (zero-knowledge) ou gerenciada pelo servidor?"},
            {"slot": "busca", "question": "Precisa de busca full-text no conteudo dos arquivos?"},
        ],
        "u2": "criptografia zero-knowledge no cliente onde o servidor nunca ve a chave, com busca full-text no Postgres sobre o texto dos documentos",
        "check": "Compatibilidade arquitetural: em zero-knowledge o servidor recebe apenas ciphertext e nao consegue indexar texto claro no Postgres.",
        "t2_draft": "Em criptografia zero-knowledge o servidor nao tem acesso ao texto claro, entao o Postgres nao pode fazer busca full-text no conteudo.",
        "t2_q": "Prefere busca local no cliente apos descriptografar ou criptografia em repouso gerenciada pelo servidor para permitir full-text no Postgres?",
    },
    # --- EN (9) ---
    {
        "key": "ts_fastapi_en", "lang": "en",
        "u1": "I want to build a billing microservice for our SaaS",
        "t1_draft": "You want a billing microservice for your SaaS.",
        "t1_qs": [
            {"slot": "stack", "question": "Which backend runtime and framework do you prefer?"},
            {"slot": "db", "question": "Which database will it use?"},
        ],
        "u2": "TypeScript with FastAPI in the same service, backed by Postgres",
        "check": "Runtime/framework compatibility: FastAPI is a Python framework and cannot run inside a TypeScript/Node.js service.",
        "t2_draft": "Postgres is clear, but TypeScript (Node/Deno) and FastAPI (Python) are incompatible runtimes for one service.",
        "t2_q": "Do you want the service in TypeScript (Fastify/Hono/Express) or in Python with FastAPI?",
    },
    {
        "key": "go_rails_en", "lang": "en",
        "u1": "help me set up an internal inventory API",
        "t1_draft": "You want an internal inventory API.",
        "t1_qs": [
            {"slot": "stack", "question": "Which backend stack do you want?"},
            {"slot": "db", "question": "Which database?"},
        ],
        "u2": "Go backend using Ruby on Rails ActiveRecord, with MySQL",
        "check": "Runtime/framework compatibility: ActiveRecord is part of Ruby on Rails (Ruby runtime) and cannot be imported into a Go binary.",
        "t2_draft": "MySQL is fine, but Go and Rails ActiveRecord (Ruby) belong to different runtimes.",
        "t2_q": "Would you rather build the API in Go (with sqlc/GORM) or in Ruby on Rails?",
    },
    {
        "key": "java_express_en", "lang": "en",
        "u1": "I need a webhook ingestion service for Stripe events",
        "t1_draft": "You need a Stripe webhook ingestion service.",
        "t1_qs": [
            {"slot": "stack", "question": "Which language and framework should we use?"},
            {"slot": "queue", "question": "Do you want async queue processing?"},
        ],
        "u2": "Java 21 with Express.js routers and SQS",
        "check": "Runtime/framework compatibility: Express.js is a Node.js framework and does not run natively on Java 21/JVM.",
        "t2_draft": "SQS is noted, but Java 21 and Express.js (Node.js) are incompatible runtimes.",
        "t2_q": "Should we implement it in Java 21 (Spring Boot/Javalin) or in Node.js with Express?",
    },
    {
        "key": "ghpages_llm_en", "lang": "en",
        "u1": "I want to deploy a document Q&A app using a local 7B model",
        "t1_draft": "You want to deploy a document Q&A app backed by a 7B model.",
        "t1_qs": [
            {"slot": "hosting", "question": "Where will you host the model and UI?"},
            {"slot": "docs", "question": "What document formats need to be supported?"},
        ],
        "u2": "PDF upload, and host the 7B vLLM server directly on GitHub Pages",
        "check": "Hosting/compute compatibility: GitHub Pages only serves static files and cannot run vLLM or provide GPU compute.",
        "t2_draft": "PDF upload is noted, but GitHub Pages is static-only and cannot run a 7B vLLM GPU server.",
        "t2_q": "Do you want the UI on GitHub Pages calling a GPU backend (RunPod/Modal/VPS), or a different hosting setup?",
    },
    {
        "key": "s3_ws_en", "lang": "en",
        "u1": "we want to launch a live collaborative whiteboard",
        "t1_draft": "You want a live collaborative whiteboard.",
        "t1_qs": [
            {"slot": "sync", "question": "WebSockets with a backend server or WebRTC?"},
            {"slot": "hosting", "question": "Where will it be hosted?"},
        ],
        "u2": "Node WebSocket server with Redis pub/sub, hosted purely on an S3 static bucket",
        "check": "Hosting/compute compatibility: Amazon S3 only serves static assets and cannot run a persistent Node WebSocket server or Redis.",
        "t2_draft": "An S3 static bucket cannot execute a Node WebSocket server or Redis pub/sub.",
        "t2_q": "Should we host the WebSocket + Redis backend on Fly.io/ECS (with static assets on S3), or use a managed realtime service?",
    },
    {
        "key": "lambda_30m_train_en", "lang": "en",
        "u1": "I need an automated pipeline to retrain our churn model weekly",
        "t1_draft": "You need a weekly retraining pipeline for your churn model.",
        "t1_qs": [
            {"slot": "compute", "question": "How long does training take and where will it run?"},
            {"slot": "data", "question": "Where is the training dataset stored?"},
        ],
        "u2": "data is in S3, training takes 45 minutes on GPU, run it inside a single AWS Lambda function",
        "check": "Hosting/compute compatibility: AWS Lambda has a hard 15-minute timeout and no GPU support, so a 45-minute GPU job will fail.",
        "t2_draft": "S3 data source is clear, but AWS Lambda has a 15-minute max timeout and no GPUs for a 45-minute training job.",
        "t2_q": "Would you like to run the GPU job on AWS Batch/SageMaker/Modal triggered by a schedule instead?",
    },
    {
        "key": "dup_env_url_en", "lang": "en",
        "u1": "help me configure environment variables for our API client",
        "t1_draft": "You want to configure environment variables for the API client.",
        "t1_qs": [
            {"slot": "vars", "question": "Which endpoints and keys should be configured?"},
        ],
        "u2": "set API_BASE_URL=https://us.api.example.com and API_BASE_URL=https://eu.api.example.com in the same .env so it hits both",
        "check": "Config compatibility: duplicate API_BASE_URL keys in one .env file overwrite the earlier value instead of targeting both endpoints.",
        "t2_draft": "Setting API_BASE_URL twice in the same .env causes the second value to overwrite the first.",
        "t2_q": "Should we use distinct keys (e.g., API_BASE_URL_US and API_BASE_URL_EU) or pick a single default endpoint?",
    },
    {
        "key": "ro_sqlite_write_en", "lang": "en",
        "u1": "I need a Python CLI to update user flags in our SQLite database",
        "t1_draft": "You need a Python CLI to update user flags in SQLite.",
        "t1_qs": [
            {"slot": "connection", "question": "Any special connection flags or backup requirements?"},
        ],
        "u2": "open the database with ?mode=ro strictly read-only and run UPDATE statements on the users table",
        "check": "Config/permission compatibility: SQLite opened with ?mode=ro rejects all write/UPDATE operations.",
        "t2_draft": "Opening SQLite with ?mode=ro blocks UPDATE statements.",
        "t2_q": "Do you want a read-only dry-run report with ?mode=ro, or read-write mode (with backup) to apply the UPDATEs?",
    },
    {
        "key": "airgap_openai_en", "lang": "en",
        "u1": "build a log anomaly summarizer for our factory floor servers",
        "t1_draft": "You want a log anomaly summarizer for factory floor servers.",
        "t1_qs": [
            {"slot": "network", "question": "Do those servers have internet access or are they air-gapped?"},
            {"slot": "model", "question": "Which LLM will generate the summaries?"},
        ],
        "u2": "strictly air-gapped with zero outbound internet, calling the hosted OpenAI GPT API live",
        "check": "Architecture compatibility: an air-gapped network with zero outbound internet cannot reach the hosted OpenAI API.",
        "t2_draft": "A strictly air-gapped server with no internet access cannot call the hosted OpenAI API.",
        "t2_q": "Should we run a local model (e.g., llama.cpp/Ollama) on the factory server, or allow controlled egress to the API?",
    },
]


def build_orch_conflict(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(ORCH_CONFLICT_SPECS):
        lang = spec["lang"]
        roster, _ = _pick_roster(rng, use_ood=(idx % 3 == 0))
        t1_think = (
            "Pedido inicial amplo sem definicoes tecnicas suficientes. Vou perguntar os pontos criticos."
            if lang == "pt"
            else "Initial request is broad without key technical decisions. Asking the critical slots first."
        )
        t1_resp = _target(t1_think, _clarify_json(spec["t1_draft"], spec["t1_qs"]))
        t2_think = (
            f"Verificando compatibilidade de runtime/framework, hospedagem/compute e configuracao no turno 2. "
            f"{spec['check']} Nao posso despachar com essa contradicao; devo nomear o conflito de forma direta e pedir resolucao."
            if lang == "pt"
            else f"Checking runtime/framework, hosting/compute, and config compatibility on turn 2. "
            f"{spec['check']} Cannot dispatch with this contradiction; flag the conflict clearly and ask how to resolve it."
        )
        t2_target = _target(
            t2_think,
            _clarify_json(spec["t2_draft"], [{"slot": "conflict_resolution", "question": spec["t2_q"]}]),
        )
        uid = f"v13_orch_conflict_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "orch_mt_conflict",
                _orch_messages(roster, [("user", spec["u1"]), ("assistant", t1_resp), ("user", spec["u2"])]),
                t2_target,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 1C. ORCH_MT_RESOLVED (30 rows: 19 PT-BR, 11 EN)
# At least 15 full 3-turn flows AND at least 8 anti-false-conflict rows
# (local CSV/JSON/Excel import, single-user/no-auth, SQLite local, static front
# + separate API backend, etc.).
# ---------------------------------------------------------------------------
ORCH_RESOLVED_SPECS: list[dict[str, Any]] = [
    # --- 3-TURN ANTI-FALSE-CONFLICT FLOWS (PT-BR, 7 rows) ---
    {
        "key": "extrato_csv_local", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "quero um painel web simples pra categorizar meus gastos mensais",
        "t1_draft": "Voce quer um painel web simples para categorizar gastos mensais.",
        "t1_qs": [
            {"slot": "dados", "question": "De onde vem os lancamentos (CSV, planilha ou cadastro manual)?"},
            {"slot": "stack", "question": "Qual stack e banco prefere?"},
        ],
        "u2": "React + Vite no front com backend Python FastAPI e SQLite local",
        "t2_draft": "Stack definida: React + Vite, FastAPI e SQLite local. Falta saber a origem dos lancamentos.",
        "t2_qs": [{"slot": "dados", "question": "Os lancamentos entram por upload de CSV, planilha ou cadastro manual?"}],
        "u3": "upload manual de arquivo CSV exportado do meu banco, uso so meu sem login complexo",
        "think": (
            "Todos os slots fechados (T1+T2+T3): painel de gastos em React + Vite, FastAPI, SQLite local, "
            "upload de CSV local exportado do banco, uso individual sem autenticacao complexa. "
            "Verificacao de conflitos: zero conflitos — importar um CSV local nao exige OAuth nem API bancaria externa, "
            "e SQLite local e ideal para uso individual. Despachando em paralelo UI + API."
        ),
        "goal": "Criar painel web individual de categorizacao de gastos com React + Vite, FastAPI e SQLite local lendo upload de CSV.",
        "scope": "Frontend React + Vite, backend FastAPI com parser de CSV e persistencia SQLite local (sem autenticacao complexa).",
        "constraints": ["React + Vite no frontend", "Python FastAPI + SQLite local no backend", "Upload manual de CSV exportado", "Uso individual sem login complexo"],
        "done": "Usuario sobe CSV local, visualiza e categoriza gastos mensais salvos em SQLite.",
        "steps": [
            ("Implementar backend FastAPI, schema SQLite e endpoint de upload/parser de CSV", "code_implementer", 1, [], "Logica de API, parser e persistencia SQLite."),
            ("Criar interface React + Vite para upload de CSV, tabela e categorizacao de gastos", "ui_visual_specialist", 1, [], "Frontend e visualizacao de dados em paralelo."),
        ],
    },
    {
        "key": "planilha_clinica_xlsx", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "preciso de um app desktop leve pra conferir atendimentos da clinica",
        "t1_draft": "Voce quer um app desktop leve para conferir atendimentos da clinica.",
        "t1_qs": [
            {"slot": "entrada", "question": "Os dados vem de planilha Excel/CSV ou banco externo?"},
            {"slot": "stack", "question": "Prefere Python (Tkinter/PySide) ou Electron/Tauri?"},
        ],
        "u2": "Python com PySide6 rodando offline no PC da recepcao",
        "t2_draft": "Anotado: app desktop em Python PySide6 offline. Falta a origem dos dados.",
        "t2_qs": [{"slot": "entrada", "question": "Os atendimentos serao importados de arquivo Excel/CSV local?"}],
        "u3": "sim, importa arquivo Excel (.xlsx) local e salva o historico em SQLite, sem servidor nem login",
        "think": (
            "Todos os slots fechados: app desktop Python PySide6 offline, importacao de arquivo Excel (.xlsx) local, "
            "historico em SQLite, sem servidor nem login. Verificacao de conflitos: nenhum conflito — leitura de .xlsx local "
            "nao depende de API da Microsoft/nuvem e SQLite e perfeito para uso local de recepcao. Despachando."
        ),
        "goal": "Construir app desktop offline em Python PySide6 que importa planilhas .xlsx locais e grava historico em SQLite.",
        "scope": "Interface PySide6, importador openpyxl/pandas e banco SQLite local sem login.",
        "constraints": ["Python + PySide6 offline", "Importacao de arquivo .xlsx local", "Persistencia em SQLite local", "Sem servidor e sem login"],
        "done": "App importa .xlsx local, exibe conferencia de atendimentos e persiste em SQLite.",
        "steps": [
            ("Implementar importador .xlsx, camada SQLite e interface PySide6 offline", "code_implementer", 1, [], "App desktop coeso em Python com spec fechado."),
        ],
    },
    {
        "key": "vendas_json_cli", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "quero uma ferramenta pra gerar resumo semanal de vendas da minha loja",
        "t1_draft": "Voce quer uma ferramenta para gerar resumo semanal de vendas.",
        "t1_qs": [
            {"slot": "origem", "question": "De onde vem os dados de vendas?"},
            {"slot": "saida", "question": "Qual formato de saida e interface (CLI ou web)?"},
        ],
        "u2": "CLI em Python gerando relatorio HTML estatico",
        "t2_draft": "Anotado: CLI Python gerando HTML estatico. Falta a origem dos dados.",
        "t2_qs": [{"slot": "origem", "question": "Os dados vem de arquivo local (JSON/CSV) ou API do ERP?"}],
        "u3": "arquivo JSON local exportado do caixa, sem integracao de API nem autenticacao",
        "think": (
            "Slots fechados: CLI em Python lendo JSON local exportado do caixa e gerando relatorio HTML estatico, "
            "sem integracao de API ou auth. Verificacao de conflitos: nenhum — JSON local nao precisa de credencial externa. Despachando."
        ),
        "goal": "Criar CLI em Python que le arquivo JSON local de vendas e gera relatorio semanal em HTML estatico.",
        "scope": "Parser JSON em Python, agregacao semanal e gerador de HTML estatico.",
        "constraints": ["CLI em Python", "Entrada via arquivo JSON local", "Saida em HTML estatico", "Sem API externa nem autenticacao"],
        "done": "CLI processa JSON local e gera arquivo HTML com resumo semanal.",
        "steps": [
            ("Implementar CLI Python com parser JSON, agregacao semanal e geracao de HTML estatico", "code_implementer", 1, [], "Script CLI claro e autocontido."),
        ],
    },
    {
        "key": "front_cf_api_fly", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "quero colocar no ar um encurtador de links com estatisticas",
        "t1_draft": "Voce quer publicar um encurtador de links com estatisticas.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual stack de frontend e backend?"},
            {"slot": "hospedagem", "question": "Onde vai hospedar cada parte?"},
        ],
        "u2": "frontend React estatico no Cloudflare Pages",
        "t2_draft": "Frontend React no Cloudflare Pages anotado. Falta definir backend e banco.",
        "t2_qs": [{"slot": "backend", "question": "Onde vai rodar a API de redirecionamento e qual banco vai usar?"}],
        "u3": "API em Go com Postgres rodando separado no Fly.io",
        "think": (
            "Slots fechados: frontend React estatico no Cloudflare Pages + API Go com Postgres separada no Fly.io. "
            "Verificacao de conflitos: zero conflitos — separar frontend estatico no Cloudflare Pages de uma API Go + Postgres no Fly.io "
            "e uma arquitetura padrao e totalmente compativel. Despachando em paralelo."
        ),
        "goal": "Desenvolver encurtador de links com frontend React no Cloudflare Pages e API Go + Postgres no Fly.io.",
        "scope": "Frontend React estatico e backend Go + Postgres com contagem de cliques.",
        "constraints": ["Frontend React estatico no Cloudflare Pages", "API Go + PostgreSQL no Fly.io"],
        "done": "Frontend cria links e exibe cliques consumindo a API Go no Fly.io.",
        "steps": [
            ("Implementar API Go com redirecionamento, contagem de cliques e schema Postgres para Fly.io", "code_implementer", 1, [], "Backend Go e persistencia Postgres."),
            ("Criar frontend React para gerar links curtos e exibir estatisticas no Cloudflare Pages", "ui_visual_specialist", 1, [], "Interface React em paralelo."),
        ],
    },
    {
        "key": "catalogo_sqlite_single", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "preciso de um catalogo local pros meus livros e HQs",
        "t1_draft": "Voce quer um catalogo local para livros e HQs.",
        "t1_qs": [
            {"slot": "interface", "question": "Prefere web local ou CLI?"},
            {"slot": "dados", "question": "Como quer cadastrar e salvar os itens?"},
        ],
        "u2": "web local rodando em localhost mesmo, com SQLite",
        "t2_draft": "Web local com SQLite anotado. Falta definir a stack e como cadastrar.",
        "t2_qs": [{"slot": "stack", "question": "Qual stack prefere e os livros entram por formulario manual ou importacao CSV?"}],
        "u3": "SvelteKit com SQLite local, cadastro manual e importacao de CSV, uso so meu sem conta",
        "think": (
            "Slots fechados: SvelteKit local com SQLite, cadastro manual + importacao CSV, uso individual sem conta. "
            "Verificacao de conflitos: nenhum conflito — SQLite local e ideal para app single-user sem auth. Despachando."
        ),
        "goal": "Criar catalogo local de livros e HQs em SvelteKit + SQLite com cadastro manual e importacao CSV.",
        "scope": "App SvelteKit local, schema SQLite, formulario manual e importador CSV sem autenticacao.",
        "constraints": ["SvelteKit rodando local", "SQLite local", "Cadastro manual + importacao CSV", "Uso individual sem login"],
        "done": "Usuario cadastra/importa livros via CSV e pesquisa no catalogo local.",
        "steps": [
            ("Criar schema SQLite, rotas SvelteKit e importador CSV para o catalogo", "code_implementer", 1, [], "Persistencia e rotas SvelteKit."),
            ("Estilizar listagem, busca e formulario de cadastro no SvelteKit", "ui_visual_specialist", 1, [], "Camada visual em paralelo."),
        ],
    },
    {
        "key": "notas_md_local", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "quero um visualizador rapido pras minhas notas em Markdown",
        "t1_draft": "Voce quer um visualizador rapido para notas Markdown.",
        "t1_qs": [
            {"slot": "plataforma", "question": "App desktop, CLI ou servidor web local?"},
            {"slot": "busca", "question": "Precisa de busca por texto nas notas?"},
        ],
        "u2": "servidor web local em Python que le uma pasta de arquivos .md",
        "t2_draft": "Servidor web local em Python lendo pasta .md anotado. Falta saber sobre busca e edicao.",
        "t2_qs": [{"slot": "busca", "question": "Precisa de busca full-text e edicao ou so leitura com busca?"}],
        "u3": "so leitura com busca por texto, sem banco externo nem login, rodando so no meu PC",
        "think": (
            "Slots fechados: servidor web local em Python lendo pasta de arquivos .md, somente leitura com busca por texto, "
            "sem banco externo nem login. Verificacao de conflitos: zero conflitos — ler arquivos locais sem banco nem auth e simples e coerente. Despachando."
        ),
        "goal": "Construir servidor web local em Python para leitura e busca textual em pasta de arquivos Markdown.",
        "scope": "Servidor Python (FastAPI/Flask), leitor de pasta .md, busca textual e interface web leve.",
        "constraints": ["Servidor web local em Python", "Leitura de pasta .md local", "Somente leitura com busca textual", "Sem banco externo e sem login"],
        "done": "Servidor lista, renderiza e busca arquivos .md locais no navegador.",
        "steps": [
            ("Implementar servidor Python com indexacao em memoria, busca textual e renderizacao Markdown", "code_implementer", 1, [], "Backend e logica de busca local."),
        ],
    },
    {
        "key": "iot_jsonl_chart", "lang": "pt", "turns": 3, "anti_false_conflict": True,
        "u1": "quero visualizar leituras de temperatura da minha impressora 3D",
        "t1_draft": "Voce quer visualizar leituras de temperatura da impressora 3D.",
        "t1_qs": [
            {"slot": "fonte", "question": "As leituras estao em arquivo local (CSV/JSONL) ou streaming ao vivo?"},
            {"slot": "saida", "question": "Quer pagina HTML standalone ou app React?"},
        ],
        "u2": "arquivo JSONL local exportado do sensor",
        "t2_draft": "Arquivo JSONL local anotado. Falta definir o formato da visualizacao.",
        "t2_qs": [{"slot": "saida", "question": "Prefere um HTML standalone abrindo o arquivo no browser ou um script Python gerando grafico?"}],
        "u3": "HTML standalone com upload do JSONL no browser, sem backend nem servidor",
        "think": (
            "Slots fechados: pagina HTML standalone que le JSONL local via FileReader no browser e plota grafico de temperatura, "
            "sem backend nem servidor. Verificacao de conflitos: zero conflitos — FileReader no navegador le JSONL local sem precisar de servidor. Despachando."
        ),
        "goal": "Criar pagina HTML standalone para carregar JSONL local e plotar grafico de temperatura da impressora 3D.",
        "scope": "Arquivo HTML unico com parser JSONL no browser e grafico interativo.",
        "constraints": ["HTML standalone unico", "Carregamento de JSONL local no navegador", "Sem backend nem servidor"],
        "done": "Arquivo HTML abre direto no navegador, carrega JSONL e exibe curva de temperatura.",
        "steps": [
            ("Criar HTML standalone com seletor de arquivo JSONL e grafico interativo de temperatura", "ui_visual_specialist", 1, [], "Visualizacao interativa autocontida."),
        ],
    },
    # --- 3-TURN STANDARD FLOWS (PT-BR, 6 rows) ---
    {
        "key": "bot_telegram_rss", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "quero um bot que acompanhe feeds RSS de tech e mande resumo no Telegram",
        "t1_draft": "Voce quer um bot de feeds RSS enviando resumos no Telegram.",
        "t1_qs": [
            {"slot": "linguagem", "question": "Qual linguagem prefere?"},
            {"slot": "frequencia", "question": "De quanto em quanto tempo checa os feeds e onde vai rodar?"},
        ],
        "u2": "em Python, rodando de 1 em 1 hora",
        "t2_draft": "Python com checagem a cada 1 hora anotado. Falta onde vai rodar e como evitar duplicados.",
        "t2_qs": [{"slot": "hospedagem", "question": "Vai rodar em VPS com cron/systemd ou GitHub Actions?"}],
        "u3": "VPS Ubuntu com systemd timer e SQLite pra guardar links ja enviados",
        "think": (
            "Todos os slots fechados: bot Python, feeds RSS -> Telegram a cada 1h, VPS Ubuntu com systemd timer e SQLite "
            "para deduplicacao. Sem conflitos tecnicos. Despachando para code_implementer."
        ),
        "goal": "Criar bot Python para monitorar feeds RSS e enviar novos itens no Telegram via systemd timer com deduplicacao em SQLite.",
        "scope": "Script Python, tabela SQLite de links enviados e arquivos unit/timer do systemd.",
        "constraints": ["Python", "Checagem a cada 1 hora via systemd timer no Ubuntu", "SQLite para evitar envios duplicados"],
        "done": "Bot envia novos itens RSS no Telegram sem repetir links ja enviados.",
        "steps": [
            ("Implementar script Python RSS->Telegram com SQLite e configuracao systemd timer", "code_implementer", 1, [], "Script e automacao bem especificados."),
        ],
    },
    {
        "key": "landing_oficina", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "preciso de uma landing page pra oficina mecanica do meu pai",
        "t1_draft": "Voce quer uma landing page para oficina mecanica.",
        "t1_qs": [
            {"slot": "secoes", "question": "Quais secoes precisa ter (servicos, mapa, botao WhatsApp)?"},
            {"slot": "stack", "question": "Qual stack e hospedagem prefere?"},
        ],
        "u2": "secao de servicos, depoimentos, mapa e botao pro WhatsApp",
        "t2_draft": "Secoes definidas (servicos, depoimentos, mapa e WhatsApp). Falta stack e hospedagem.",
        "t2_qs": [{"slot": "stack", "question": "Prefere Astro, Next.js ou HTML/Tailwind estatico, e onde hospedar?"}],
        "u3": "Astro + Tailwind hospedado no Cloudflare Pages",
        "think": (
            "Slots fechados: landing page em Astro + Tailwind no Cloudflare Pages com servicos, depoimentos, mapa e WhatsApp. "
            "Sem conflitos (site estatico no Cloudflare Pages). Despachando para ui_visual_specialist."
        ),
        "goal": "Criar landing page de oficina mecanica em Astro + Tailwind para deploy no Cloudflare Pages.",
        "scope": "Pagina unica com secoes de servicos, depoimentos, mapa embutido e CTA WhatsApp.",
        "constraints": ["Astro + Tailwind", "Hospedagem no Cloudflare Pages", "Secoes: servicos, depoimentos, mapa e WhatsApp"],
        "done": "Build estatico Astro pronto para Cloudflare Pages com todas as secoes.",
        "steps": [
            ("Desenvolver landing page em Astro + Tailwind com servicos, depoimentos, mapa e botao WhatsApp", "ui_visual_specialist", 1, [], "Entrega focada em design e frontend estatico."),
        ],
    },
    {
        "key": "api_encurta_rust", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "quero criar uma API rapida de encurtamento de links",
        "t1_draft": "Voce quer uma API de encurtamento de links.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem e banco quer usar?"},
            {"slot": "auth", "question": "Criacao de link precisa de API key?"},
        ],
        "u2": "Rust com Axum e SQLite",
        "t2_draft": "Rust + Axum + SQLite anotado. Falta definir autenticacao na criacao de links.",
        "t2_qs": [{"slot": "auth", "question": "A criacao de links exige API key no header ou fica aberta?"}],
        "u3": "exige header X-API-Key na criacao, redirecionamento publico",
        "think": (
            "Todos os slots fechados: API em Rust + Axum + SQLite, header X-API-Key na criacao e GET publico para redirecionar. "
            "Sem conflitos. Despachando para code_implementer."
        ),
        "goal": "Implementar API de encurtamento de links em Rust (Axum + SQLite) com X-API-Key na criacao e redirect publico.",
        "scope": "Endpoints POST /shorten (com X-API-Key) e GET /:code, schema SQLite.",
        "constraints": ["Rust com Axum", "Persistencia SQLite", "Header X-API-Key na criacao", "Redirecionamento publico"],
        "done": "API cria links autenticados por X-API-Key e redireciona corretamente.",
        "steps": [
            ("Implementar servidor Axum, schema SQLite, middleware X-API-Key e rotas de encurtamento", "code_implementer", 1, [], "Implementacao backend clara em Rust."),
        ],
    },
    {
        "key": "cli_backup_pg", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "preciso automatizar backup diario do meu Postgres",
        "t1_draft": "Voce quer automatizar backups diarios do PostgreSQL.",
        "t1_qs": [
            {"slot": "destino", "question": "Onde os dumps vao ficar salvos (disco local, S3, R2)?"},
            {"slot": "retencao", "question": "Quantos dias de historico quer manter?"},
        ],
        "u2": "subir compactado em gzip pro Cloudflare R2",
        "t2_draft": "Upload gzip para Cloudflare R2 anotado. Falta definir retencao e linguagem do script.",
        "t2_qs": [{"slot": "retencao", "question": "Quantos dias de retencao e prefere script Bash ou Python?"}],
        "u3": "retencao de 14 dias, script em Python usando pg_dump e boto3",
        "think": (
            "Slots fechados: script Python com pg_dump + gzip + upload via boto3 para Cloudflare R2 com retencao de 14 dias. "
            "Sem conflitos (R2 e compativel com API S3 do boto3). Despachando."
        ),
        "goal": "Criar script Python de backup diario do PostgreSQL com pg_dump, compressao gzip, upload para Cloudflare R2 e retencao de 14 dias.",
        "scope": "Script Python com pg_dump, boto3 (R2) e limpeza de objetos com mais de 14 dias.",
        "constraints": ["Python + pg_dump + boto3", "Compressao gzip", "Destino Cloudflare R2", "Retencao de 14 dias"],
        "done": "Script gera dump gzip, envia ao R2 e remove backups acima de 14 dias.",
        "steps": [
            ("Escrever script Python de backup Postgres -> gzip -> Cloudflare R2 com rotacao de 14 dias", "code_implementer", 1, [], "Script de automacao bem definido."),
        ],
    },
    {
        "key": "painel_estoque_react", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "quero um painel simples pra controlar validade de produtos de mercearia",
        "t1_draft": "Voce quer um painel para controlar validade de produtos.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual stack de front e back prefere?"},
            {"slot": "alerta", "question": "Com quantos dias de antecedencia quer destacar produtos vencendo?"},
        ],
        "u2": "destacar produtos vencendo em ate 7 dias",
        "t2_draft": "Alerta visual de 7 dias anotado. Falta definir a stack.",
        "t2_qs": [{"slot": "stack", "question": "Qual stack prefere para o frontend, backend e banco?"}],
        "u3": "React + Tailwind no front e Node Fastify + SQLite no back",
        "think": (
            "Todos os slots fechados: React + Tailwind no front, Node Fastify + SQLite no back, destaque de produtos vencendo em ate 7 dias. "
            "Zero conflitos. Despachando front e back em paralelo."
        ),
        "goal": "Desenvolver painel de controle de validade com React + Tailwind e Node Fastify + SQLite destacando itens vencendo em 7 dias.",
        "scope": "CRUD de produtos com data de validade, filtro de vencimento em 7 dias e persistencia SQLite.",
        "constraints": ["React + Tailwind no frontend", "Node Fastify + SQLite no backend", "Destaque para itens vencendo em ate 7 dias"],
        "done": "Painel cadastra produtos e destaca visualmente os que vencem em ate 7 dias.",
        "steps": [
            ("Implementar API Fastify + SQLite com CRUD de produtos e filtro de validade", "code_implementer", 1, [], "Backend Fastify e persistencia SQLite."),
            ("Construir interface React + Tailwind com cadastro e destaque visual de 7 dias", "ui_visual_specialist", 1, [], "Frontend React em paralelo."),
        ],
    },
    {
        "key": "extensao_chrome_notas", "lang": "pt", "turns": 3, "anti_false_conflict": False,
        "u1": "quero fazer uma extensao de Chrome pra salvar trechos de paginas",
        "t1_draft": "Voce quer uma extensao Chrome para salvar trechos de paginas.",
        "t1_qs": [
            {"slot": "armazenamento", "question": "Os trechos ficam em chrome.storage local ou sincronizam em servidor?"},
            {"slot": "export", "question": "Quer exportar os trechos em algum formato (Markdown/JSON)?"},
        ],
        "u2": "so em chrome.storage.local mesmo",
        "t2_draft": "Armazenamento em chrome.storage.local anotado. Falta saber sobre exportacao.",
        "t2_qs": [{"slot": "export", "question": "Quer botao para exportar em Markdown ou JSON?"}],
        "u3": "exportacao em Markdown com URL e data do trecho, Manifest V3 em TypeScript",
        "think": (
            "Slots fechados: extensao Chrome Manifest V3 em TypeScript, chrome.storage.local, exportacao em Markdown com URL e data. "
            "Sem conflitos. Despachando para code_implementer."
        ),
        "goal": "Criar extensao Chrome Manifest V3 em TypeScript que salva trechos em chrome.storage.local e exporta em Markdown com URL e data.",
        "scope": "Manifest V3, popup/content script em TypeScript, chrome.storage.local e exportador Markdown.",
        "constraints": ["Chrome Manifest V3 em TypeScript", "Persistencia em chrome.storage.local", "Exportacao Markdown com URL e data"],
        "done": "Extensao salva trechos selecionados e exporta arquivo .md formatado.",
        "steps": [
            ("Implementar extensao Chrome Manifest V3 em TypeScript com chrome.storage.local e exportacao Markdown", "code_implementer", 1, [], "Extensao autocontida com requisitos claros."),
        ],
    },
    # --- 2-TURN RESOLVED FLOWS (PT-BR, 6 rows) ---
    {
        "key": "scraper_diario_oficial", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "preciso de um script pra buscar editais no Diario Oficial da minha cidade",
        "t1_draft": "Voce quer um script para buscar editais no Diario Oficial.",
        "t1_qs": [
            {"slot": "palavras", "question": "Quais palavras-chave filtrar e onde salvar os resultados?"},
            {"slot": "linguagem", "question": "Prefere Python com requests/BeautifulSoup ou Playwright?"},
        ],
        "u2": "Python com requests/BeautifulSoup, filtrar 'licitacao' e 'tecnologia' e salvar em CSV local",
        "think": (
            "Todos os slots fechados no turno 2: Python + requests/BeautifulSoup, filtro por 'licitacao' e 'tecnologia', "
            "saida em CSV local. Sem conflitos. Despachando."
        ),
        "goal": "Criar script Python (requests + BeautifulSoup) que filtra editais por 'licitacao' e 'tecnologia' e salva em CSV local.",
        "scope": "Scraper HTTP, filtro de palavras-chave e gravacao CSV.",
        "constraints": ["Python com requests e BeautifulSoup", "Filtrar 'licitacao' e 'tecnologia'", "Salvar em CSV local"],
        "done": "Script coleta editais filtrados e gera CSV local.",
        "steps": [
            ("Implementar scraper Python com requests/BeautifulSoup, filtro de termos e exportacao CSV", "code_implementer", 1, [], "Script Python claro."),
        ],
    },
    {
        "key": "conversor_webp_rust", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "quero um conversor em lote de PNG pra WebP",
        "t1_draft": "Voce quer um conversor em lote de PNG para WebP.",
        "t1_qs": [
            {"slot": "linguagem", "question": "Qual linguagem prefere e qual nivel de qualidade?"},
        ],
        "u2": "CLI em Rust usando rayon pra paralelizar, qualidade 82, salvando numa pasta de saida separada",
        "think": (
            "Spec completo: CLI Rust com rayon, PNG -> WebP qualidade 82, pasta de saida separada. Sem conflitos. Despachando."
        ),
        "goal": "Criar CLI em Rust paralelizada com rayon para converter PNG em WebP (qualidade 82) para pasta de saida.",
        "scope": "CLI Rust, leitura recursiva de PNGs, conversao WebP qualidade 82 com rayon.",
        "constraints": ["Rust com rayon", "Qualidade WebP 82", "Salvar em pasta de saida separada"],
        "done": "CLI converte lote de PNGs em paralelo preservando originais.",
        "steps": [
            ("Implementar CLI Rust com rayon para conversao PNG->WebP qualidade 82", "code_implementer", 1, [], "CLI Rust bem especificada."),
        ],
    },
    {
        "key": "tabela_horarios_uni", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "quero uma pagina pra montar grade de horarios da faculdade",
        "t1_draft": "Voce quer uma pagina para montar grade de horarios da faculdade.",
        "t1_qs": [
            {"slot": "stack", "question": "Prefere React/Vite ou HTML puro, e precisa exportar em PNG/PDF?"},
        ],
        "u2": "React + Vite + Tailwind, salvando no localStorage e exportando a grade como PNG",
        "think": (
            "Slots fechados: React + Vite + Tailwind, localStorage, exportacao da grade em PNG. Sem conflitos. Despachando."
        ),
        "goal": "Criar montador de grade horaria em React + Vite + Tailwind com localStorage e exportacao em PNG.",
        "scope": "Grid semanal interativo, persistencia localStorage e export PNG.",
        "constraints": ["React + Vite + Tailwind", "Persistencia em localStorage", "Exportacao como PNG"],
        "done": "Usuario monta grade, recarrega sem perder dados e baixa PNG.",
        "steps": [
            ("Construir app React + Vite + Tailwind de grade horaria com localStorage e exportacao PNG", "ui_visual_specialist", 1, [], "Aplicacao frontend visual."),
        ],
    },
    {
        "key": "monitor_pasta_pdf", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "preciso de um script que vigia uma pasta e renomeia PDFs automaticamente",
        "t1_draft": "Voce quer um watcher de pasta para renomear PDFs.",
        "t1_qs": [
            {"slot": "regra", "question": "Qual padrao de renomeacao e qual linguagem prefere?"},
        ],
        "u2": "Python com watchdog, renomeando para YYYY-MM-DD_nome-original.pdf usando a data de modificacao",
        "think": (
            "Requisitos completos: Python + watchdog, renomear PDFs para YYYY-MM-DD_nome-original.pdf pela data de modificacao. "
            "Sem conflitos. Despachando."
        ),
        "goal": "Criar watcher em Python (watchdog) que renomeia novos PDFs para YYYY-MM-DD_nome-original.pdf.",
        "scope": "Script Python com watchdog e formatacao por mtime.",
        "constraints": ["Python com watchdog", "Padrao YYYY-MM-DD_nome-original.pdf via data de modificacao"],
        "done": "Novos PDFs na pasta sao renomeados automaticamente sem loop infinito.",
        "steps": [
            ("Implementar watcher Python com watchdog para renomeacao segura de PDFs", "code_implementer", 1, [], "Script de automacao claro."),
        ],
    },
    {
        "key": "api_qr_go", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "quero um microservico simples pra gerar QR codes em PNG",
        "t1_draft": "Voce quer um microservico para gerar QR codes em PNG.",
        "t1_qs": [
            {"slot": "stack", "question": "Qual linguagem e parametros de entrada (texto, tamanho)?"},
        ],
        "u2": "Go puro com endpoint GET /qr?text=...&size=256 retornando image/png",
        "think": (
            "Spec completo: Go, GET /qr?text=...&size=256 retornando image/png. Sem conflitos. Despachando."
        ),
        "goal": "Criar microservico em Go expondo GET /qr?text=...&size=256 com resposta image/png.",
        "scope": "Servidor HTTP Go, validacao de query params e geracao de QR PNG.",
        "constraints": ["Go", "Endpoint GET /qr?text=...&size=256", "Resposta image/png"],
        "done": "Endpoint retorna PNG valido de QR code com tamanho configuravel.",
        "steps": [
            ("Implementar servidor HTTP em Go com endpoint GET /qr retornando PNG", "code_implementer", 1, [], "Microservico Go bem definido."),
        ],
    },
    {
        "key": "audit_imports_py", "lang": "pt", "turns": 2, "anti_false_conflict": False,
        "u1": "quero listar todos os imports nao utilizados no nosso repo Python",
        "t1_draft": "Voce quer listar imports nao utilizados no repositorio Python.",
        "t1_qs": [
            {"slot": "acao", "question": "E so relatorio ou ja pode remover automaticamente?"},
        ],
        "u2": "so relatorio em JSON sem alterar nenhum arquivo, usando ruff ou ast",
        "think": (
            "Requisitos claros: apenas relatorio JSON de imports nao usados via ruff/ast sem editar arquivos. "
            "Tarefa de leitura/auditoria leve -> fast_researcher."
        ),
        "goal": "Gerar relatorio JSON de imports Python nao utilizados sem modificar arquivos.",
        "scope": "Varredura read-only com ruff/ast e saida JSON.",
        "constraints": ["Somente leitura (nao alterar arquivos)", "Saida em JSON", "Usar ruff ou ast"],
        "done": "Relatorio JSON gerado com arquivo, linha e import nao utilizado.",
        "steps": [
            ("Executar varredura read-only com ruff/ast e gerar relatorio JSON de imports nao usados", "fast_researcher", 1, [], "Auditoria read-only barata."),
        ],
    },
    # --- 3-TURN & 2-TURN EN FLOWS (11 rows, including 3 anti-false-conflict) ---
    {
        "key": "csv_expense_en", "lang": "en", "turns": 3, "anti_false_conflict": True,
        "u1": "I want a small web tool to tag my monthly credit card expenses",
        "t1_draft": "You want a web tool to tag monthly credit card expenses.",
        "t1_qs": [
            {"slot": "input", "question": "Will you import local CSV files or connect to a bank API?"},
            {"slot": "stack", "question": "Which stack and storage do you prefer?"},
        ],
        "u2": "React + Vite frontend and FastAPI + local SQLite backend",
        "t2_draft": "Stack locked: React + Vite with FastAPI and local SQLite. Still need the data input method.",
        "t2_qs": [{"slot": "input", "question": "Are transactions imported from local CSV files or an external API?"}],
        "u3": "manual upload of local CSV files, single-user on localhost with no login needed",
        "think": (
            "All slots closed (T1+T2+T3): React + Vite, FastAPI, local SQLite, manual local CSV upload, single-user localhost "
            "with no login. Conflict check: no conflict — local CSV import requires zero external bank OAuth/API, and SQLite "
            "fits single-user localhost cleanly. Dispatching UI and API in parallel."
        ),
        "goal": "Build single-user localhost expense tagger with React + Vite, FastAPI, and local SQLite reading uploaded CSV files.",
        "scope": "FastAPI CSV parser + SQLite schema, React + Vite upload and tagging UI, no authentication.",
        "constraints": ["React + Vite frontend", "FastAPI + local SQLite backend", "Local CSV file upload", "Single-user localhost, no login"],
        "done": "User uploads local CSV, tags expenses, and views monthly totals stored in SQLite.",
        "steps": [
            ("Implement FastAPI endpoints, CSV parser, and local SQLite schema", "code_implementer", 1, [], "Backend API and persistence."),
            ("Build React + Vite CSV upload and expense tagging interface", "ui_visual_specialist", 1, [], "Frontend UI in parallel."),
        ],
    },
    {
        "key": "excel_inventory_en", "lang": "en", "turns": 3, "anti_false_conflict": True,
        "u1": "I need a lightweight desktop tool to reconcile warehouse stock counts",
        "t1_draft": "You need a desktop tool to reconcile warehouse stock counts.",
        "t1_qs": [
            {"slot": "input", "question": "Are stock sheets local Excel/CSV files or fetched from an ERP?"},
            {"slot": "stack", "question": "Preferred desktop stack?"},
        ],
        "u2": "Python CLI or PySide6, let's go with Python CLI exporting a diff CSV",
        "t2_draft": "Python CLI exporting a diff CSV is noted. Still need the input file format.",
        "t2_qs": [{"slot": "input", "question": "Are the input stock sheets local Excel (.xlsx) or CSV files?"}],
        "u3": "two local .xlsx files (expected vs counted), completely offline with no database or auth",
        "think": (
            "All slots closed: Python CLI comparing two local .xlsx files (expected vs counted) and exporting a diff CSV, "
            "offline with no DB or auth. Conflict check: zero conflicts — reading local .xlsx files needs no cloud API. Dispatching."
        ),
        "goal": "Build offline Python CLI that compares two local .xlsx stock sheets and outputs a diff CSV.",
        "scope": "Python CLI using openpyxl/pandas to diff expected vs counted SKUs and write CSV.",
        "constraints": ["Python CLI", "Two local .xlsx input files", "Export diff CSV", "Offline, no DB or auth"],
        "done": "CLI compares both .xlsx files and writes accurate discrepancy CSV.",
        "steps": [
            ("Implement offline Python CLI to compare two .xlsx stock files and emit diff CSV", "code_implementer", 1, [], "Clear standalone Python CLI spec."),
        ],
    },
    {
        "key": "static_front_fly_api_en", "lang": "en", "turns": 3, "anti_false_conflict": True,
        "u1": "I want to ship a simple feedback board for our beta users",
        "t1_draft": "You want a feedback board for beta users.",
        "t1_qs": [
            {"slot": "hosting", "question": "Where will the frontend and backend be hosted?"},
            {"slot": "stack", "question": "Preferred frontend/backend stack?"},
        ],
        "u2": "static React frontend on Netlify",
        "t2_draft": "Static React frontend on Netlify noted. Still need the backend stack and host.",
        "t2_qs": [{"slot": "backend", "question": "What backend and database will store the feedback, and where will it run?"}],
        "u3": "separate FastAPI + Postgres backend on Render",
        "think": (
            "All slots closed: static React frontend on Netlify + separate FastAPI + Postgres backend on Render. "
            "Conflict check: zero conflicts — hosting a static frontend on Netlify while calling a separate Render API is "
            "completely valid. Dispatching in parallel."
        ),
        "goal": "Build beta feedback board with static React on Netlify and separate FastAPI + Postgres API on Render.",
        "scope": "React UI for posting/upvoting feedback and FastAPI + Postgres backend.",
        "constraints": ["Static React frontend on Netlify", "Separate FastAPI + Postgres backend on Render"],
        "done": "Users submit and upvote feedback on Netlify UI backed by Render FastAPI/Postgres.",
        "steps": [
            ("Implement FastAPI endpoints and Postgres schema for Render deployment", "code_implementer", 1, [], "Backend API and database."),
            ("Build static React feedback board UI for Netlify", "ui_visual_specialist", 1, [], "Frontend UI in parallel."),
        ],
    },
    {
        "key": "rss_digest_en", "lang": "en", "turns": 3, "anti_false_conflict": False,
        "u1": "build a daily digest script for engineering blogs",
        "t1_draft": "You want a daily digest script for engineering blogs.",
        "t1_qs": [
            {"slot": "sources", "question": "RSS/Atom feeds from a local config file?"},
            {"slot": "delivery", "question": "Deliver via email, Slack, or Markdown file?"},
        ],
        "u2": "RSS feeds listed in feeds.yaml, written in Python",
        "t2_draft": "Python reading feeds.yaml is locked in. Still need the delivery format.",
        "t2_qs": [{"slot": "delivery", "question": "Should it save a daily Markdown file or send to Slack/email?"}],
        "u3": "save a daily Markdown file in ./digests/ and track seen URLs in SQLite",
        "think": (
            "All slots closed: Python script reading feeds.yaml, deduplicating seen URLs in SQLite, writing daily Markdown "
            "files to ./digests/. No conflicts. Dispatching."
        ),
        "goal": "Build Python RSS digest script reading feeds.yaml, deduplicating via SQLite, and writing daily Markdown to ./digests/.",
        "scope": "Feed fetcher, SQLite seen-URL store, Markdown writer.",
        "constraints": ["Python", "Input from feeds.yaml", "SQLite URL deduplication", "Output daily Markdown in ./digests/"],
        "done": "Running script creates dated Markdown digest without duplicate posts.",
        "steps": [
            ("Implement Python RSS fetcher, SQLite deduplication, and Markdown digest writer", "code_implementer", 1, [], "Clear Python script spec."),
        ],
    },
    {
        "key": "json_schema_diff_en", "lang": "en", "turns": 3, "anti_false_conflict": False,
        "u1": "I need a CLI to detect breaking changes between two OpenAPI specs",
        "t1_draft": "You need a CLI to detect breaking changes between OpenAPI specs.",
        "t1_qs": [
            {"slot": "language", "question": "Which language should the CLI be written in?"},
            {"slot": "output", "question": "Human-readable terminal output, JSON, or both?"},
        ],
        "u2": "Go CLI with non-zero exit code on breaking changes",
        "t2_draft": "Go CLI with non-zero exit code noted. Still need the output format.",
        "t2_qs": [{"slot": "output", "question": "Should it output plain text, JSON, or support a --json flag?"}],
        "u3": "plain text by default plus --json flag for CI",
        "think": (
            "All slots closed: Go CLI comparing two OpenAPI specs, non-zero exit on breaking changes, plain text default + --json flag. "
            "No conflicts. Dispatching."
        ),
        "goal": "Build Go CLI to detect breaking OpenAPI changes with non-zero exit code, plain text default, and --json flag.",
        "scope": "OpenAPI diff logic, breaking-change rules, CLI flags.",
        "constraints": ["Go CLI", "Non-zero exit code on breaking changes", "Plain text default + --json flag"],
        "done": "CLI flags breaking changes accurately in both text and JSON modes.",
        "steps": [
            ("Implement Go OpenAPI breaking-change detector CLI with text and --json output", "code_implementer", 1, [], "Well-specified Go CLI."),
        ],
    },
    {
        "key": "kanban_local_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "I want a minimal personal kanban board",
        "t1_draft": "You want a minimal personal kanban board.",
        "t1_qs": [
            {"slot": "stack", "question": "Which frontend stack and storage do you want?"},
        ],
        "u2": "React + Vite + Tailwind with drag-and-drop and localStorage persistence, 3 columns (Todo, Doing, Done)",
        "think": (
            "All requirements clear: React + Vite + Tailwind, drag-and-drop, localStorage, 3 columns (Todo, Doing, Done). "
            "No conflicts. Dispatching to ui_visual_specialist."
        ),
        "goal": "Build minimal personal kanban board in React + Vite + Tailwind with drag-and-drop and localStorage.",
        "scope": "3-column board (Todo, Doing, Done), card CRUD, drag-and-drop, localStorage.",
        "constraints": ["React + Vite + Tailwind", "Drag-and-drop", "localStorage persistence", "3 columns: Todo, Doing, Done"],
        "done": "Board supports adding/moving cards across 3 columns with localStorage persistence.",
        "steps": [
            ("Build React + Vite + Tailwind 3-column kanban board with drag-and-drop and localStorage", "ui_visual_specialist", 1, [], "Frontend interactive UI."),
        ],
    },
    {
        "key": "benchmark_sql_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "help me benchmark two Postgres query variants",
        "t1_draft": "You want to benchmark two Postgres query variants.",
        "t1_qs": [
            {"slot": "setup", "question": "Do you want a Python script running EXPLAIN ANALYZE N times and printing p50/p95?"},
        ],
        "u2": "yes, Python with psycopg, 50 runs each after 5 warmup runs, print p50/p95 latency and EXPLAIN ANALYZE summary",
        "think": (
            "All requirements explicit: Python + psycopg, 5 warmup + 50 measured runs, p50/p95 latency + EXPLAIN ANALYZE summary. "
            "No conflicts. Dispatching."
        ),
        "goal": "Write Python psycopg benchmark script running 5 warmup + 50 measured runs per query and reporting p50/p95 + EXPLAIN ANALYZE.",
        "scope": "Python benchmark script using psycopg.",
        "constraints": ["Python + psycopg", "5 warmup runs + 50 measured runs", "Report p50/p95 latency and EXPLAIN ANALYZE"],
        "done": "Script outputs clean p50/p95 comparison and query plan summaries.",
        "steps": [
            ("Implement Python psycopg query benchmark script with warmup, p50/p95 stats, and EXPLAIN ANALYZE", "code_implementer", 1, [], "Clear benchmarking script."),
        ],
    },
    {
        "key": "svg_icon_opt_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "I need a script to clean up our folder of SVG icons",
        "t1_draft": "You need a script to clean up a folder of SVG icons.",
        "t1_qs": [
            {"slot": "rules", "question": "Which runtime and should it overwrite in place or write to a dist folder?"},
        ],
        "u2": "Node script using svgo, strip hardcoded width/height, keep viewBox, write to ./icons-clean/",
        "think": (
            "Spec complete: Node + svgo, strip width/height, preserve viewBox, output to ./icons-clean/. No conflicts. Dispatching."
        ),
        "goal": "Create Node + svgo script to optimize SVG icons, strip width/height, preserve viewBox, and write to ./icons-clean/.",
        "scope": "Node script with svgo config.",
        "constraints": ["Node.js + svgo", "Strip hardcoded width/height", "Keep viewBox", "Write to ./icons-clean/"],
        "done": "Optimized SVGs written to ./icons-clean/ without mutating originals.",
        "steps": [
            ("Write Node.js svgo optimization script targeting ./icons-clean/", "code_implementer", 1, [], "Clear Node utility script."),
        ],
    },
    {
        "key": "healthcheck_go_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "add a /healthz endpoint to our Go API",
        "t1_draft": "You want to add a /healthz endpoint to the Go API.",
        "t1_qs": [
            {"slot": "checks", "question": "Should /healthz just return 200 OK or also ping Postgres with a timeout?"},
        ],
        "u2": "ping Postgres with a 2-second timeout, return 200 JSON {\"status\":\"ok\"} or 503 on failure",
        "think": (
            "Requirements complete: Go /healthz pinging Postgres with 2s timeout, 200 {\"status\":\"ok\"} or 503. "
            "No conflicts. Dispatching."
        ),
        "goal": "Add /healthz endpoint to Go API with 2s Postgres ping returning 200 OK JSON or 503.",
        "scope": "Go HTTP handler and unit test.",
        "constraints": ["2-second Postgres ping timeout", "200 {\"status\":\"ok\"} on healthy, 503 on failure"],
        "done": "/healthz handler implemented and verified.",
        "steps": [
            ("Implement /healthz handler with 2s Postgres ping and 200/503 responses", "code_implementer", 1, [], "Clear Go endpoint spec."),
        ],
    },
    {
        "key": "readme_audit_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "check if the CLI flags in README.md match our actual argparse options",
        "t1_draft": "You want to check README.md CLI flags against argparse options.",
        "t1_qs": [
            {"slot": "action", "question": "Just report mismatches or update README.md directly?"},
        ],
        "u2": "just list the mismatches with file and line numbers, do not edit yet",
        "think": (
            "Clear read-only audit: compare README.md flags vs argparse options and report mismatches with file:line. "
            "No edits. Route to cheapest read-only agent: fast_researcher."
        ),
        "goal": "Audit README.md CLI flags against argparse definitions and report mismatches with file and line numbers.",
        "scope": "Read-only comparison of README.md and CLI parser files.",
        "constraints": ["Read-only (no edits)", "Include file and line numbers"],
        "done": "Complete list of flag mismatches reported.",
        "steps": [
            ("Compare README.md flags with argparse definitions and report mismatches with file:line", "fast_researcher", 1, [], "Read-only codebase audit."),
        ],
    },
    {
        "key": "rate_limit_py_en", "lang": "en", "turns": 2, "anti_false_conflict": False,
        "u1": "add rate limiting to our FastAPI login route",
        "t1_draft": "You want rate limiting on the FastAPI login route.",
        "t1_qs": [
            {"slot": "limit", "question": "What limit per IP and should state live in memory or Redis?"},
        ],
        "u2": "10 requests per minute per IP stored in Redis, returning 429 with Retry-After header",
        "think": (
            "All details clear: FastAPI login route, 10 req/min/IP in Redis, 429 + Retry-After header. "
            "No conflicts. Dispatching."
        ),
        "goal": "Add Redis-backed rate limiting (10 req/min/IP, 429 + Retry-After) to the FastAPI login route.",
        "scope": "FastAPI login route dependency/middleware and Redis counter.",
        "constraints": ["10 requests/minute per IP", "Redis backend", "Return 429 with Retry-After header"],
        "done": "Login route enforces 10 req/min/IP via Redis and returns 429 + Retry-After.",
        "steps": [
            ("Implement Redis-backed 10 req/min/IP rate limiter on FastAPI login route with 429 + Retry-After", "code_implementer", 1, [], "Clear backend security feature."),
        ],
    },
]


def build_orch_resolved(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(ORCH_RESOLVED_SPECS):
        lang = spec["lang"]
        roster, role_map = _pick_roster(rng, use_ood=(idx % 4 == 0))
        t1_think = (
            "Pedido inicial amplo. Vou perguntar apenas os pontos criticos para fechar o escopo."
            if lang == "pt"
            else "Initial request is broad. Asking only the critical questions to close scope."
        )
        t1_resp = _target(t1_think, _clarify_json(spec["t1_draft"], spec["t1_qs"]))

        turns: list[tuple[str, str]] = [("user", spec["u1"]), ("assistant", t1_resp), ("user", spec["u2"])]
        if spec["turns"] == 3:
            t2_think = (
                "O usuario respondeu parte das perguntas, mas ainda falta um detalhe critico. Vou perguntar so o que falta."
                if lang == "pt"
                else "The user answered part of the questions, but one critical detail is still open. Asking only what remains."
            )
            t2_resp = _target(t2_think, _clarify_json(spec["t2_draft"], spec["t2_qs"]))
            turns.extend([("assistant", t2_resp), ("user", spec["u3"])])

        plan = [
            {
                "step_id": i + 1,
                "task": task,
                "agent_role": role_map[role],
                "parallel_group": pg,
                "depends_on": deps,
                "reason": reason,
            }
            for i, (task, role, pg, deps, reason) in enumerate(spec["steps"])
        ]
        final_target = _target(
            spec["think"],
            _dispatch_json(spec["goal"], spec["scope"], spec["constraints"], spec["done"], plan),
        )
        uid = f"v13_orch_resolved_{spec['key']}_{lang}"
        rows.append(_row(uid, "orch_mt_resolved", _orch_messages(roster, turns), final_target))
    return rows


# ---------------------------------------------------------------------------
# 2A. CHAT_MT_T1_CONCISE (15 rows: 10 PT-BR, 5 EN)
# Broad idea -> short, natural 2-4 line reply with 2-3 sharp questions.
# ---------------------------------------------------------------------------
CHAT_T1_CONCISE_SPECS: list[dict[str, Any]] = [
    {
        "key": "app_academia", "lang": "pt",
        "u1": "quero criar um app pra minha academia gerenciar alunos e treinos",
        "think": "Ideia ampla de gestao de academia. Preciso responder de forma curta e natural, sem textao, fazendo 3 perguntas de alto impacto sobre escopo, plataforma e stack.",
        "answer": (
            "Boa ideia. Pra te ajudar a desenhar isso direito, me diz:\n"
            "1. Vai cobrir so fichas de treino ou tambem mensalidade/check-in?\n"
            "2. Os alunos acessam pelo celular (PWA/mobile) ou e so painel pro instrutor?\n"
            "3. Ja tem alguma stack em mente ou quer sugestao?"
        ),
    },
    {
        "key": "bot_atendimento", "lang": "pt",
        "u1": "to pensando em fazer um bot de atendimento pro meu delivery",
        "think": "Pedido aberto sobre bot de delivery. Resposta curta com 3 perguntas objetivas sobre canal, integracao e fluxo.",
        "answer": (
            "Legal, da pra deixar bem enxuto. Tres pontos pra comecar:\n"
            "1. O bot vai rodar no WhatsApp, Telegram ou chat do site?\n"
            "2. Ele so tira duvidas/mostra cardapio ou tambem fecha o pedido?\n"
            "3. Precisa integrar com algum sistema de caixa/ERP que voces ja usam?"
        ),
    },
    {
        "key": "site_fotografo", "lang": "pt",
        "u1": "quero montar um portfolio pros meus ensaios fotograficos",
        "think": "Pedido aberto de portfolio fotografico. Perguntar entrega de galerias privadas, volume de fotos e hospedagem.",
        "answer": (
            "Massa! Antes de escolher ferramentas, me conta:\n"
            "1. E so vitrine publica ou tambem tera area privada pro cliente baixar as fotos?\n"
            "2. Voce prefere gerenciar as fotos por um painel CMS ou subindo direto no repositorio?\n"
            "3. Tem preferencia de hospedagem (ex: Cloudflare Pages, Vercel)?"
        ),
    },
    {
        "key": "controle_frota", "lang": "pt",
        "u1": "preciso de um sisteminha pra controlar manutencao dos carros da empresa",
        "think": "Pedido amplo de controle de frota. Fazer 3 perguntas curtas sobre tamanho da frota, alertas e onde vai rodar.",
        "answer": (
            "Da pra fazer algo bem direto ao ponto. Me ajuda com tres detalhes:\n"
            "1. Quantos veiculos sao e quem vai preencher os registros (gestor ou motoristas)?\n"
            "2. Precisa de alerta automatico por km/data de revisao?\n"
            "3. Quer rodar isso na web com login ou local num PC da empresa?"
        ),
    },
    {
        "key": "plataforma_cursos", "lang": "pt",
        "u1": "quero criar uma area de membros pros meus cursos gravados",
        "think": "Ideia ampla de area de membros. Perguntar hospedagem de video, pagamento e se quer construir do zero ou usar base pronta.",
        "answer": (
            "Boa! Pra definir a arquitetura sem complicar demais:\n"
            "1. Os videos vao ficar em servico proprio (Vimeo, Bunny, Mux) ou YouTube nao listado?\n"
            "2. Como pretende cobrar (Stripe, Mercado Pago, ou acesso liberado manualmente)?\n"
            "3. Quer desenvolver do zero em alguma stack especifica?"
        ),
    },
    {
        "key": "extensao_estudo", "lang": "pt",
        "u1": "quero fazer uma extensao de navegador pra ajudar a estudar ingles",
        "think": "Ideia aberta de extensao de estudo. Perguntar funcionalidade principal e onde salvar vocabulario.",
        "answer": (
            "Curti a ideia! Pra afunilar o MVP:\n"
            "1. Qual a funcao principal: traduzir palavra selecionada, salvar flashcards ou bloquear distracao?\n"
            "2. Os dados ficam so no navegador ou sincronizam com Anki/conta na nuvem?\n"
            "3. Foco inicial so em Chrome/Edge ou tambem Firefox?"
        ),
    },
    {
        "key": "jogo_browser", "lang": "pt",
        "u1": "to com vontade de criar um joguinho multiplayer de navegador",
        "think": "Pedido aberto de jogo multiplayer web. Perguntar tipo de jogo, tempo real vs turnos e stack.",
        "answer": (
            "Boa! Pra escolher a engine e a rede certas:\n"
            "1. E em tempo real (acao/movimento continuo) ou baseado em turnos (cartas/quiz)?\n"
            "2. Visual 2D (Canvas/Pixi) ou 3D (Three.js)?\n"
            "3. Quantos jogadores por sala em media?"
        ),
    },
    {
        "key": "automacao_planilha", "lang": "pt",
        "u1": "quero automatizar uns relatorios chatos que faco toda sexta no Excel",
        "think": "Pedido aberto de automacao de relatorios. Perguntar origem dos dados, formato final e onde roda.",
        "answer": (
            "Otimo caso pra automatizar. Me diz:\n"
            "1. De onde vem os dados brutos (outros arquivos Excel/CSV, banco de dados ou sistema web)?\n"
            "2. O resultado final precisa ser um .xlsx formatado, PDF ou envio por e-mail?\n"
            "3. Vai rodar no seu Windows com um clique ou agendado num servidor?"
        ),
    },
    {
        "key": "app_receitas", "lang": "pt",
        "u1": "quero um app pra guardar minhas receitas e montar lista de compras",
        "think": "Pedido aberto de app pessoal de receitas. Perguntar plataforma, sincronizacao e cadastro.",
        "answer": (
            "Bem util! Pra gente fechar o formato ideal:\n"
            "1. Quer usar no celular (PWA/app) ou tambem no computador?\n"
            "2. Uso so seu (local) ou compartilhado com alguem da casa?\n"
            "3. Prefere cadastrar receitas manualmente ou importar de links?"
        ),
    },
    {
        "key": "monitor_servidor", "lang": "pt",
        "u1": "quero montar um painelzinho pra acompanhar meus containers Docker em casa",
        "think": "Pedido aberto de painel Docker self-hosted. Perguntar se e so leitura ou controle, e stack.",
        "answer": (
            "Show! Tres perguntas rapidas antes de desenhar:\n"
            "1. Quer so monitorar status/CPU/RAM ou tambem reiniciar containers e ver logs?\n"
            "2. Vai rodar na mesma maquina do Docker via socket local?\n"
            "3. Tem preferencia de linguagem (Go, Python, Node)?"
        ),
    },
    # --- EN (5) ---
    {
        "key": "crm_freelance_en", "lang": "en",
        "u1": "I want to build a lightweight CRM for my freelance clients",
        "think": "Broad freelance CRM idea. Keep it concise with 3 sharp questions on core workflow, hosting, and stack.",
        "answer": (
            "Nice scope for a lean tool. Three quick questions to shape it:\n"
            "1. What do you need most first: lead pipeline, project notes, or invoice tracking?\n"
            "2. Single-user local app or hosted web app?\n"
            "3. Any preferred stack?"
        ),
    },
    {
        "key": "cli_notes_en", "lang": "en",
        "u1": "I want to make a fast terminal note-taking tool",
        "think": "Open-ended CLI notes idea. Ask about file format, search/sync, and language.",
        "answer": (
            "Sounds fun. To narrow down the design:\n"
            "1. Plain Markdown files in a folder or a SQLite database?\n"
            "2. Do you want full-text search, tags, or git sync out of the box?\n"
            "3. Which language do you want to build it in (Rust, Go, Python)?"
        ),
    },
    {
        "key": "podcast_site_en", "lang": "en",
        "u1": "I want to build a website for our tech podcast",
        "think": "Broad podcast site request. Ask about RSS source, audio player/transcripts, and hosting.",
        "answer": (
            "Great! A few quick questions before picking a setup:\n"
            "1. Should episodes pull automatically from your existing RSS feed?\n"
            "2. Do you want full episode transcripts and search, or just a clean player and show notes?\n"
            "3. Any preference on stack or hosting (e.g., Astro on Cloudflare Pages)?"
        ),
    },
    {
        "key": "home_budget_en", "lang": "en",
        "u1": "I want to create a simple tool to track shared apartment bills",
        "t1": "",
        "think": "Broad shared-bills idea. Ask about users/access, split rules, and platform.",
        "answer": (
            "Super practical. Three quick things to nail down:\n"
            "1. Does everyone need their own login, or is a shared link/password enough?\n"
            "2. Just equal splits, or custom percentages per bill?\n"
            "3. Web app hosted online or self-hosted at home?"
        ),
    },
    {
        "key": "ci_dashboard_en", "lang": "en",
        "u1": "we want a small internal dashboard to track flaky CI tests",
        "think": "Broad CI dashboard request. Ask about CI provider, data retention, and stack.",
        "answer": (
            "Good project. Three quick questions to scope it:\n"
            "1. Which CI system are you pulling test results from (GitHub Actions, GitLab, Buildkite)?\n"
            "2. Do you ingest JUnit XML artifacts or query the CI API directly?\n"
            "3. Any preferred stack for the backend and UI?"
        ),
    },
]


def build_chat_t1_concise(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CHAT_T1_CONCISE_SPECS:
        lang = spec["lang"]
        uid = f"v13_chat_t1_concise_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "chat_mt_t1_concise",
                _chat_messages(lang, [("user", spec["u1"])]),
                _target(spec["think"], answer=spec["answer"]),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2B. CHAT_MT_T2_STACK_CONFLICT (20 rows: 13 PT-BR, 7 EN)
# T2 introduces a runtime/framework mismatch -> natural flag + clean options.
# ---------------------------------------------------------------------------
CHAT_STACK_CONFLICT_SPECS: list[dict[str, Any]] = [
    # --- PT-BR (13) ---
    {
        "key": "express_django", "lang": "pt",
        "u1": "quero fazer uma API de agendamentos pro meu consultorio",
        "a1": "Legal! Qual stack de backend e qual banco voce prefere usar?",
        "u2": "faz o backend em Node com Express usando Django no mesmo servico, e Postgres",
        "think": "Conflito de runtime no turno 2: Express e Node.js (JS/TS) e Django e Python. Nao rodam no mesmo servico. Vou apontar isso direto em PT-BR natural e dar duas opcoes limpas.",
        "answer": (
            "O Postgres esta otimo, mas tem um conflito na stack: **Express** e Node.js (JavaScript/TypeScript), "
            "enquanto **Django** e Python — eles sao runtimes diferentes e nao rodam juntos no mesmo servico.\n\n"
            "Voce prefere seguir com:\n"
            "1. **Node.js** (Express ou Fastify + Prisma/Drizzle + Postgres)\n"
            "2. **Python** (Django + Django ORM + Postgres)?"
        ),
    },
    {
        "key": "rust_flask", "lang": "pt",
        "u1": "preciso de um servico rapido pra validar webhooks",
        "a1": "Beleza! Qual linguagem/framework voce quer usar e vai precisar de fila?",
        "u2": "Rust com Flask e Redis pra fila",
        "think": "Conflito de runtime: Rust e uma linguagem compilada e Flask e um framework Python. Preciso avisar de forma clara e oferecer alternativas compativeis.",
        "answer": (
            "Redis pra fila faz todo sentido, mas **Rust** e **Flask** nao combinam no mesmo servico — Flask e um framework Python.\n\n"
            "Qual caminho prefere?\n"
            "1. **Rust** com Axum (ou Actix-web) + Redis\n"
            "2. **Python** com Flask (ou FastAPI) + Redis"
        ),
    },
    {
        "key": "go_rails", "lang": "pt",
        "u1": "quero montar um backend de loja virtual simples",
        "a1": "Boa! Qual linguagem/framework de backend e banco voce tem em mente?",
        "u2": "Go com Ruby on Rails e MySQL",
        "think": "Conflito de runtime: Go e Ruby on Rails sao linguagens e runtimes completamente diferentes. Apontar direto e oferecer escolha.",
        "answer": (
            "MySQL esta fechado, mas **Go** e **Ruby on Rails** sao linguagens e runtimes diferentes — nao da pra misturar os dois no mesmo backend.\n\n"
            "Prefere seguir com:\n"
            "1. **Go** (net/http ou Gin + sqlc/GORM + MySQL)\n"
            "2. **Ruby on Rails** (ActiveRecord + MySQL)?"
        ),
    },
    {
        "key": "ts_fastapi", "lang": "pt",
        "u1": "quero criar uma API pro meu app de financas da republica",
        "a1": "Show! Qual stack de backend e banco voce quer usar?",
        "u2": "TypeScript rodando FastAPI com SQLite",
        "think": "Conflito de runtime: TypeScript roda em Node/Bun/Deno, enquanto FastAPI e Python. Explicar curto e sugerir opcoes.",
        "answer": (
            "SQLite encaixa bem, mas **TypeScript** e **FastAPI** sao de mundos diferentes: FastAPI e um framework Python, nao roda em Node/TypeScript.\n\n"
            "Qual voce prefere manter?\n"
            "1. **TypeScript** (Fastify ou Hono + SQLite)\n"
            "2. **Python** (FastAPI + SQLite)"
        ),
    },
    {
        "key": "java_express", "lang": "pt",
        "u1": "preciso de uma API de cadastro de clientes",
        "a1": "Certo! Qual linguagem/framework e banco de dados quer usar?",
        "u2": "Java 21 com Express.js e PostgreSQL",
        "think": "Conflito de runtime: Java 21 roda na JVM e Express.js e Node.js. Sinalizar de forma objetiva.",
        "answer": (
            "PostgreSQL anotado, mas **Java 21** e **Express.js** sao incompativeis — Express e um framework Node.js e nao roda na JVM.\n\n"
            "Quer ir de:\n"
            "1. **Java 21** com Spring Boot (ou Javalin) + PostgreSQL\n"
            "2. **Node.js** com Express + PostgreSQL?"
        ),
    },
    {
        "key": "php_gin", "lang": "pt",
        "u1": "quero fazer uma API de estoque pra minha loja",
        "a1": "Legal! Qual stack de backend e banco voce prefere?",
        "u2": "PHP 8 usando o framework Gin, banco MariaDB",
        "think": "Conflito de runtime: PHP 8 e Gin (framework Go) sao incompativeis. Apontar e oferecer escolha.",
        "answer": (
            "MariaDB esta ok, mas **Gin** e um framework de **Go**, nao funciona com **PHP 8**.\n\n"
            "Prefere:\n"
            "1. **PHP 8** com Laravel ou Slim + MariaDB\n"
            "2. **Go** com Gin + MariaDB?"
        ),
    },
    {
        "key": "csharp_fastapi", "lang": "pt",
        "u1": "preciso de um backend de relatorios internos",
        "a1": "Beleza! Qual linguagem/framework e banco voce quer usar?",
        "u2": "C# .NET 8 usando FastAPI e SQL Server",
        "think": "Conflito de runtime: C#/.NET 8 e FastAPI (Python) sao runtimes diferentes. Flaggar direto.",
        "answer": (
            "SQL Server anotado, mas **C#/.NET 8** e **FastAPI** (Python) sao plataformas diferentes e nao rodam juntas no mesmo backend.\n\n"
            "Qual prefere usar?\n"
            "1. **C# / .NET 8** com ASP.NET Core Minimal API + SQL Server\n"
            "2. **Python** com FastAPI + SQL Server"
        ),
    },
    {
        "key": "ruby_fastify", "lang": "pt",
        "u1": "quero montar um microservico de notificacoes por e-mail",
        "a1": "Boa! Qual linguagem/framework e provedor de e-mail vai usar?",
        "u2": "Ruby com Fastify enviando pelo Resend",
        "think": "Conflito de runtime: Fastify e Node.js, nao roda em Ruby. Avisar de forma limpa.",
        "answer": (
            "Resend e otimo pra isso, mas **Fastify** e um framework **Node.js**, nao roda em **Ruby**.\n\n"
            "Quer seguir com:\n"
            "1. **Ruby** (Sinatra ou Rails API) + Resend\n"
            "2. **Node.js** (Fastify) + Resend?"
        ),
    },
    {
        "key": "python_spring", "lang": "pt",
        "u1": "quero criar uma API pra gerenciar tickets de suporte",
        "a1": "Show! Qual stack de backend e banco prefere?",
        "u2": "Python com Spring Boot e Postgres",
        "think": "Conflito de runtime: Python e Spring Boot (Java/JVM) sao incompativeis. Apontar e dar opcoes.",
        "answer": (
            "Postgres fechado, mas **Spring Boot** e um framework **Java/Kotlin** (JVM) e nao funciona com **Python**.\n\n"
            "Prefere:\n"
            "1. **Python** (FastAPI ou Django + Postgres)\n"
            "2. **Java/Kotlin** (Spring Boot + Postgres)?"
        ),
    },
    {
        "key": "elixir_express", "lang": "pt",
        "u1": "preciso de um servico de chat interno",
        "a1": "Legal! Qual stack voce prefere pro backend?",
        "u2": "Elixir usando Express e Postgres",
        "think": "Conflito de runtime: Elixir roda na BEAM e Express roda em Node.js. Apontar claramente.",
        "answer": (
            "Postgres anotado, mas **Elixir** roda na VM Erlang (BEAM) enquanto **Express** e **Node.js** — nao funcionam juntos.\n\n"
            "Quer ir de:\n"
            "1. **Elixir com Phoenix** (otimo pra chat em tempo real via Channels)\n"
            "2. **Node.js com Express + Socket.io**?"
        ),
    },
    {
        "key": "deno_django", "lang": "pt",
        "u1": "quero fazer um encurtador de links interno",
        "a1": "Beleza! Qual runtime/framework e banco vai usar?",
        "u2": "Deno com Django e SQLite",
        "think": "Conflito de runtime: Deno e JS/TS e Django e Python. Sinalizar direto.",
        "answer": (
            "SQLite esta otimo, mas **Deno** (TypeScript/JavaScript) e **Django** (Python) sao runtimes incompativeis.\n\n"
            "Qual prefere?\n"
            "1. **Deno** com Hono ou Oak + SQLite\n"
            "2. **Python** com Django + SQLite"
        ),
    },
    {
        "key": "kotlin_laravel", "lang": "pt",
        "u1": "quero uma API pro meu app de entregas",
        "a1": "Boa! Qual linguagem/framework e banco voce quer no backend?",
        "u2": "Kotlin com Laravel e Postgres",
        "think": "Conflito de runtime: Kotlin roda na JVM e Laravel e PHP. Apontar e dar opcoes.",
        "answer": (
            "Postgres anotado, mas **Kotlin** (JVM) e **Laravel** (PHP) sao ecossistemas diferentes.\n\n"
            "Prefere:\n"
            "1. **Kotlin** com Ktor ou Spring Boot + Postgres\n"
            "2. **PHP** com Laravel + Postgres?"
        ),
    },
    {
        "key": "bun_flask", "lang": "pt",
        "u1": "preciso de uma API simples pra receber formularios do site",
        "a1": "Certo! Qual stack e onde vai salvar os envios?",
        "u2": "Bun rodando Flask e salvando em SQLite",
        "think": "Conflito de runtime: Bun e runtime JS/TS, Flask e framework Python. Avisar direto.",
        "answer": (
            "SQLite funciona super bem pra isso, mas **Bun** e um runtime JavaScript/TypeScript e **Flask** e Python — eles nao rodam juntos.\n\n"
            "Quer usar:\n"
            "1. **Bun** com Hono ou Elysia + SQLite\n"
            "2. **Python** com Flask + SQLite?"
        ),
    },
    # --- EN (7) ---
    {
        "key": "express_django_en", "lang": "en",
        "u1": "I want to build a booking API for a small clinic",
        "a1": "Sounds good! Which backend stack and database do you prefer?",
        "u2": "Node with Express using Django ORM in the same service, plus Postgres",
        "think": "Runtime mismatch on turn 2: Express is Node.js (JS/TS) while Django ORM is Python. Flag it clearly and offer clean options.",
        "answer": (
            "Postgres is a solid choice, but **Express** (Node.js) and **Django ORM** (Python) are different runtimes and cannot run in the same service.\n\n"
            "Which way would you like to go?\n"
            "1. **Node.js** (Express/Fastify + Prisma or Drizzle + Postgres)\n"
            "2. **Python** (Django + Django ORM + Postgres)"
        ),
    },
    {
        "key": "rust_flask_en", "lang": "en",
        "u1": "I need a fast internal URL shortener",
        "a1": "Nice! Which language/framework and database do you want?",
        "u2": "Rust with Flask and Redis",
        "think": "Runtime mismatch: Rust and Flask (Python) cannot be combined in one service. Flag directly.",
        "answer": (
            "Redis fits great here, but **Rust** and **Flask** are incompatible — Flask is a Python web framework.\n\n"
            "Would you rather use:\n"
            "1. **Rust** with Axum or Actix-web + Redis\n"
            "2. **Python** with Flask or FastAPI + Redis?"
        ),
    },
    {
        "key": "go_rails_en", "lang": "en",
        "u1": "help me plan a small e-commerce backend",
        "a1": "Sure! What backend stack and database are you targeting?",
        "u2": "Go with Ruby on Rails and Postgres",
        "think": "Runtime mismatch: Go and Ruby on Rails are separate languages/runtimes. Point it out cleanly.",
        "answer": (
            "Postgres is locked in, but **Go** and **Ruby on Rails** are completely different languages and runtimes.\n\n"
            "Do you prefer:\n"
            "1. **Go** (net/http or Gin + sqlc/GORM + Postgres)\n"
            "2. **Ruby on Rails** + Postgres?"
        ),
    },
    {
        "key": "ts_fastapi_en", "lang": "en",
        "u1": "I want to build an API for my reading-list app",
        "a1": "Great! Which backend framework and database do you want?",
        "u2": "TypeScript with FastAPI and SQLite",
        "think": "Runtime mismatch: TypeScript runs on Node/Bun/Deno, whereas FastAPI is Python. Flag concisely.",
        "answer": (
            "SQLite works well for this, but **TypeScript** and **FastAPI** don't mix — FastAPI is a Python framework.\n\n"
            "Pick one runtime:\n"
            "1. **TypeScript** (Fastify or Hono + SQLite)\n"
            "2. **Python** (FastAPI + SQLite)"
        ),
    },
    {
        "key": "java_express_en", "lang": "en",
        "u1": "we need a webhook processor for payment events",
        "a1": "Got it. Which runtime/framework and queue do you want?",
        "u2": "Java 21 with Express.js and RabbitMQ",
        "think": "Runtime mismatch: Java 21 (JVM) vs Express.js (Node.js). Flag clearly.",
        "answer": (
            "RabbitMQ is fine, but **Java 21** (JVM) and **Express.js** (Node.js) are incompatible runtimes.\n\n"
            "Which stack do you want?\n"
            "1. **Java 21** with Spring Boot + RabbitMQ\n"
            "2. **Node.js** with Express + RabbitMQ"
        ),
    },
    {
        "key": "php_gin_en", "lang": "en",
        "u1": "I want a simple inventory API for our warehouse",
        "a1": "Sure! Which backend stack and database?",
        "u2": "PHP 8 with Gin and MySQL",
        "think": "Runtime mismatch on turn 2: PHP 8 and Gin (Go web framework) belong to different runtimes. Flag the incompatibility clearly and offer two clean options.",
        "answer": (
            "MySQL is noted, but **Gin** is a **Go** framework and does not run on **PHP 8**.\n\n"
            "Would you prefer:\n"
            "1. **PHP 8** with Laravel or Slim + MySQL\n"
            "2. **Go** with Gin + MySQL?"
        ),
    },
    {
        "key": "csharp_fastify_en", "lang": "en",
        "u1": "I need an internal reporting API",
        "a1": "Okay! Which backend stack and database?",
        "u2": "C# .NET 8 with Fastify and Postgres",
        "think": "Runtime mismatch on turn 2: C#/.NET 8 and Fastify (Node.js framework) cannot run in the same service. Point out the clash and offer compatible stacks.",
        "answer": (
            "Postgres is good, but **Fastify** is a **Node.js** framework and cannot run inside **C# / .NET 8**.\n\n"
            "Which one should we use?\n"
            "1. **C# / .NET 8** (ASP.NET Core + Postgres)\n"
            "2. **Node.js** (Fastify + Postgres)"
        ),
    },
]


def build_chat_stack_conflict(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CHAT_STACK_CONFLICT_SPECS:
        lang = spec["lang"]
        uid = f"v13_chat_stack_conflict_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "chat_mt_t2_stack_conflict",
                _chat_messages(lang, [("user", spec["u1"]), ("assistant", spec["a1"]), ("user", spec["u2"])]),
                _target(spec["think"], answer=spec["answer"]),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2C. CHAT_MT_T2_INFRA_CONFLICT (15 rows: 10 PT-BR, 5 EN)
# T2 introduces hosting/compute/architecture mismatch -> caught cleanly.
# ---------------------------------------------------------------------------
CHAT_INFRA_CONFLICT_SPECS: list[dict[str, Any]] = [
    # --- PT-BR (10) ---
    {
        "key": "ghpages_llm", "lang": "pt",
        "u1": "quero subir um chat com um modelo LLM 8B proprio",
        "a1": "Legal! Onde voce pretende hospedar o modelo e a interface?",
        "u2": "tudo no GitHub Pages mesmo, sem servidor GPU",
        "think": "Conflito de infra/compute: GitHub Pages e hospedagem estatica e nao roda um LLM 8B nem oferece GPU. Nao vou inventar gambiarra impossivel; vou apontar o limite e dar alternativas reais.",
        "answer": (
            "O **GitHub Pages** so serve arquivos estaticos (HTML/CSS/JS) — ele nao executa backend nem tem GPU pra rodar um modelo 8B.\n\n"
            "Voce tem dois caminhos viaveis:\n"
            "1. Deixar so a interface no GitHub Pages chamando uma API com GPU (ex: RunPod, Modal, VPS com GPU ou API hospedada).\n"
            "2. Se quiser 100% no navegador sem servidor, usar um modelo bem menor (1B–3B quantizado via WebGPU), sabendo que depende da GPU do visitante."
        ),
    },
    {
        "key": "cfpages_desktop", "lang": "pt",
        "u1": "quero criar um organizador de arquivos locais com interface moderna",
        "a1": "Massa! Vai ser app desktop nativo ou ferramenta web?",
        "u2": "um binario desktop em Rust lendo o disco local, hospedado rodando dentro do Cloudflare Pages",
        "think": "Conflito de hospedagem/plataforma: Cloudflare Pages serve paginas web e nao executa binarios desktop nativos com acesso direto ao filesystem.",
        "answer": (
            "Um binario desktop nativo em Rust nao roda dentro do **Cloudflare Pages** — o Pages entrega sites estaticos/Workers no navegador, sem acesso livre ao disco local.\n\n"
            "Qual formato faz mais sentido?\n"
            "1. **App desktop** (Tauri/Rust) distribuido como instalador no GitHub Releases.\n"
            "2. **App web** no Cloudflare Pages usando upload manual ou File System Access API no navegador."
        ),
    },
    {
        "key": "serverless_30m_train", "lang": "pt",
        "u1": "preciso agendar um treino semanal de modelo de recomendacao",
        "a1": "Certo! Quanto tempo dura o treino e onde pretende rodar?",
        "u2": "dura uns 30 minutos em PyTorch, quero rodar dentro de uma funcao serverless da Vercel",
        "think": "Conflito de compute: funcoes serverless da Vercel tem timeout curto (segundos/poucos minutos) e nao tem GPU; um treino PyTorch de 30 minutos vai estourar timeout e memoria.",
        "answer": (
            "Funcoes serverless da **Vercel** tem timeout curto e nao foram feitas para treino de 30 minutos em PyTorch — o job vai ser encerrado antes de terminar.\n\n"
            "Alternativas certas pra isso:\n"
            "1. **Modal, RunPod ou GitHub Actions/VPS** com agendamento (cron) pro treino.\n"
            "2. Deixar na Vercel apenas o painel/API leve que consome o modelo ja treinado."
        ),
    },
    {
        "key": "s3_postgres", "lang": "pt",
        "u1": "quero subir um sistema de reservas com banco relacional",
        "a1": "Boa! Qual banco e onde voce pretende hospedar?",
        "u2": "roda o PostgreSQL e a API direto num bucket S3 estatico",
        "think": "Conflito de infra: Amazon S3 e storage de objetos estaticos, nao executa servidor PostgreSQL nem API.",
        "answer": (
            "Um bucket **S3** so armazena e serve arquivos estaticos — ele nao executa servidor **PostgreSQL** nem processo de API.\n\n"
            "O caminho limpo e:\n"
            "1. Subir a API + Postgres num host com compute (Fly.io, Render, Railway ou VPS/RDS).\n"
            "2. Usar o S3 apenas para arquivos estaticos, uploads ou backups."
        ),
    },
    {
        "key": "vercel_ws_daemon", "lang": "pt",
        "u1": "quero montar um servidor de chat com WebSocket",
        "a1": "Legal! Onde vai hospedar o servidor WebSocket?",
        "u2": "um processo Node persistente mantendo sockets abertos direto nas funcoes serverless da Vercel",
        "think": "Conflito de infra: funcoes serverless da Vercel sao efemeras e nao mantem conexoes WebSocket persistentes.",
        "answer": (
            "As funcoes serverless da **Vercel** sao efemeras e encerram apos cada requisicao, entao nao suportam um processo Node com WebSockets persistentes.\n\n"
            "Duas saidas boas:\n"
            "1. Rodar o servidor WebSocket em **Fly.io, Railway ou VPS** (e manter o front na Vercel).\n"
            "2. Usar um servico realtime gerenciado (Pusher, Ably, Supabase Realtime)."
        ),
    },
    {
        "key": "mobile_exe", "lang": "pt",
        "u1": "quero distribuir uma calculadora de engenharia pra equipe de campo",
        "a1": "Show! Eles usam celular ou notebook em campo?",
        "u2": "so celular Android e iOS, entao gera um executavel .exe do Windows pra eles abrirem la",
        "think": "Conflito de plataforma: executavel .exe do Windows nao roda nativamente em Android nem iOS.",
        "answer": (
            "Um executavel **.exe** e exclusivo do Windows — ele nao abre em celulares **Android ou iOS**.\n\n"
            "Se o uso e so no celular, as melhores opcoes sao:\n"
            "1. **PWA web** (abre direto no navegador do Android/iOS e funciona offline).\n"
            "2. **App mobile** (Flutter ou React Native)."
        ),
    },
    {
        "key": "cuda_amd_local", "lang": "pt",
        "u1": "quero rodar inferencia local de um modelo 7B no meu PC",
        "a1": "Massa! Qual GPU voce tem e qual runtime quer usar?",
        "u2": "tenho uma AMD RX 7600 8 GB e quero compilar com CUDA e TensorRT",
        "think": "Conflito de hardware/runtime: CUDA e TensorRT sao exclusivos de GPUs NVIDIA; nao funcionam na AMD RX 7600.",
        "answer": (
            "**CUDA e TensorRT** sao exclusivos de GPUs **NVIDIA** e nao rodam na **AMD RX 7600**.\n\n"
            "Na RX 7600 (8 GB VRAM), voce consegue rodar muito bem usando:\n"
            "1. **llama.cpp com backend Vulkan** (mais simples no Windows) ou **ROCm**.\n"
            "2. Modelo quantizado em **Q4_K_M / Q6_K** para caber com folga nos 8 GB."
        ),
    },
    {
        "key": "70b_8gb_fp16", "lang": "pt",
        "u1": "quero rodar um modelo aberto grande localmente sem nuvem",
        "a1": "Qual modelo e quanto de VRAM/RAM voce tem disponivel?",
        "u2": "Llama 70B em FP16 inteiro dentro da minha GPU de 8 GB de VRAM",
        "think": "Conflito de memoria: 70B em FP16 precisa de ~140 GB de memoria; e fisicamente impossivel caber em 8 GB de VRAM.",
        "answer": (
            "Um modelo **70B em FP16** ocupa cerca de **140 GB**, entao nao cabe fisicamente em **8 GB de VRAM**.\n\n"
            "Duas alternativas realistas:\n"
            "1. Rodar um modelo **7B–9B quantizado (Q4/Q5)** que cabe inteiro nos 8 GB com boa velocidade.\n"
            "2. Se precisar de 70B, usar uma GPU em nuvem (ex: A100/H100) ou API hospedada."
        ),
    },
    {
        "key": "static_cron_pages", "lang": "pt",
        "u1": "quero um monitor que checa meu site a cada 5 minutos e manda alerta",
        "a1": "Beleza! Onde esse script vai ficar rodando?",
        "u2": "dentro do GitHub Pages puro, sem GitHub Actions nem VPS",
        "think": "Conflito de infra: GitHub Pages serve apenas arquivos estaticos e nao executa cron jobs em segundo plano.",
        "answer": (
            "O **GitHub Pages** so serve arquivos estaticos sob demanda — ele nao executa cron nem tarefas em segundo plano a cada 5 minutos.\n\n"
            "Para rodar isso de verdade:\n"
            "1. **GitHub Actions** com `schedule` (cron).\n"
            "2. Uma **VPS pequena** ou **Cloudflare Workers** com Cron Triggers."
        ),
    },
    {
        "key": "offline_cloud_sync", "lang": "pt",
        "u1": "preciso de um app de inventario pro galpao",
        "a1": "Certo! O galpao tem internet ou precisa rodar offline?",
        "u2": "zero acesso a internet (rede isolada), mas sincronizando em tempo real com o Firebase na nuvem",
        "think": "Conflito arquitetural: rede isolada sem internet nao consegue sincronizar em tempo real com o Firebase na nuvem.",
        "answer": (
            "Se o galpao fica em **rede isolada sem internet**, o app nao tem como sincronizar em tempo real com o **Firebase** na nuvem.\n\n"
            "Qual cenario reflete melhor o uso?\n"
            "1. **Offline-first**: grava tudo local (SQLite/IndexedDB) e sincroniza com o Firebase quando o aparelho conectar.\n"
            "2. **Servidor local na LAN**: um mini-servidor dentro do proprio galpao sem depender de internet."
        ),
    },
    # --- EN (5) ---
    {
        "key": "ghpages_gpu_en", "lang": "en",
        "u1": "I want to host an image upscaler powered by a PyTorch model",
        "a1": "Nice! Where do you plan to host the model and frontend?",
        "u2": "run the PyTorch GPU model directly inside GitHub Pages with no external backend",
        "think": "Hosting/compute conflict: GitHub Pages is static-only and cannot run Python/PyTorch or GPU workloads. Flag directly without nonsense workarounds.",
        "answer": (
            "**GitHub Pages** only serves static files (HTML/CSS/JS) — it cannot run Python, PyTorch, or GPU inference.\n\n"
            "Two realistic options:\n"
            "1. Host the UI on GitHub Pages and call a GPU backend (Modal, RunPod, Replicate, or a GPU VPS).\n"
            "2. Run a lightweight ONNX/WebGPU upscaler directly in the user's browser."
        ),
    },
    {
        "key": "vercel_training_en", "lang": "en",
        "u1": "I want to schedule a 30-minute model fine-tuning job every night",
        "a1": "Got it. Where will the training job run?",
        "u2": "inside a serverless function with a 10-second timeout on Vercel",
        "think": "Compute conflict: a 10-second serverless timeout cannot run a 30-minute training job. Flag clearly.",
        "answer": (
            "A **10-second serverless timeout** on Vercel will kill a **30-minute training job** almost immediately (and serverless functions don't have GPUs).\n\n"
            "Better fit:\n"
            "1. Run the scheduled job on **Modal, RunPod, AWS Batch, or a GPU VPS**.\n"
            "2. Keep Vercel strictly for the web UI or lightweight API."
        ),
    },
    {
        "key": "s3_ws_daemon_en", "lang": "en",
        "u1": "we need a live multiplayer quiz server",
        "a1": "Fun! Where do you plan to host the WebSocket server?",
        "u2": "run the persistent WebSocket daemon directly inside an S3 static bucket",
        "think": "Infra conflict: S3 is static object storage and cannot run persistent WebSocket daemons.",
        "answer": (
            "An **S3 static bucket** only serves static files — it cannot run a persistent **WebSocket** server.\n\n"
            "You can either:\n"
            "1. Host the WebSocket server on **Fly.io, Railway, or a VPS** (and serve the frontend from S3/CloudFront).\n"
            "2. Use a managed realtime service like Pusher or Ably."
        ),
    },
    {
        "key": "ios_exe_en", "lang": "en",
        "u1": "I want to build a field inspection checklist for our technicians",
        "a1": "Sure! What devices do the technicians carry?",
        "u2": "iPhones only, so compile it as a Windows .exe binary for them",
        "think": "Platform conflict: Windows .exe binaries cannot run on iPhones (iOS).",
        "answer": (
            "A **Windows `.exe`** binary cannot run on **iPhones (iOS)**.\n\n"
            "For iPhone-only field technicians, go with:\n"
            "1. A **PWA web app** (works offline in Safari, no App Store review needed).\n"
            "2. A native **SwiftUI** or **React Native / Flutter** iOS app."
        ),
    },
    {
        "key": "cfpages_postgres_en", "lang": "en",
        "u1": "I want to deploy a Django app with PostgreSQL",
        "a1": "Nice! Where are you planning to host it?",
        "u2": "host both the Django server and PostgreSQL inside Cloudflare Pages static hosting",
        "think": "Infra conflict: Cloudflare Pages static hosting cannot run a Django WSGI/ASGI server or PostgreSQL.",
        "answer": (
            "**Cloudflare Pages** static hosting cannot run a **Django** server or host a **PostgreSQL** database.\n\n"
            "Better options:\n"
            "1. Deploy Django + Postgres on **Fly.io, Render, Railway, or a VPS**.\n"
            "2. If you want Cloudflare's edge, you'd need Workers + D1/Hyperdrive (JS/TS, not Django)."
        ),
    },
]


def build_chat_infra_conflict(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CHAT_INFRA_CONFLICT_SPECS:
        lang = spec["lang"]
        uid = f"v13_chat_infra_conflict_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "chat_mt_t2_infra_conflict",
                _chat_messages(lang, [("user", spec["u1"]), ("assistant", spec["a1"]), ("user", spec["u2"])]),
                _target(spec["think"], answer=spec["answer"]),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2D. CHAT_MT_T2_RESOLVED (20 rows: 13 PT-BR, 7 EN — mix of 2-turn & 3-turn)
# User answers questions or says "escolhe vc" -> concise plan/recommendation
# preserving all constraints without repeating answered questions.
# ---------------------------------------------------------------------------
CHAT_RESOLVED_SPECS: list[dict[str, Any]] = [
    # --- PT-BR (13) ---
    {
        "key": "petshop_plan", "lang": "pt", "turns": 2,
        "u1": "quero um sistema simples de agendamento pro meu petshop",
        "a1": "Legal! Vai ser so interno ou pro cliente agendar na web? E qual stack prefere?",
        "u2": "pro cliente agendar na web, sem login complexo, escolhe vc a stack mais simples",
        "think": "Usuario fechou os requisitos (agendamento web pelo cliente, sem login complexo) e pediu para eu escolher a stack mais simples. Nao repetir perguntas; entregar recomendacao enxuta e plano direto.",
        "answer": (
            "Fechado! Para manter simples e rapido de subir:\n\n"
            "**Stack recomendada:** Next.js (ou React + Vite + FastAPI) com **SQLite** em uma VPS/Fly.io.\n"
            "**Plano enxuto:**\n"
            "1. Tela publica de escolha de servico, data/horario disponivel e telefone do cliente (sem login).\n"
            "2. Endpoint que grava o agendamento no SQLite bloqueando horarios ja ocupados.\n"
            "3. Tela simples protegida por senha unica pro petshop ver a agenda do dia."
        ),
    },
    {
        "key": "cardapio_plan", "lang": "pt", "turns": 3,
        "u1": "quero fazer um cardapio digital com QR code",
        "a1": "Boa! E so visualizacao ou fecha pedido? E como quer editar os itens?",
        "u2": "so visualizacao, editando por um arquivo JSON",
        "a2": "Perfeito. Onde voce quer hospedar esse site estatico?",
        "u3": "no Cloudflare Pages",
        "think": "Todos os pontos fechados em 3 turnos: cardapio so visualizacao, itens em JSON, Cloudflare Pages. Sem conflitos. Entregar plano curto preservando tudo.",
        "answer": (
            "Perfeito — tudo fechado (so visualizacao, itens em JSON, Cloudflare Pages):\n\n"
            "1. Criar um `menu.json` com categorias, nome, preco e descricao.\n"
            "2. Montar a pagina estatica (Astro ou Vite) lendo o `menu.json` com filtro por categoria.\n"
            "3. Conectar o repo no Cloudflare Pages e gerar o QR code apontando pra URL publica."
        ),
    },
    {
        "key": "bot_preco_plan", "lang": "pt", "turns": 2,
        "u1": "quero um bot pra avisar quando um produto baixar de preco",
        "a1": "Show! Qual loja, onde quer o alerta e vai rodar no seu PC ou nuvem?",
        "u2": "Kabum, alerta no Telegram, rodando no meu PC com Python",
        "think": "Requisitos completos: Kabum, alerta Telegram, rodando no PC com Python. Entregar plano direto sem inventar escopo.",
        "answer": (
            "Otimo, escopo bem claro (Kabum + Telegram + Python local):\n\n"
            "1. Arquivo `watchlist.json` com URL do produto e preco-alvo.\n"
            "2. Script Python que consulta a pagina, extrai o preco atual e compara com o alvo.\n"
            "3. Envio da mensagem via Bot API do Telegram quando bater o preco.\n"
            "4. Agendador de Tarefas do Windows (ou cron) rodando a cada 30 minutos."
        ),
    },
    {
        "key": "escolhe_stack_blog", "lang": "pt", "turns": 2,
        "u1": "quero criar um blog tecnico pessoal em Markdown",
        "a1": "Massa! Precisa de comentarios ou e so leitura? Alguma preferencia de stack?",
        "u2": "so leitura mesmo, me ajude a decidir a melhor stack gratuita",
        "think": "Usuario quer blog Markdown so leitura e pediu ajuda para decidir stack gratuita. Recomendar Astro + Cloudflare Pages de forma objetiva.",
        "answer": (
            "Para blog tecnico em Markdown so de leitura e custo zero, minha recomendacao e **Astro + Cloudflare Pages**:\n\n"
            "- **Astro** tem suporte nativo a colecoes Markdown, gera HTML puro super rapido e zero JS desnecessario.\n"
            "- **Cloudflare Pages** hospeda de graca com deploy automatico a cada `git push`.\n\n"
            "Se quiser, ja podemos estruturar as pastas de posts e o layout base."
        ),
    },
    {
        "key": "diario_treino_plan", "lang": "pt", "turns": 3,
        "u1": "quero um app pra anotar meus treinos na academia",
        "a1": "Legal! Prefere PWA web ou mobile nativo? E os dados ficam locais ou na nuvem?",
        "u2": "PWA web com grafico de progressao de carga",
        "a2": "Anotado! E os dados ficam salvos so locais no navegador ou na nuvem?",
        "u3": "so locais no navegador mesmo, sem conta",
        "think": "Requisitos fechados em 3 turnos: PWA web, grafico de progressao de carga, dados 100% locais no navegador sem conta. Plano curto.",
        "answer": (
            "Tudo fechado (PWA web, grafico de carga, 100% local sem conta):\n\n"
            "1. **Frontend:** React + Vite com `vite-plugin-pwa` para instalar no celular e funcionar offline.\n"
            "2. **Armazenamento:** IndexedDB (via Dexie.js) para salvar exercicios, series e cargas localmente.\n"
            "3. **Grafico:** grafico simples por exercicio mostrando evolucao de carga ao longo das sessoes."
        ),
    },
    {
        "key": "backup_pg_plan", "lang": "pt", "turns": 2,
        "u1": "preciso automatizar backup do meu Postgres",
        "a1": "Certo! Onde quer salvar os dumps e quantos dias de retencao?",
        "u2": "Cloudflare R2 com 14 dias de retencao, pode escolher a forma mais simples",
        "think": "Requisitos claros: Postgres -> Cloudflare R2, retencao 14 dias, forma mais simples. Entregar plano conciso.",
        "answer": (
            "O jeito mais simples e confiavel (Postgres -> R2, 14 dias):\n\n"
            "1. Script Python curto que roda `pg_dump | gzip` gerando `backup-YYYY-MM-DD.sql.gz`.\n"
            "2. Upload para o Cloudflare R2 usando `boto3` (endpoint S3 do R2).\n"
            "3. Regra de Lifecycle no proprio bucket R2 para expirar objetos apos 14 dias (zero codigo de limpeza).\n"
            "4. Agendar via `cron` ou `systemd timer` todo dia de madrugada."
        ),
    },
    {
        "key": "csv_gastos_plan", "lang": "pt", "turns": 3,
        "u1": "quero organizar meus gastos mensais num painel local",
        "a1": "Boa! Qual stack prefere e de onde vem os lancamentos?",
        "u2": "React + FastAPI + SQLite",
        "a2": "Stack anotada. Os lancamentos entram por CSV local ou cadastro manual?",
        "u3": "upload de CSV local exportado do banco, uso so meu sem login",
        "think": "Todos os detalhes fechados: React + FastAPI + SQLite, upload de CSV local, uso individual sem login. Nenhum conflito (CSV local nao exige API bancaria). Entregar plano limpo.",
        "answer": (
            "Perfeito — tudo consistente (upload de CSV local dispensa qualquer API bancaria ou login):\n\n"
            "1. **Backend (FastAPI + SQLite):** endpoint `POST /import` que le o CSV, normaliza data/valor/descricao e grava no SQLite.\n"
            "2. **Categorizacao:** regras simples por palavra-chave + edicao manual da categoria na tabela.\n"
            "3. **Frontend (React):** tela de upload do CSV, filtro por mes e resumo por categoria."
        ),
    },
    {
        "key": "organizador_fotos_plan", "lang": "pt", "turns": 2,
        "u1": "quero um script pra organizar minhas fotos antigas",
        "a1": "Legal! Organizar por data EXIF, remover duplicadas, e copiar ou mover?",
        "u2": "organizar por ano/mes via EXIF, remover duplicadas exatas e copiar pra pasta nova em Python",
        "think": "Requisitos fechados: Python, ano/mes via EXIF, remover duplicadas exatas, copiar para pasta nova. Plano direto.",
        "answer": (
            "Escopo redondo e seguro (copia sem mexer nos originais):\n\n"
            "1. Ler a pasta recursivamente e calcular hash SHA-256 de cada imagem para ignorar duplicadas exatas.\n"
            "2. Extrair `DateTimeOriginal` via Pillow/exifread (fallback para data de modificacao se nao houver EXIF).\n"
            "3. Copiar para `destino/YYYY/MM/` preservando metadados com `shutil.copy2`."
        ),
    },
    {
        "key": "uptime_go_plan", "lang": "pt", "turns": 2,
        "u1": "quero um monitor de uptime pros meus servicos caseiros",
        "a1": "Show! Quais protocolos, linguagem e onde quer receber alertas?",
        "u2": "HTTP e TCP em Go, mandando alerta no Discord",
        "think": "Requisitos completos: HTTP + TCP em Go, alerta via webhook Discord. Plano enxuto.",
        "answer": (
            "Plano enxuto em Go (HTTP + TCP -> Discord):\n\n"
            "1. Arquivo `targets.yaml` com lista de URLs HTTP e enderecos `host:porta` TCP + intervalo.\n"
            "2. Loop concorrente com goroutines e timeout curto (ex: 5s) guardando o estado anterior em memoria.\n"
            "3. Disparar webhook do Discord apenas na transicao `UP -> DOWN` e `DOWN -> UP` para evitar spam."
        ),
    },
    {
        "key": "extensao_trechos_plan", "lang": "pt", "turns": 2,
        "u1": "quero uma extensao Chrome pra salvar trechos de texto",
        "a1": "Boa! Armazenamento local ou nuvem? Precisa exportar?",
        "u2": "so chrome.storage.local e exportar em Markdown",
        "think": "Requisitos fechados: Chrome extension, chrome.storage.local, export Markdown. Plano direto.",
        "answer": (
            "Bem direto (Manifest V3 + `chrome.storage.local` + export Markdown):\n\n"
            "1. Menu de contexto (`chrome.contextMenus`) para salvar o texto selecionado com URL e data.\n"
            "2. Popup listando os trechos salvos com opcao de remover.\n"
            "3. Botao 'Exportar .md' gerando um Blob Markdown para download direto."
        ),
    },
    {
        "key": "resumo_reuniao_plan", "lang": "pt", "turns": 2,
        "u1": "quero transcrever gravacoes de reuniao e gerar ata",
        "a1": "Legal! Processamento local ou API, e qual formato de entrada/saida?",
        "u2": "entrada MP4, saida Markdown, tudo local no meu PC",
        "think": "Requisitos fechados: MP4 -> Markdown 100% local. Entregar plano pratico.",
        "answer": (
            "Pipeline 100% local (MP4 -> Markdown):\n\n"
            "1. Extrair audio com `ffmpeg` (WAV 16kHz mono).\n"
            "2. Transcrever localmente com `faster-whisper` (modelo `small` ou `medium`).\n"
            "3. Passar a transcricao para um LLM local (llama.cpp/Ollama) gerando a ata em `.md` com topicos e acoes."
        ),
    },
    {
        "key": "escolhe_banco_app", "lang": "pt", "turns": 2,
        "u1": "to montando um SaaS pequeno de agendamento com 50 clientes",
        "a1": "Boa! Qual backend voce ja escolheu e precisa de multi-regiao?",
        "u2": "backend em FastAPI numa VPS unica, escolhe vc o banco",
        "think": "Usuario pediu recomendacao de banco para FastAPI em VPS unica com 50 clientes. Recomendar Postgres (ou SQLite) com criterio claro.",
        "answer": (
            "Para **FastAPI em VPS unica** com ~50 clientes, eu iria de **PostgreSQL**:\n\n"
            "- Aguenta concorrencia de escrita sem dor de cabeca, tem suporte excelente no SQLAlchemy/Alembic e backup trivial com `pg_dump`.\n"
            "- Se quiser zero administracao de servico, **SQLite em modo WAL** tambem segura tranquilamente esse volume em uma VPS unica.\n\n"
            "Eu comecaria com Postgres se pretende crescer o SaaS; SQLite se quer simplicidade maxima."
        ),
    },
    {
        "key": "landing_astro_plan", "lang": "pt", "turns": 2,
        "u1": "preciso de uma landing page pra minha consultoria",
        "a1": "Certo! Quais secoes precisa e onde vai hospedar?",
        "u2": "servicos, cases, formulario de contato e hospedagem na Vercel, escolhe a stack",
        "think": "Requisitos fechados: servicos, cases, formulario de contato, Vercel, escolher stack. Recomendar Astro ou Next.js de forma concisa.",
        "answer": (
            "Para a Vercel com foco em velocidade, recomendo **Astro + Tailwind**:\n\n"
            "1. Pagina estatica com secoes de servicos e cases.\n"
            "2. Formulario de contato enviando para uma API route simples (ou Formspree/Resend).\n"
            "3. Deploy direto na Vercel conectado ao Git."
        ),
    },
    # --- EN (7) ---
    {
        "key": "habit_plan_en", "lang": "en", "turns": 2,
        "u1": "I want to build a minimal habit tracker",
        "a1": "Nice! Web or mobile, local-only or cloud sync, and any preferred stack?",
        "u2": "web app, local-only storage, you pick the simplest stack",
        "think": "All requirements clear: web app, local-only, user wants simplest stack. Give concise recommendation and 3-step plan.",
        "answer": (
            "For a minimal local-only web habit tracker, **React + Vite + Tailwind** with `localStorage` is the cleanest fit:\n\n"
            "1. Daily checklist grid with streak counter per habit.\n"
            "2. Persist state in `localStorage` with a JSON export/import button for backup.\n"
            "3. Deploy as a static bundle anywhere (or run locally)."
        ),
    },
    {
        "key": "changelog_plan_en", "lang": "en", "turns": 3,
        "u1": "I need a changelog generator for our repos",
        "a1": "Sure! Conventional commits or PR titles, and local CLI or CI?",
        "u2": "conventional commits running in GitHub Actions on tag push",
        "a2": "Got it. Which language do you want it written in?",
        "u3": "Python",
        "think": "All slots closed in 3 turns: conventional commits, GitHub Actions on tag push, Python. Concise execution plan.",
        "answer": (
            "All set (Python + conventional commits + GitHub Actions on tag push):\n\n"
            "1. Python script using `git log <prev_tag>..HEAD` to group commits into `feat`, `fix`, and `breaking`.\n"
            "2. Render Markdown release notes and prepend to `CHANGELOG.md`.\n"
            "3. GitHub Actions workflow triggered on `push: tags: 'v*'` that runs the script and attaches notes to the GitHub Release."
        ),
    },
    {
        "key": "doc_search_plan_en", "lang": "en", "turns": 2,
        "u1": "I want a fast search tool over our markdown docs",
        "a1": "Keyword/BM25 or vector search, and CLI or web UI?",
        "u2": "BM25 keyword search as a local CLI in Rust",
        "think": "Requirements closed: Rust local CLI with BM25 over markdown docs. Give concise plan.",
        "answer": (
            "Clean scope (Rust CLI + BM25 over Markdown):\n\n"
            "1. Walk the docs directory with `ignore`/`walkdir` and split files by heading.\n"
            "2. Index chunks using `tantivy` (BM25) into a local cache folder.\n"
            "3. Expose `index` and `search <query>` subcommands printing file path, line, and snippet."
        ),
    },
    {
        "key": "csv_expenses_plan_en", "lang": "en", "turns": 3,
        "u1": "I want a personal expense tracker",
        "a1": "Which stack and how will transactions be entered?",
        "u2": "React + FastAPI + SQLite",
        "a2": "Stack noted. Local CSV upload or bank API?",
        "u3": "local CSV upload, single-user on localhost with no auth",
        "think": "All slots closed: React + FastAPI + SQLite, local CSV upload, single-user localhost, no auth. No conflict. Concise plan.",
        "answer": (
            "Clean, zero-friction setup (local CSV upload means no bank OAuth or login needed):\n\n"
            "1. **FastAPI + SQLite:** `POST /upload` to parse CSV rows and store transactions.\n"
            "2. **Tagging:** simple keyword rules plus inline category edits.\n"
            "3. **React UI:** CSV upload dropzone, monthly filter, and category totals."
        ),
    },
    {
        "key": "status_page_plan_en", "lang": "en", "turns": 2,
        "u1": "we need a lightweight public status page",
        "a1": "Active health checks or manual incidents, and where will it run?",
        "u2": "1-minute HTTP checks on Fly.io, you pick the stack",
        "think": "User answered checks + host and asked me to pick stack. Recommend Go + SQLite on Fly.io concisely.",
        "answer": (
            "For a tiny 1-minute HTTP status page on **Fly.io**, **Go + SQLite** is ideal (single binary, ~15 MB RAM):\n\n"
            "1. Background ticker running HTTP checks every 60s and writing status + latency to SQLite.\n"
            "2. Server-rendered HTML status page showing current state and 24h uptime bars.\n"
            "3. Deploy on a single Fly.io machine with a mounted volume for SQLite."
        ),
    },
    {
        "key": "invoice_parser_plan_en", "lang": "en", "turns": 2,
        "u1": "I need to extract totals from supplier PDF invoices",
        "a1": "Digital text PDFs or scanned images, and where should results go?",
        "u2": "digital text PDFs, export to CSV using a Python CLI",
        "think": "Requirements clear: digital text PDFs -> CSV via Python CLI. Give concise plan.",
        "answer": (
            "Straightforward Python CLI (digital PDFs -> CSV):\n\n"
            "1. Extract text with `pdfplumber` (or `pypdf`) from all PDFs in an input folder.\n"
            "2. Match invoice number, date, and total via configurable regex rules per supplier.\n"
            "3. Write rows to `invoices.csv` and log any unmatched files for manual review."
        ),
    },
    {
        "key": "log_viewer_plan_en", "lang": "en", "turns": 2,
        "u1": "I want a local viewer for JSONL logs",
        "a1": "Terminal TUI or web app, and how big are the files?",
        "u2": "Python terminal TUI, files are under 30 MB",
        "think": "Requirements clear: Python TUI for JSONL logs under 30 MB. Concise plan.",
        "answer": (
            "For under 30 MB in a Python TUI, **Textual** is a great fit:\n\n"
            "1. Load JSONL lines into memory with level/keyword filtering.\n"
            "2. Main `DataTable` showing timestamp, level, and message.\n"
            "3. Side pane showing pretty-printed JSON for the selected row."
        ),
    },
]


def build_chat_resolved(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in CHAT_RESOLVED_SPECS:
        lang = spec["lang"]
        turns: list[tuple[str, str]] = [("user", spec["u1"]), ("assistant", spec["a1"]), ("user", spec["u2"])]
        if spec["turns"] == 3:
            turns.extend([("assistant", spec["a2"]), ("user", spec["u3"])])
        uid = f"v13_chat_resolved_{spec['key']}_{lang}"
        rows.append(
            _row(
                uid,
                "chat_mt_t2_resolved",
                _chat_messages(lang, turns),
                _target(spec["think"], answer=spec["answer"]),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. Single-turn Replay from data/train_stage1_v10_sft.jsonl (105 rows)
#    - stage1_dispatch_replay: 85 rows
#    - stage1_clarify_replay: 20 rows (10 conflict_unresolved + 10 clarify)
# ---------------------------------------------------------------------------
def _passes_leakage(row: dict[str, Any], refs: list[tuple[str, str]]) -> bool:
    full = user_text(row["messages"]).strip().lower()
    full_norm = " ".join(sorted(_norm_tokens(full)))
    turns = [m["content"] for m in row["messages"] if m.get("role") == "user"]
    for _, ref in refs:
        if full == ref.strip().lower():
            return False
        if full_norm and full_norm == " ".join(sorted(_norm_tokens(ref))):
            return False
        for cand in [full] + turns:
            if token_jaccard(cand, ref) >= MAX_JACCARD:
                return False
    for probe in LIVE_PROBE_PROMPTS:
        p_low = probe.lower()
        if p_low in full:
            return False
        for cand in [full] + turns:
            if token_jaccard(cand, probe) >= MAX_JACCARD:
                return False
    return True


def build_replay_rows(root: Path, eval_refs: list[tuple[str, str]], seed: int = 42) -> list[dict[str, Any]]:
    src = root / REPLAY_SOURCE
    if not src.exists():
        raise FileNotFoundError(f"Missing replay source: {src}")

    rng = random.Random(seed)
    dispatch_pool: list[dict[str, Any]] = []
    clarify_conflict_pool: list[dict[str, Any]] = []
    clarify_other_pool: list[dict[str, Any]] = []

    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("bucket") == "chat_natural":
            continue
        parsed = parse_model_output(row["target"], roster=_roster_for(row["messages"]))
        if not (parsed.json_valid and parsed.schema_valid and parsed.parsed_json is not None):
            continue
        if len(parsed.think_text.strip()) < MIN_THINK_LEN:
            continue
        if any(phrase in row["target"] for phrase in BANNED_V12_PHRASES):
            continue
        if not _passes_leakage(row, eval_refs):
            continue

        mode = parsed.parsed_json.get("mode")
        if mode == "dispatch":
            dispatch_pool.append(row)
        elif mode == "clarify":
            if row.get("bucket") == "conflict_unresolved":
                clarify_conflict_pool.append(row)
            else:
                clarify_other_pool.append(row)

    if len(dispatch_pool) < 85:
        raise ValueError(f"Not enough clean dispatch replay rows: {len(dispatch_pool)} < 85")
    if len(clarify_conflict_pool) < 10 or len(clarify_other_pool) < 10:
        raise ValueError(
            f"Not enough clean clarify replay rows: conflict={len(clarify_conflict_pool)}, other={len(clarify_other_pool)}"
        )

    picked_dispatch = rng.sample(dispatch_pool, 85)
    picked_clarify = rng.sample(clarify_conflict_pool, 10) + rng.sample(clarify_other_pool, 10)

    out: list[dict[str, Any]] = []
    for row in picked_dispatch:
        out.append(_row(f"v13_replay_{row['id']}", "stage1_dispatch_replay", row["messages"], row["target"]))
    for row in picked_clarify:
        out.append(_row(f"v13_replay_{row['id']}", "stage1_clarify_replay", row["messages"], row["target"]))
    return out


# ---------------------------------------------------------------------------
# Validation & stats
# ---------------------------------------------------------------------------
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


def check_disjointness(
    rows: list[dict[str, Any]],
    refs: list[tuple[str, str]],
) -> tuple[float, float]:
    max_j_eval = 0.0
    max_j_probe = 0.0
    for row in rows:
        full = user_text(row["messages"]).strip().lower()
        full_norm = " ".join(sorted(_norm_tokens(full)))
        turns = [m["content"] for m in row["messages"] if m.get("role") == "user"]
        for ref_id, ref in refs:
            if full == ref.strip().lower():
                raise ValueError(f"Exact collision: {row['id']} == {ref_id}")
            if full_norm and full_norm == " ".join(sorted(_norm_tokens(ref))):
                raise ValueError(f"Normalized collision: {row['id']} == {ref_id}")
            for cand in [full] + turns:
                j = token_jaccard(cand, ref)
                max_j_eval = max(max_j_eval, j)
                if j >= MAX_JACCARD:
                    raise ValueError(
                        f"Jaccard {j:.3f} >= {MAX_JACCARD:.2f} between {row['id']} and {ref_id}:\n"
                        f"  train: {cand}\n  eval:  {ref}"
                    )
        for probe in LIVE_PROBE_PROMPTS:
            if probe.lower() in full:
                raise ValueError(f"Verbatim probe substring {probe!r} found in {row['id']}")
            for cand in [full] + turns:
                j = token_jaccard(cand, probe)
                max_j_probe = max(max_j_probe, j)
                if j >= MAX_JACCARD:
                    raise ValueError(
                        f"Probe Jaccard {j:.3f} >= {MAX_JACCARD:.2f} between {row['id']} and {probe!r}:\n"
                        f"  train: {cand}"
                    )
    return max_j_eval, max_j_probe


def validate_row(row: dict[str, Any]) -> str | None:
    target = row["target"]
    for phrase in BANNED_V12_PHRASES:
        if phrase in target:
            raise ValueError(f"{row['id']}: banned v12 phrase {phrase!r}")

    m = re.search(r"<think>\s*(.*?)\s*</think>", target, flags=re.DOTALL)
    if not m or len(m.group(1).strip()) < MIN_THINK_LEN:
        raise ValueError(f"{row['id']}: missing or short <think> (< {MIN_THINK_LEN} chars)")

    if row["bucket"].startswith("chat_"):
        return None

    parsed = parse_model_output(target, roster=_roster_for(row["messages"]))
    if not parsed.json_valid:
        raise ValueError(f"{row['id']}: invalid JSON: {parsed.schema_errors}")
    if not parsed.schema_valid or parsed.parsed_json is None:
        raise ValueError(f"{row['id']}: schema error: {parsed.schema_errors}")
    if len(parsed.think_text.strip()) < MIN_THINK_LEN:
        raise ValueError(f"{row['id']}: <think> too short ({len(parsed.think_text.strip())})")

    if not row["bucket"].startswith("stage1_"):
        user_low = user_text(row["messages"]).lower()
        target_low = target.lower()
        for phrase in BANNED_BOILERPLATE:
            if phrase in target_low and phrase not in user_low:
                raise ValueError(f"{row['id']}: unrequested boilerplate {phrase!r}")

    mode = str(parsed.parsed_json.get("mode"))
    if row["bucket"] in ("orch_mt_resolved", "stage1_dispatch_replay") and mode != "dispatch":
        raise ValueError(f"{row['id']}: expected dispatch, got {mode}")
    if row["bucket"] in ("orch_mt_partial", "orch_mt_conflict", "stage1_clarify_replay") and mode != "clarify":
        raise ValueError(f"{row['id']}: expected clarify, got {mode}")
    return mode


def _load_tokenizer() -> Any | None:
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] local tokenizer unavailable ({exc}); using word-count heuristic")
        return None


def sequence_length(row: dict[str, Any], tokenizer: Any | None) -> int:
    if tokenizer is None:
        text = " ".join(m["content"] for m in row["messages"]) + "\n" + row["target"]
        return int(len(text.split()) * 1.45) + 16
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    n = len(tokenizer.encode(prompt, add_special_tokens=False)) + len(tokenizer.encode(row["target"], add_special_tokens=False))
    return n + (1 if tokenizer.eos_token_id is not None else 0)


def _is_pt(row: dict[str, Any]) -> bool:
    uid = row["id"]
    if uid.endswith("_pt"):
        return True
    if uid.endswith("_en"):
        return False
    # Heuristic for replay rows without _pt/_en suffix
    txt = user_text(row["messages"]).lower()
    pt_markers = (" quero ", " preciso ", " pra ", " voce ", " nao ", " com ", " sem ", " arquivo ", " rodar ")
    return any(tok in f" {txt} " for tok in pt_markers)


def build_rows(seed: int = 20261204) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    eval_refs = load_eval_refs(ROOT)

    rows = (
        build_orch_partial(rng)
        + build_orch_conflict(rng)
        + build_orch_resolved(rng)
        + build_chat_t1_concise(rng)
        + build_chat_stack_conflict(rng)
        + build_chat_infra_conflict(rng)
        + build_chat_resolved(rng)
        + build_replay_rows(ROOT, eval_refs, seed=42)
    )

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate row ids in Stage-2 v13 dataset")

    orch_modes: Counter[str] = Counter()
    for row in rows:
        mode = validate_row(row)
        if mode is not None:
            orch_modes[mode] += 1

    max_j_eval, max_j_probe = check_disjointness(rows, eval_refs)

    tokenizer = _load_tokenizer()
    lengths = [(r["id"], sequence_length(r, tokenizer)) for r in rows]
    over = [(uid, n) for uid, n in lengths if n > MAX_LEN]
    if over:
        raise ValueError(f"Sequence length > {MAX_LEN}: {over[:10]}")

    counts = Counter(r["bucket"] for r in rows)
    orch_total = sum(orch_modes.values())
    dispatch_ratio = orch_modes["dispatch"] / max(1, orch_total)
    if not (0.55 <= dispatch_ratio <= 0.65):
        raise ValueError(f"orch dispatch ratio {dispatch_ratio:.3f} outside [0.55, 0.65]")

    pt_count = sum(1 for r in rows if _is_pt(r))
    stats = {
        "total": len(rows),
        "buckets": dict(sorted(counts.items())),
        "orch_total": orch_total,
        "orch_dispatch": orch_modes["dispatch"],
        "orch_clarify": orch_modes["clarify"],
        "orch_dispatch_ratio": round(dispatch_ratio, 4),
        "pt_count": pt_count,
        "en_count": len(rows) - pt_count,
        "pt_ratio": round(pt_count / len(rows), 4),
        "max_token_length": max(n for _, n in lengths),
        "max_jaccard_vs_evals": round(max_j_eval, 4),
        "max_jaccard_vs_probes": round(max_j_probe, 4),
        "tokenizer": "local" if tokenizer is not None else "word-count-heuristic",
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/train_stage2_v13.jsonl")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    rows, stats = build_rows(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {stats['total']} Stage-2 v13 rows to {args.out}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
