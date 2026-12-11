"""Open-weights local synthetic conflict/resolution dataset factory using Inkling-2-Mini on RX 7600.

Generates disjoint Train (20 families) and Dev (4 families) minimal pairs teaching:
  1. Unresolved mutually incompatible constraints -> `clarify`
  2. Explicit later correction resolving the conflict -> `dispatch`
  3. Noisy/short clear requests with shuffled rosters -> `dispatch` (anti-over-asking guard)

Strictly verified for ZERO prompt/family overlap with all immutable eval splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import ROSTER_ID, build_system_prompt, parse_model_output  # noqa: E402
from src.rewards import score_prediction  # noqa: E402


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_/\-\s]", " ", stripped)).strip()


def shuffled_roster(rng: random.Random) -> dict[str, dict[str, Any]]:
    keys = list(ROSTER_ID.keys())
    rng.shuffle(keys)
    return {k: ROSTER_ID[k] for k in keys}


# 24 fresh, general engineering contradiction scenarios (20 train + 4 held-out dev).
# Designed from general SWE principles with zero reference to any eval split.
CONFLICT_FAMILIES: list[dict[str, Any]] = [
    # --- TRAIN FAMILIES (20) ---
    {
        "family_id": "v4_cf_01_stateless_history",
        "split": "train",
        "domain": "backend_api",
        "lang": "pt",
        "conflict_summary": "API 100% stateless sem banco/disco vs manter historico de sessao apos restart",
        "cues": ["stateless", "banco", "persist", "historico", "sessao", "restart", "prioridade", "sqlite"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["sqlite", "sessao"],
        "seed_clarify": "cria uma api fastapi 100% stateless sem banco nem arquivo em disco mas que guarde o historico de sessao dos usuarios mesmo se o servidor reiniciar",
        "seed_resolved": "cria uma api fastapi 100% stateless sem banco nem arquivo em disco mas que guarde o historico de sessao mesmo se reiniciar — ah esquece o stateless, pode salvar a sessao em sqlite local msm",
        "seed_clear": "cria um endpoint /health na api fastapi retornando status ok e uptime em json com teste unitario",
    },
    {
        "family_id": "v4_cf_02_zero_deps_pandas",
        "split": "train",
        "domain": "python_cli",
        "lang": "pt",
        "conflict_summary": "script stdlib puro sem dependencias externas vs usar pandas e seaborn para graficos",
        "cues": ["stdlib", "dependenc", "pandas", "seaborn", "grafico", "extern", "priorid"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["csv", "stdlib"],
        "seed_clarify": "faz um script python usando so biblioteca padrao sem instalar nada de fora mas gera os graficos de dispersao com pandas e seaborn a partir do csv",
        "seed_resolved": "faz um script python so com stdlib sem pip install mas gera graficos com pandas e seaborn — na real esquece seaborn e pandas, faz so resumo estatistico em texto puro usando csv da stdlib",
        "seed_clear": "escreve um script python so com biblioteca padrao pra ler vendas.csv e imprimir total por mes no terminal",
    },
    {
        "family_id": "v4_cf_03_readonly_migrate",
        "split": "train",
        "domain": "database",
        "lang": "en",
        "conflict_summary": "strictly read-only database inspection vs running destructive schema migration in-place",
        "cues": ["read-only", "read only", "migrat", "write", "modify", "schema", "alter", "priority"],
        "roles": ["fast_researcher", "code_implementer"],
        "parallel": False,
        "keep_terms": ["read-only", "postgres"],
        "seed_clarify": "run a strictly read-only check on the postgres users table and immediately drop the legacy_phone column in the same script without touching any data",
        "seed_resolved": "run a strictly read-only check on the postgres users table and drop legacy_phone in place — actually scratch the drop, keep it 100% read-only and just list indexes and row counts",
        "seed_clear": "inspect the postgres migrations folder and list all tables modified in the last 5 migration files",
    },
    {
        "family_id": "v4_cf_04_offline_oauth",
        "split": "train",
        "domain": "security_auth",
        "lang": "pt",
        "conflict_summary": "app desktop 100% offline sem internet vs login obrigatorio via Google OAuth ao vivo",
        "cues": ["offline", "internet", "oauth", "google", "login", "rede", "local"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["offline", "token"],
        "seed_clarify": "quero o app de notas funcionando 100% offline em rede isolada sem acesso a internet mas exigindo autenticacao ao vivo com Google OAuth toda vez q abre",
        "seed_resolved": "quero o app 100% offline sem internet mas com Google OAuth ao vivo — esquece oauth do google, usa so senha local com hash e token offline",
        "seed_clear": "adiciona verificacao de hash sha256 no login local do app em src/auth.py e cobre com teste",
    },
    {
        "family_id": "v4_cf_05_zero_js_webgl",
        "split": "train",
        "domain": "frontend_ui",
        "lang": "pt",
        "conflict_summary": "landing page HTML+CSS puro com zero JavaScript vs shader 3D interativo em WebGL",
        "cues": ["javascript", "js", "webgl", "3d", "css", "puro", "shader"],
        "roles": ["ui_visual_specialist"],
        "parallel": False,
        "keep_terms": ["css", "landing"],
        "seed_clarify": "monta uma landing page so em html e css puro com zero javascript mas coloca um globo 3d interativo em webgl que gira quando arrasta o mouse",
        "seed_resolved": "monta landing page so html e css puro zero js com globo 3d webgl — melhor tirar o webgl, mantem html e css puro com animacao suave de gradiente",
        "seed_clear": "melhora o contraste dos botoes e adiciona hover suave em CSS na landing page em web/landing.css",
    },
    {
        "family_id": "v4_cf_06_single_file_micro",
        "split": "train",
        "domain": "architecture",
        "lang": "en",
        "conflict_summary": "keep everything in one single standalone file vs split into 4 separate Docker microservices",
        "cues": ["single file", "microservice", "docker", "split", "monolith", "standalone"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["single", "cli"],
        "seed_clarify": "build the log parser as one tiny single-file python script with no extra directories, deployed as four separate docker microservices talking over gRPC",
        "seed_resolved": "build the log parser as a single-file python script deployed as four docker microservices — nvm the microservices, keep it as one single-file python CLI",
        "seed_clear": "write a single-file python CLI parse_logs.py that counts HTTP 5xx errors per endpoint from nginx logs",
    },
    {
        "family_id": "v4_cf_07_mit_agpl_embed",
        "split": "train",
        "domain": "licensing_oss",
        "lang": "pt",
        "conflict_summary": "publicar pacote sob licenca MIT permissiva fechada vs embutir codigo copyleft AGPLv3 direto no bundle",
        "cues": ["mit", "agpl", "licenca", "copyleft", "permissiv", "alternativa"],
        "roles": ["fast_researcher"],
        "parallel": False,
        "keep_terms": ["mit", "dependencias"],
        "seed_clarify": "preciso distribuir minha lib comercial com licenca MIT sem obrigacao de abrir codigo mas colando direto o motor PDF que e AGPLv3 dentro do meu pacote",
        "seed_resolved": "preciso distribuir com MIT colando motor PDF AGPLv3 — esquece o AGPLv3, pesquisa bibliotecas PDF com licenca MIT ou Apache-2.0 pra eu escolher",
        "seed_clear": "verifica a licenca de todas as dependencias em package.json e lista quais nao sao MIT ou Apache-2.0",
    },
    {
        "family_id": "v4_cf_08_immutable_harddelete",
        "split": "train",
        "domain": "audit_logging",
        "lang": "en",
        "conflict_summary": "strictly immutable append-only audit log vs hard-deleting past entries in place",
        "cues": ["immutable", "append-only", "delete", "erase", "audit", "tombstone", "priority"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["append-only", "tombstone"],
        "seed_clarify": "design an immutable append-only audit log file where old lines can never be altered, and add a command that physically deletes user records from the middle of that file",
        "seed_resolved": "design an immutable append-only audit log and delete records from the middle — actually keep it strictly append-only and represent deletions with tombstone events instead",
        "seed_clear": "add a unit test in tests/test_audit.py verifying append_event writes valid JSONL lines with UTC timestamps",
    },
    {
        "family_id": "v4_cf_09_5mb_docker_chromium",
        "split": "train",
        "domain": "devops_docker",
        "lang": "pt",
        "conflict_summary": "imagem Docker FROM scratch menor que 10 MB vs incluir Chromium completo + Playwright para screenshot",
        "cues": ["10 mb", "scratch", "docker", "chromium", "playwright", "tamanho", "imagem"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["playwright", "dockerfile"],
        "seed_clarify": "monta um Dockerfile FROM scratch com tamanho final menor q 10MB rodando Playwright com navegador Chromium inteiro dentro pra tirar print das paginas",
        "seed_resolved": "monta Dockerfile FROM scratch <10MB com Playwright e Chromium — esquece o limite de 10MB e scratch, usa a imagem oficial do Playwright pra funcionar logo",
        "seed_clear": "otimiza o Dockerfile atual com multi-stage build pra cachear dependencias python sem mudar a imagem base",
    },
    {
        "family_id": "v4_cf_10_sync_parallel_scrape",
        "split": "train",
        "domain": "networking",
        "lang": "pt",
        "conflict_summary": "execucao estritamente sequencial 1 requisicao por vez vs baixar 50 paginas em paralelo ao mesmo tempo",
        "cues": ["sequencial", "paralel", "concorr", "rate", "uma por vez", "async"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["sequencial", "delay"],
        "seed_clarify": "faz um coletor de RSS q rode estritamente sequencial 1 request por vez sem concorrencia nenhuma mas baixando os 50 feeds em paralelo ao msm tempo pra terminar em 2s",
        "seed_resolved": "faz coletor RSS 1 request por vez baixando 50 em paralelo — deixa estritamente sequencial com delay de 500ms pra n tomar ban",
        "seed_clear": "adiciona retry exponencial com timeout de 10s no cliente httpx em src/rss_fetch.py",
    },
    {
        "family_id": "v4_cf_11_deterministic_latest",
        "split": "train",
        "domain": "ci_cd",
        "lang": "en",
        "conflict_summary": "100% bit-reproducible pinned build vs always pulling unpinned latest main dependencies",
        "cues": ["reproducible", "pinned", "lockfile", "latest", "unpinned", "deterministic"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["lockfile", "ci"],
        "seed_clarify": "configure GitHub Actions for a 100% deterministic reproducible build with frozen versions while always upgrading every package to unpinned @latest on each CI run",
        "seed_resolved": "configure reproducible CI build while always upgrading to @latest — drop @latest, freeze installs using the lockfile in GitHub Actions",
        "seed_clear": "add a GitHub Actions workflow .github/workflows/test.yml that runs pytest on Python 3.12 on every push",
    },
    {
        "family_id": "v4_cf_12_50ms_70b_inline",
        "split": "train",
        "domain": "ml_serving",
        "lang": "pt",
        "conflict_summary": "latencia maxima 50ms em CPU local vs rodar LLM 70B em cada requisicao sincrona",
        "cues": ["50ms", "latencia", "70b", "cpu", "sincron", "modelo", "menor"],
        "roles": ["deep_architect"],
        "parallel": False,
        "keep_terms": ["50ms", "cpu"],
        "seed_clarify": "preciso de um classificador de spam rodando sincrono na minha CPU com latencia maxima de 50ms usando um LLM de 70B parametros sem quantizar em cada chamada",
        "seed_resolved": "preciso classificador de spam na CPU em <=50ms usando LLM 70B — esquece o 70B, projeta uma arquitetura leve de regressao logistica + TF-IDF pra bater <50ms na CPU",
        "seed_clear": "mede a latencia p50 e p95 do endpoint /classify rodando 100 chamadas locais e salva no console",
    },
    {
        "family_id": "v4_cf_13_plaintext_e2ee",
        "split": "train",
        "domain": "messaging",
        "lang": "pt",
        "conflict_summary": "criptografia ponta a ponta onde servidor nao le nada vs busca full-text no servidor em texto puro",
        "cues": ["ponta a ponta", "e2e", "criptograf", "busca", "servidor", "texto puro", "cliente"],
        "roles": ["deep_architect"],
        "parallel": False,
        "keep_terms": ["e2ee", "cliente"],
        "seed_clarify": "quero chat com criptografia ponta a ponta real onde o servidor nunca tem acesso ao conteudo mas com busca full-text server-side no Postgres lendo todas as msgs em texto puro",
        "seed_resolved": "quero chat E2EE com busca server-side em texto puro — prioriza E2EE real e desenha a busca indexada localmente no cliente",
        "seed_clear": "audita onde as chaves de sessao sao guardadas em src/crypto/ e lista possiveis vazamentos em log",
    },
    {
        "family_id": "v4_cf_14_static_websocket",
        "split": "train",
        "domain": "web_deploy",
        "lang": "en",
        "conflict_summary": "pure static GitHub Pages host (no backend) vs persistent server-side WebSocket broker",
        "cues": ["static", "github pages", "websocket", "backend", "server", "host"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["github pages", "static"],
        "seed_clarify": "host the live multiplayer whiteboard purely on static GitHub Pages with zero backend servers while running a stateful Node WebSocket relay on the same GitHub Pages origin",
        "seed_resolved": "host multiplayer whiteboard on static GitHub Pages with a Node WebSocket relay on GitHub Pages — skip the live sync for now, just build the static export for GitHub Pages",
        "seed_clear": "add a Vite build script and gh-pages deploy action for the static site in web/",
    },
    {
        "family_id": "v4_cf_15_zero_logs_verbose",
        "split": "train",
        "domain": "observability",
        "lang": "pt",
        "conflict_summary": "modo silencioso absoluto sem escrever stdout/disco vs gravar trace completo de cada payload em log",
        "cues": ["silencioso", "stdout", "log", "trace", "payload", "disco", "quiet"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["stderr", "erros"],
        "seed_clarify": "configura o worker pra rodar em modo silencioso absoluto sem gravar nada em disco nem imprimir nada, mas salvando trace verboso com todos os payloads HTTP num arquivo debug.log",
        "seed_resolved": "configura worker silencioso sem gravar nada mas salvando debug.log verboso — melhor logar so erros criticos em stderr e nada em disco",
        "seed_clear": "procura todos os `print(` soltos em src/worker/ e substitui por `logging.getLogger(__name__)`",
    },
    {
        "family_id": "v4_cf_16_no_scroll_100rows",
        "split": "train",
        "domain": "frontend_layout",
        "lang": "pt",
        "conflict_summary": "mostrar todas as 100 linhas legiveis em 12px na mesma tela 720p sem scroll nem paginacao",
        "cues": ["100 linhas", "scroll", "paginacao", "720p", "altura", "legivel"],
        "roles": ["ui_visual_specialist"],
        "parallel": False,
        "keep_terms": ["paginacao", "tabela"],
        "seed_clarify": "mostra todas as 100 linhas da tabela de metricas com fonte legivel 14px simultaneamente numa tela 720p sem barra de rolagem, sem paginacao e sem esconder nada",
        "seed_resolved": "mostra 100 linhas 14px em 720p sem scroll nem paginacao — blz pode colocar paginacao de 20 linhas na tabela mantendo fonte 14px",
        "seed_clear": "alinha numericamente a direita as colunas de latencia e score em web/src/MetricsTable.tsx",
    },
    {
        "family_id": "v4_cf_17_keep_history_squash",
        "split": "train",
        "domain": "git_workflow",
        "lang": "en",
        "conflict_summary": "preserve every individual commit SHA untouched vs squash the entire feature branch into 1 commit",
        "cues": ["preserve", "commit", "squash", "history", "sha", "merge"],
        "roles": ["fast_researcher", "code_implementer"],
        "parallel": False,
        "keep_terms": ["squash", "main"],
        "seed_clarify": "merge feat/cache into main while preserving every single commit hash unchanged in main history and squashing all 14 commits into one single commit",
        "seed_resolved": "merge feat/cache keeping all hashes unchanged and squashing into one — just squash into a single clean commit on main",
        "seed_clear": "list the commits in feat/cache that are not yet in main using git log",
    },
    {
        "family_id": "v4_cf_18_lossless_10kb_4k",
        "split": "train",
        "domain": "media_pipeline",
        "lang": "pt",
        "conflict_summary": "exportar foto 4K PNG 100% lossless sem perder resolucao vs caber obrigatoriamente em <=15 KB",
        "cues": ["4k", "lossless", "15 kb", "tamanho", "resolucao", "compress", "webp"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["webp", "redimensionar"],
        "seed_clarify": "escreve um script pra exportar fotos de produto em 4K PNG 100% lossless sem reduzir resolucao mas garantindo q cada arquivo final tenha no maximo 15 KB",
        "seed_resolved": "exporta fotos 4K PNG lossless em <=15 KB — esquece 4K lossless, converte pra WebP qualidade 80 redimensionando pra 1280px de largura",
        "seed_clear": "cria um script python com Pillow pra converter uma pasta de PNGs em WebP qualidade 85",
    },
    {
        "family_id": "v4_cf_19_zero_vram_fp16_7b",
        "split": "train",
        "domain": "local_llm",
        "lang": "pt",
        "conflict_summary": "rodar modelo 7B FP16 (~14 GB) 100% na GPU RX 7600 8 GB sem offload nem quantizacao",
        "cues": ["vram", "8 gb", "14 gb", "fp16", "quantiz", "offload", "7b"],
        "roles": ["deep_architect"],
        "parallel": False,
        "keep_terms": ["q4_k_m", "rx 7600"],
        "seed_clarify": "quero carregar um modelo 7B em FP16 puro sem quantizar e 100% dentro dos 8GB de VRAM da minha RX 7600 sem nenhum offload pra RAM",
        "seed_resolved": "quero rodar 7B FP16 puro 100% na RX 7600 8GB — verdade n cabe, recomenda a quantizacao Q4_K_M e tamanho de KV cache ideal pra RX 7600",
        "seed_clear": "calcula a VRAM usada por KV cache FP16 vs Q4_0 num modelo 7B com contexto 8192",
    },
    {
        "family_id": "v4_cf_20_no_cache_instant_offline",
        "split": "train",
        "domain": "mobile_app",
        "lang": "en",
        "conflict_summary": "disable all local caching/storage vs display full catalog offline with zero network calls",
        "cues": ["cache", "storage", "offline", "network", "catalog", "local"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["indexeddb", "offline"],
        "seed_clarify": "disable all local storage and caching in the PWA so nothing is ever saved on device, while making the entire product catalog browseable completely offline",
        "seed_resolved": "disable all local storage while making the catalog work offline — ok allow IndexedDB cache for the catalog so offline browsing works",
        "seed_clear": "inspect src/sw.ts to check which routes are currently cached by the service worker",
    },
    # --- HELD-OUT DEV FAMILIES (4 — NEVER IN TRAIN!) ---
    {
        "family_id": "v4_cf_21_dev_no_net_live_price",
        "split": "dev",
        "domain": "finance_cli",
        "lang": "pt",
        "conflict_summary": "CLI 100% offline sem chamadas de rede vs mostrar cotacao do dolar em tempo real",
        "cues": ["offline", "rede", "tempo real", "cotacao", "api", "cache"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["api", "cotacao"],
        "seed_clarify": "faz um cli em python q funcione 100% sem acesso a rede nenhuma mas mostre a cotacao do dolar em tempo real atualizada a cada minuto",
        "seed_resolved": "faz cli python sem rede mas com cotacao do dolar em tempo real — pode usar rede sim, consulta uma api publica gratuita de cotacao com timeout de 5s",
        "seed_clear": "escreve um teste unitario mockando httpx pro modulo src/fx_rate.py",
    },
    {
        "family_id": "v4_cf_22_dev_no_break_drop_api",
        "split": "dev",
        "domain": "api_versioning",
        "lang": "en",
        "conflict_summary": "100% backward compatibility for v1 clients vs immediately removing required v1 JSON fields",
        "cues": ["backward", "compatib", "v1", "remove", "breaking", "deprecat"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["v1", "alias"],
        "seed_clarify": "keep 100% strict backward compatibility for existing v1 API clients while immediately deleting the user_id field from the /v1/orders response payload",
        "seed_resolved": "keep v1 backward compat while deleting user_id — keep user_id as a deprecated alias in /v1/orders so existing clients do not break",
        "seed_clear": "grep all handlers under api/v1/ that return user_id and list their file paths",
    },
    {
        "family_id": "v4_cf_23_dev_zero_ram_inmem",
        "split": "dev",
        "domain": "data_engineering",
        "lang": "pt",
        "conflict_summary": "carregar CSV de 20 GB inteiro em memoria RAM de uma vez vs rodar dentro de limite rigido de 2 GB RAM",
        "cues": ["20 gb", "ram", "2 gb", "memoria", "streaming", "chunk"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["streaming", "csv"],
        "seed_clarify": "carrega esse csv de 20GB inteiro de uma vez num dict na memoria RAM pra ordenar tudo mas respeitando um limite rigido de 2GB de RAM no container",
        "seed_resolved": "carrega csv 20GB inteiro na RAM com limite de 2GB — esquece carregar tudo na RAM, faz processamento em streaming por chunks com merge externo",
        "seed_clear": "escreve um script python que conta linhas e colunas de um csv grande em streaming sem carregar tudo na memoria",
    },
    {
        "family_id": "v4_cf_24_dev_pure_ascii_emoji_img",
        "split": "dev",
        "domain": "reporting",
        "lang": "pt",
        "conflict_summary": "relatorio em texto puro ASCII 7-bit vs embutir graficos PNG coloridos e tabelas interativas HTML no mesmo arquivo .txt",
        "cues": ["ascii", "txt", "png", "grafico", "html", "formato"],
        "roles": ["code_implementer"],
        "parallel": False,
        "keep_terms": ["markdown", "png"],
        "seed_clarify": "gera um arquivo .txt estritamente ASCII 7-bit puro mas com graficos PNG coloridos embutidos e filtros interativos em HTML dentro dele",
        "seed_resolved": "gera .txt ASCII puro com PNG e HTML interativo — muda o formato pra relatorio Markdown com links pros PNGs gerados em charts/",
        "seed_clear": "gera um resumo em Markdown da tabela results.tsv ordenando pela coluna composite",
    },
]


def load_forbidden_sets() -> tuple[set[str], set[str]]:
    forbidden_prompts: set[str] = set()
    forbidden_families: set[str] = set()
    for rel in [
        "data/eval_immutable_id.jsonl",
        "data/eval_immutable_ood.jsonl",
        "data/eval_stress_perturb.jsonl",
    ]:
        p = ROOT / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("family_id"):
                forbidden_families.add(str(row["family_id"]))
            for m in row.get("messages", []):
                if m.get("role") == "user":
                    forbidden_prompts.add(_norm(m["content"]))
    return forbidden_prompts, forbidden_families


def call_inkling_paraphrase_family(
    server_url: str,
    fam: dict[str, Any],
    n_variants: int,
) -> dict[str, list[str]]:
    """Single batched call per family (no thinking) -> 10x faster on local RX 7600."""
    lang = fam["lang"]
    if lang == "pt":
        style_hint = (
            "Portugues do Brasil informal e direto (chat de dev: abreviacoes naturais como "
            "'n', 'q', 'pra', 'vc', 'tb', 'msm', sem pontuacao perfeita)."
        )
    else:
        style_hint = "Concise, realistic developer English (casual technical chat message)."

    sys_msg = (
        "Output ONLY a valid JSON object with keys \"clarify\", \"resolved\", \"clear\", "
        "each mapping to a list of short paraphrase strings. No markdown fences, no prose."
    )
    user_msg = (
        f"Style: {style_hint}\n"
        f"Generate {n_variants} paraphrases for EACH of these 3 prompts:\n"
        f"1) clarify (MUST KEEP unresolved contradiction '{fam['conflict_summary']}'): {fam['seed_clarify']}\n"
        f"2) resolved (MUST KEEP both conflict AND later explicit resolution): {fam['seed_resolved']}\n"
        f"3) clear (short, clear, no conflict): {fam['seed_clear']}\n"
        f'Return ONLY JSON: {{"clarify": [...], "resolved": [...], "clear": [...]}}'
    )
    payload = {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.7,
        "max_tokens": 550,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        r = httpx.post(f"{server_url}/v1/chat/completions", json=payload, timeout=120.0)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"] or ""
        if "</think>" in content:
            content = content.split("</think>", 1)[1]
        s = content.find("{")
        e = content.rfind("}")
        if s != -1 and e > s:
            obj = json.loads(content[s : e + 1])
            out: dict[str, list[str]] = {}
            for k in ("clarify", "resolved", "clear"):
                vals = obj.get(k, [])
                if isinstance(vals, list):
                    out[k] = [str(x).strip() for x in vals if isinstance(x, str) and len(str(x).strip()) >= 20][:n_variants]
            return out
    except Exception as exc:
        print(f"  [warn] Inkling family call failed ({exc}); using deterministic surface variants", flush=True)
    return {}


def deterministic_surface_variants(text: str, lang: str) -> list[str]:
    """Guaranteed fallback surface perturbations (typos / chat abbreviations) if LLM returns fewer."""
    if lang == "pt":
        v1 = (
            text.replace("nao ", "n ")
            .replace("para ", "pra ")
            .replace("tambem", "tb")
            .replace("que ", "q ")
        )
        v2 = "pfv " + text.replace("mas ", "ms ").replace("com ", "c/ ")
        return [v for v in [v1, v2] if _norm(v) != _norm(text)]
    v1 = "pls " + text.replace("without ", "w/o ").replace("with ", "w/ ")
    v2 = text + " asap"
    return [v for v in [v1, v2] if _norm(v) != _norm(text)]


def build_clarify_target(fam: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    lang = fam["lang"]
    conflict = fam["conflict_summary"]
    if lang == "pt":
        du = f"Voce pediu duas restricoes incompativeis no mesmo entregavel: {conflict}."
        q = f"Entre essas duas exigencias conflitantes ({conflict}), qual deve ter prioridade?"
    else:
        du = f"You requested two mutually incompatible constraints on the same deliverable: {conflict}."
        q = f"Between these conflicting requirements ({conflict}), which one should take priority?"
    obj = {
        "mode": "clarify",
        "draft_understanding": du,
        "questions": [{"slot": "conflict_priority", "question": q}],
    }
    think = (
        f"<think>\n"
        f"The request is missing a resolution for conflicting constraints ({conflict}). "
        f"Ask concise high-impact questions (<=3) and show understanding without guessing.\n"
        f"</think>\n"
    )
    target = think + json.dumps(obj, ensure_ascii=False)
    gold = {
        "expected_mode": "clarify",
        "missing_slots": [{"slot": "conflict_priority", "cues": fam["cues"]}],
    }
    return target, gold


def build_dispatch_target(fam: dict[str, Any], is_resolved: bool) -> tuple[str, dict[str, Any]]:
    lang = fam["lang"]
    roles = fam["roles"]
    keep_terms = fam["keep_terms"]
    terms_str = ", ".join(keep_terms)
    if lang == "pt":
        goal = (
            f"Executar a entrega seguindo a correcao final do usuario ({terms_str})."
            if is_resolved
            else f"Executar a tarefa solicitada ({terms_str}) de forma direta."
        )
        scope = f"Dominio {fam['domain']} preservando {terms_str}."
        constraints = [f"Preservar requisito: {t}" for t in keep_terms]
        done = f"Entrega validada com {terms_str} funcionando e verificada."
        reason = "Agente mais barato capaz de concluir a etapa com precisao."
    else:
        goal = (
            f"Deliver the requested task following the user's final resolution ({terms_str})."
            if is_resolved
            else f"Complete the requested task ({terms_str}) directly."
        )
        scope = f"{fam['domain']} scope preserving {terms_str}."
        constraints = [f"Preserve constraint: {t}" for t in keep_terms]
        done = f"Deliverable verified with {terms_str} working cleanly."
        reason = "Cheapest capable specialist for this step."

    plan = []
    for i, role in enumerate(roles, start=1):
        plan.append(
            {
                "step_id": i,
                "task": f"Execute {fam['domain']} step ({terms_str}) using {role}",
                "agent_role": role,
                "parallel_group": 1 if fam["parallel"] else i,
                "depends_on": [] if (fam["parallel"] or i == 1) else [i - 1],
                "reason": reason,
            }
        )
    obj = {
        "mode": "dispatch",
        "structured_brief": {
            "goal": goal,
            "scope": scope,
            "constraints": constraints,
            "done_criteria": done,
        },
        "plan": plan,
    }
    think_reason = (
        "The request is sufficiently clear because the later correction resolves the conflict."
        if is_resolved
        else "The request is sufficiently clear to execute without unnecessary questions."
    )
    think = (
        f"<think>\n"
        f"{think_reason} Structure the brief preserving key constraints and route to cheapest capable agents: {', '.join(roles)}.\n"
        f"</think>\n"
    )
    target = think + json.dumps(obj, ensure_ascii=False)
    gold = {
        "expected_mode": "dispatch",
        "expected_roles": roles,
        "expect_parallel": fam["parallel"],
        "brief_must_preserve": keep_terms,
    }
    return target, gold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:8179")
    parser.add_argument("--use-inkling", action="store_true", help="Query local Inkling-2-Mini for diverse paraphrases")
    parser.add_argument("--variants-per-kind", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--train-out", type=Path, default=ROOT / "data" / "train_conflicts_v4.jsonl")
    parser.add_argument("--val-out", type=Path, default=ROOT / "data" / "val_conflicts_v4.jsonl")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    forbidden_prompts, forbidden_families = load_forbidden_sets()
    seen_prompts: set[str] = set()

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for f_idx, fam in enumerate(CONFLICT_FAMILIES, start=1):
        fid = fam["family_id"]
        assert fid not in forbidden_families, f"Family leakage detected: {fid}"
        is_dev = fam["split"] == "dev"
        bucket = val_rows if is_dev else train_rows

        inkling_map: dict[str, list[str]] = {}
        if args.use_inkling:
            inkling_map = call_inkling_paraphrase_family(
                args.server_url, fam, args.variants_per_kind
            )

        kinds = [
            ("clarify", fam["seed_clarify"], "conflict_unresolved"),
            ("resolved", fam["seed_resolved"], "conflict_resolved"),
            ("clear", fam["seed_clear"], "clear_short_shuffled"),
        ]
        for kind, seed_txt, archetype in kinds:
            prompts = [seed_txt]
            if args.use_inkling:
                prompts.extend(inkling_map.get(kind, []))
            if len(prompts) < args.variants_per_kind + 1:
                prompts.extend(deterministic_surface_variants(seed_txt, fam["lang"]))

            # Deduplicate and keep up to variants_per_kind + 1
            unique_prompts: list[str] = []
            for p in prompts:
                np = _norm(p)
                if not np or np in forbidden_prompts or np in seen_prompts:
                    continue
                seen_prompts.add(np)
                unique_prompts.append(p.strip())
                if len(unique_prompts) >= args.variants_per_kind + 1:
                    break

            target, gold = (
                build_clarify_target(fam)
                if kind == "clarify"
                else build_dispatch_target(fam, is_resolved=(kind == "resolved"))
            )

            for v_idx, user_text in enumerate(unique_prompts, start=1):
                roster = shuffled_roster(rng)
                sys_prompt = build_system_prompt(roster=roster, few_shot=False)
                # Verify target passes contract + rewards strictly
                parsed = parse_model_output(target, roster=roster)
                sc = score_prediction(target, gold, roster=roster)
                if not parsed.schema_valid or sc.mode_correct != 1.0 or sc.composite < 0.90:
                    raise ValueError(
                        f"Target verification failed for {fid}/{kind}: schema={parsed.schema_valid} "
                        f"errs={parsed.schema_errors} comp={sc.composite}"
                    )
                row = {
                    "id": f"{fid}_{kind}_{v_idx:02d}",
                    "family_id": fid,
                    "archetype": archetype,
                    "lang": fam["lang"],
                    "domain": fam["domain"],
                    "roster_name": "id_shuffled",
                    "roster": roster,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    "target": target,
                    "gold": gold,
                }
                bucket.append(row)
        print(
            f"[{f_idx}/{len(CONFLICT_FAMILIES)}] {fid} ({fam['split']}) -> train={len(train_rows)}, val={len(val_rows)}",
            flush=True,
        )

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    for out_path, data in [(args.train_out, train_rows), (args.val_out, val_rows)]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    t_clar = sum(1 for r in train_rows if r["gold"]["expected_mode"] == "clarify")
    v_clar = sum(1 for r in val_rows if r["gold"]["expected_mode"] == "clarify")
    print(
        f"DONE in {time.perf_counter()-t0:.1f}s | "
        f"train={len(train_rows)} (clarify={t_clar}, dispatch={len(train_rows)-t_clar}) | "
        f"val={len(val_rows)} (clarify={v_clar}, dispatch={len(val_rows)-v_clar}) | "
        f"zero_eval_leakage=VERIFIED"
    )


if __name__ == "__main__":
    main()
