"""Build Stage-1 Micro-SFT seed dataset (130 diverse bilingual examples).

Teaches three surgical habits before Top-3 Niche + Crossover EGGROLL:
  1. Critical <think> before committing: explicitly list user constraints and check
     for technical/architectural/hardware/config/logical contradictions BEFORE
     choosing `clarify` vs `dispatch`.
  2. Exact fidelity & zero boilerplate: preserve EVERY explicit user detail
     (filenames, paths, stack, hosting, ports, flags, monetization, "sem X"
     restrictions) verbatim in `structured_brief` & `plan`, with ZERO invented
     boilerplate (`dark/light`, `responsivo mobile`, `docs`, `unit tests` unless
     requested), exact `parallel_group`, and accurate specialist roles.
  3. Preserve natural PT-BR/EN `chat` mode (single-turn and multi-turn): catch
     impossible premises crisply, give opinionated trade-offs on "ainda nao decidi",
     and respect exact constraints without repeat loops.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_eggroll_elitist import build_val_slice  # noqa: E402
from src.contract import (  # noqa: E402
    ID_TO_OOD_ROLE,
    ROSTER_ID,
    ROSTER_OOD,
    build_system_prompt,
    parse_model_output,
)
from src.rewards import score_prediction  # noqa: E402

BANNED_BOILERPLATE: tuple[str, ...] = (
    "tema dark/light",
    "dark/light",
    "responsivo mobile",
    "artigos de ia",
    "artigos cientificos",
    "meus artigos",
    "preservar ordem de colunas",
)

CHAT_SYSTEM_PROMPTS_PT: tuple[str, ...] = (
    "Voce e um assistente tecnico direto, critico e pratico. Responda em PT-BR de forma clara, aponte premissas incompativeis logo de cara e respeite cada restricao do usuario sem inventar requisitos.",
    "Assistente pratico de engenharia e IA. Seja objetivo, critique ideias inviaveis com alternativas concretas e nunca invente escopo extra.",
    "Voce ajuda o usuario a refinar ideias tecnicas em PT-BR. De recomendacoes com trade-offs reais e siga exatamente as restricoes informadas.",
)

CHAT_SYSTEM_PROMPTS_EN: tuple[str, ...] = (
    "You are a concise, critical-thinking technical assistant. Reply directly in the user's language, catch impossible premises early, and honor every explicit constraint without inventing extras.",
    "Practical engineering assistant. Be direct, give concrete trade-offs when asked to choose, and never add unrequested boilerplate.",
)


def _norm_tokens(text: str) -> set[str]:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return set(re.findall(r"[a-z0-9_/\-\.]+", stripped))


def token_jaccard(a: str, b: str) -> float:
    ta = _norm_tokens(a)
    tb = _norm_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _shuffled_roster(rng: random.Random, use_ood: bool) -> tuple[str, dict[str, dict[str, Any]], dict[str, str]]:
    base = ROSTER_OOD if use_ood else ROSTER_ID
    keys = list(base.keys())
    rng.shuffle(keys)
    roster = {k: base[k] for k in keys}
    if use_ood:
        return "ood_shuffled", roster, dict(ID_TO_OOD_ROLE)
    return "id_shuffled", roster, {k: k for k in ROSTER_ID}


def _user_text_from_messages(messages: list[dict[str, str]]) -> str:
    return " ".join(m["content"] for m in messages if m.get("role") == "user")


# ---------------------------------------------------------------------------
# GROUP A: 45 conflict_unresolved -> clarify (6 distinct contradiction families)
# ---------------------------------------------------------------------------
# Fields per spec:
#   id, family, lang, domain, user, think, draft, questions, missing_slots
GROUP_A_CONFLICTS: list[dict[str, Any]] = [
    # --- Family 1: Desktop/native shell vs static web host (8 rows: 5 PT, 3 EN) ---
    {
        "id": "s1a_desk_electron_vercel",
        "family": "desktop_vs_static_host",
        "lang": "pt",
        "domain": "web_desktop",
        "user": "monta um app de notas em Electron + SQLite local mas quero que rode direto no Vercel static sem instalador nem backend",
        "think": "Requisitos explicitos: app de notas em Electron com SQLite local, rodando no Vercel static sem instalador nem backend. Contradicao: Electron e um runtime desktop nativo (Chromium + Node + acesso a disco pro SQLite), nao um bundle HTML/JS estatico executavel dentro do Vercel static. Preciso clarificar se o alvo e um web app estatico/serverless no Vercel ou um app desktop Electron instalado localmente.",
        "draft": "Voce quer um app de notas usando Electron + SQLite local, mas hospedado como site estatico no Vercel sem instalador nem backend.",
        "questions": [
            {"slot": "platform_conflict", "question": "Electron + SQLite local exige execucao desktop nativa e nao roda dentro do Vercel static. Voce quer (1) um web app SPA/PWA no Vercel usando IndexedDB/API, ou (2) um app desktop Electron com instalador local?"},
        ],
        "missing_slots": [{"slot": "platform_conflict", "cues": ["electron", "vercel", "desktop", "estatico", "sqlite", "incompat", "web"]}],
    },
    {
        "id": "s1a_desk_qt_ghpages",
        "family": "desktop_vs_static_host",
        "lang": "pt",
        "domain": "desktop_ui",
        "user": "quero publicar meu editor de audio em C++ Qt6 com acesso ASIO direto no GitHub Pages pra galera abrir no navegador sem baixar nada",
        "think": "Requisitos: editor de audio em C++ Qt6 usando driver ASIO local, publicado no GitHub Pages para abrir direto no navegador sem download de binario. Contradicao: GitHub Pages serve apenas arquivos estaticos HTTP (HTML/JS/WASM) no sandbox do browser, que nao executa binarios desktop Qt6 nem acessa drivers ASIO do SO. Modo clarify com pergunta objetiva separando WebAudio/WASM vs desktop C++.",
        "draft": "Voce quer um editor de audio C++ Qt6 com ASIO rodando no navegador via GitHub Pages sem download.",
        "questions": [
            {"slot": "runtime_conflict", "question": "Binarios C++ Qt6 e drivers ASIO nao rodam no GitHub Pages nem dentro do sandbox do navegador. Prefere (1) interface web em JS/WebAssembly (WebAudio, sem ASIO) no GitHub Pages, ou (2) app desktop Qt6 compilado para download?"}
        ],
        "missing_slots": [{"slot": "runtime_conflict", "cues": ["qt6", "asio", "github pages", "navegador", "desktop", "wasm", "nao rodam"]}],
    },
    {
        "id": "s1a_desk_flutter_netlify",
        "family": "desktop_vs_static_host",
        "lang": "pt",
        "domain": "desktop_ui",
        "user": "cria um PDV em Flutter Desktop pra ler porta serial COM1 da impressora termica hospedado 100% no Netlify estatico",
        "think": "Requisitos: sistema PDV em Flutter Desktop lendo porta serial COM1 para impressora termica, hospedado 100% no Netlify estatico. Contradicao: Netlify estatico entrega apenas assets web no navegador, onde nao e possivel rodar binario Flutter Desktop nativo com acesso irrestrito a porta COM1 (salvo WebSerial parcial em Chrome). Preciso confirmar se sera app desktop nativo instalado ou web app via WebSerial.",
        "draft": "Voce quer um PDV em Flutter Desktop acessando porta serial COM1 hospedado como site estatico no Netlify.",
        "questions": [
            {"slot": "host_hardware_conflict", "question": "Flutter Desktop nativo com acesso direto a COM1 nao pode rodar dentro do Netlify estatico. Quer (1) binario Flutter Desktop local com instalador, ou (2) app Flutter Web no Netlify tentando WebSerial no Chrome?"}
        ],
        "missing_slots": [{"slot": "host_hardware_conflict", "cues": ["flutter", "com1", "netlify", "estatico", "desktop", "webserial", "local"]}],
    },
    {
        "id": "s1a_desk_gtk4_cfpages",
        "family": "desktop_vs_static_host",
        "lang": "pt",
        "domain": "desktop_ui",
        "user": "faz um visualizador de logs em Rust GTK4 abrindo arquivos locais de /var/log e sobe ele no Cloudflare Pages estatico",
        "think": "Requisitos: visualizador de logs em Rust GTK4 lendo /var/log localmente, publicado no Cloudflare Pages estatico. Contradicao: GTK4 e um toolkit nativo Linux que le o filesystem local, incompativel com hospedagem web estatica no Cloudflare Pages e sandbox do browser. Preciso perguntar se quer CLI/app GTK4 local ou SPA web no Cloudflare Pages com upload manual de arquivo.",
        "draft": "Voce quer um visualizador Rust GTK4 lendo /var/log hospedado no Cloudflare Pages estatico.",
        "questions": [
            {"slot": "shell_conflict", "question": "Rust GTK4 com leitura direta de /var/log e um binario desktop Linux e nao roda no Cloudflare Pages estatico. Prefere (1) app web no Cloudflare Pages onde o usuario faz upload do log, ou (2) binario GTK4 local?"}
        ],
        "missing_slots": [{"slot": "shell_conflict", "cues": ["gtk4", "cloudflare pages", "/var/log", "desktop", "upload", "estatico", "binario"]}],
    },
    {
        "id": "s1a_desk_pyqt_s3",
        "family": "desktop_vs_static_host",
        "lang": "pt",
        "domain": "desktop_ui",
        "user": "preciso de um launcher de scripts em Python PyQt6 com system tray do Windows rodando num bucket S3 estatico como pagina web",
        "think": "Requisitos: launcher em Python PyQt6 com icone na system tray do Windows, servido como pagina web em S3 estatico. Contradicao: PyQt6 e system tray nativa do Windows exigem processo Python local no SO, impossivel em um site estatico de bucket S3. Preciso esclarecer entre app web estatico no S3 ou executavel PyQt6 local.",
        "draft": "Voce quer um launcher PyQt6 com system tray do Windows servido como pagina web em S3 estatico.",
        "questions": [
            {"slot": "platform_conflict", "question": "PyQt6 com system tray do Windows exige execucao nativa local e nao roda em S3 estatico no navegador. Deseja um painel web estatico no S3 ou um executavel desktop PyQt6?"}
        ],
        "missing_slots": [{"slot": "platform_conflict", "cues": ["pyqt6", "system tray", "s3", "estatico", "desktop", "windows", "navegador"]}],
    },
    {
        "id": "s1a_desk_tauri_cfpages_en",
        "family": "desktop_vs_static_host",
        "lang": "en",
        "domain": "web_desktop",
        "user": "ship a Tauri + Rust desktop file manager that invokes local ripgrep binaries, hosted directly as a static site on Cloudflare Pages",
        "think": "Explicit requirements: Tauri + Rust desktop file manager spawning local ripgrep, hosted as a static site on Cloudflare Pages. Contradiction: Tauri compiles a native desktop binary with OS process access, whereas Cloudflare Pages only serves static browser assets without native process spawning. Must clarify whether to target a native desktop release download or a browser-based static web app.",
        "draft": "You want a Tauri + Rust desktop file manager running local ripgrep, hosted directly on Cloudflare Pages as a static site.",
        "questions": [
            {"slot": "platform_conflict", "question": "Tauri native binaries and local ripgrep spawning cannot run inside Cloudflare Pages static hosting. Should we build (1) a downloadable Tauri desktop app (using Pages only for its landing/download page), or (2) a pure browser web app?"}
        ],
        "missing_slots": [{"slot": "platform_conflict", "cues": ["tauri", "cloudflare pages", "static", "desktop", "ripgrep", "browser", "cannot"]}],
    },
    {
        "id": "s1a_desk_winui_firebase_en",
        "family": "desktop_vs_static_host",
        "lang": "en",
        "domain": "desktop_ui",
        "user": "create a WinUI 3 C# desktop dashboard using Windows Registry APIs and deploy the running app inside Firebase static hosting",
        "think": "Explicit requirements: WinUI 3 C# desktop app reading Windows Registry, deployed as a live app inside Firebase static hosting. Contradiction: WinUI 3 and Windows Registry APIs require native Windows execution and cannot run inside Firebase static web hosting. Must clarify target runtime: native Windows installer vs static web dashboard.",
        "draft": "You want a WinUI 3 C# app accessing the Windows Registry deployed as a live app on Firebase static hosting.",
        "questions": [
            {"slot": "runtime_conflict", "question": "WinUI 3 and Windows Registry APIs only run as native Windows desktop executables, not on Firebase static hosting. Do you want a Windows desktop app or a browser-based React/TS dashboard on Firebase?"}
        ],
        "missing_slots": [{"slot": "runtime_conflict", "cues": ["winui", "registry", "firebase", "static", "windows", "desktop", "browser"]}],
    },
    {
        "id": "s1a_desk_avalonia_surge_en",
        "family": "desktop_vs_static_host",
        "lang": "en",
        "domain": "desktop_ui",
        "user": "build a native Avalonia .NET desktop IDE with local PTY terminal access and serve it purely via Surge.sh static hosting",
        "think": "Explicit requirements: native Avalonia .NET desktop IDE with local PTY access, served purely via Surge.sh static hosting. Contradiction: a native desktop IDE with PTY spawning requires OS-level execution, while Surge.sh only hosts static frontend assets without server or native PTY support. Need to clarify native desktop distribution vs web IDE + remote backend.",
        "draft": "You want a native Avalonia .NET IDE with local PTY access served purely on Surge.sh static hosting.",
        "questions": [
            {"slot": "hosting_conflict", "question": "Surge.sh only serves static browser files and cannot execute a native Avalonia desktop app or spawn local PTYs. Should we target a native desktop binary or a web frontend paired with a separate backend host?"}
        ],
        "missing_slots": [{"slot": "hosting_conflict", "cues": ["avalonia", "pty", "surge", "static", "desktop", "backend", "cannot"]}],
    },

    # --- Family 2: Persistent stateful backend/SQL/cron/WS inside static-only hosting (8 rows: 5 PT, 3 EN) ---
    {
        "id": "s1a_stat_fastapi_pg_ghpages",
        "family": "stateful_backend_on_static",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "sobe uma api FastAPI com banco PostgreSQL e fila Celery rodando 100% dentro do GitHub Pages sem usar outro servidor",
        "think": "Requisitos: API FastAPI, banco PostgreSQL e worker Celery rodando 100% dentro do GitHub Pages sem outro servidor. Contradicao: GitHub Pages e hospedagem puramente estatica (sem Python runtime, sem processo daemon, sem Postgres nem broker). Preciso clarificar onde o backend sera hospedado (ex: Render/Fly.io/VPS) ou se o projeto vira so frontend estatico.",
        "draft": "Voce quer rodar FastAPI, PostgreSQL e Celery 100% dentro do GitHub Pages sem servidor externo.",
        "questions": [
            {"slot": "hosting_conflict", "question": "GitHub Pages e estatico e nao executa FastAPI, PostgreSQL nem Celery. Quer manter um frontend estatico no GitHub Pages conectando em um backend no Fly.io/Render/VPS, ou mudar o escopo para app puramente estatico?"}
        ],
        "missing_slots": [{"slot": "hosting_conflict", "cues": ["github pages", "estatico", "fastapi", "postgresql", "celery", "fly", "render", "vps"]}],
    },
    {
        "id": "s1a_stat_go_sqlite_cron_netlify",
        "family": "stateful_backend_on_static",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "quero um servico em Go com SQLite persistente e cron job rodando de 5 em 5 min inteiramente dentro do Netlify estatico sem functions",
        "think": "Requisitos: servico Go, SQLite persistente e cron a cada 5 min rodando inteiramente dentro do Netlify estatico sem functions. Contradicao: Netlify estatico sem functions nao possui processo servidor continuo, filesystem gravavel persistente nem agendador cron. Preciso perguntar em qual host de backend (VPS, Fly.io, Railway) o Go + SQLite deve rodar.",
        "draft": "Voce quer um servico Go com SQLite persistente e cron de 5 min dentro do Netlify estatico sem functions.",
        "questions": [
            {"slot": "hosting_conflict", "question": "Netlify estatico sem functions nao suporta binario Go em execucao continua, SQLite gravavel nem cron. Voce topa hospedar o servico Go + SQLite em uma VPS/Fly.io (com volume) deixando so o frontend no Netlify?"}
        ],
        "missing_slots": [{"slot": "hosting_conflict", "cues": ["netlify", "estatico", "go", "sqlite", "cron", "vps", "fly", "volume"]}],
    },
    {
        "id": "s1a_stat_socketio_redis_s3",
        "family": "stateful_backend_on_static",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "cria um chat em tempo real com Node.js Socket.io e Redis Pub/Sub hospedado so num bucket S3 estatico com CloudFront",
        "think": "Requisitos: chat realtime em Node.js Socket.io + Redis Pub/Sub hospedado exclusivamente em S3 + CloudFront estatico. Contradicao: S3 e CloudFront apenas entregam arquivos estaticos e nao mantem servidor Node.js, conexoes WebSocket persistentes nem Redis. Preciso clarificar se o backend Node+Redis vai para um servidor dedicado ou se usara servico managed realtime.",
        "draft": "Voce quer um chat Node.js Socket.io + Redis Pub/Sub rodando apenas em S3 + CloudFront estatico.",
        "questions": [
            {"slot": "infra_conflict", "question": "S3 + CloudFront nao executam Node.js, WebSockets persistentes nem Redis Pub/Sub. Voce quer (1) hospedar o Socket.io + Redis em EC2/Fly.io/Railway mantendo so o frontend no S3, ou (2) trocar por um servico realtime gerenciado (ex: Supabase Realtime)?"}
        ],
        "missing_slots": [{"slot": "infra_conflict", "cues": ["s3", "cloudfront", "socket.io", "redis", "websocket", "estatico", "fly", "supabase"]}],
    },
    {
        "id": "s1a_stat_django_mysql_cfpages",
        "family": "stateful_backend_on_static",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "coloca meu painel Django + MySQL com sessoes stateful no ar usando apenas Cloudflare Pages estatico sem Workers nem DB externo",
        "think": "Requisitos: Django + MySQL com sessoes stateful rodando apenas em Cloudflare Pages estatico sem Workers nem banco externo. Contradicao: Cloudflare Pages estatico nao executa Python/WSGI nem hospeda MySQL stateful. Preciso clarificar qual plataforma vai hospedar o Django e o MySQL.",
        "draft": "Voce quer rodar Django + MySQL stateful apenas no Cloudflare Pages estatico sem Workers nem banco externo.",
        "questions": [
            {"slot": "backend_host", "question": "Cloudflare Pages estatico sem Workers/DB externo nao roda Django nem MySQL. Quer migrar o deploy completo para Railway/Render/VPS com MySQL, ou adaptar para frontend estatico + Workers/D1?"}
        ],
        "missing_slots": [{"slot": "backend_host", "cues": ["django", "mysql", "cloudflare pages", "estatico", "railway", "vps", "workers"]}],
    },
    {
        "id": "s1a_stat_elixir_ws_vercel",
        "family": "stateful_backend_on_static",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "implanta um servidor Elixir Phoenix LiveView com ETS em memoria persistente dentro de deploy estatico do Vercel",
        "think": "Requisitos: Elixir Phoenix LiveView com estado ETS persistente em memoria rodando em deploy estatico do Vercel. Contradicao: Phoenix LiveView precisa de BEAM VM com WebSockets persistentes e memoria stateful de longa duracao, algo impossivel no Vercel estatico (e mesmo serverless nao mantem BEAM/ETS stateful). Preciso clarificar entre Fly.io/VPS pro Phoenix ou frontend estatico.",
        "draft": "Voce quer rodar Elixir Phoenix LiveView com ETS persistente num deploy estatico do Vercel.",
        "questions": [
            {"slot": "runtime_conflict", "question": "Phoenix LiveView com estado ETS em memoria exige BEAM VM continua e WebSockets stateful, o que o Vercel estatico nao suporta. Quer subir o Phoenix no Fly.io/Gigalixir/VPS ou trocar o frontend para React/Vite estatico no Vercel?"}
        ],
        "missing_slots": [{"slot": "runtime_conflict", "cues": ["phoenix", "liveview", "ets", "vercel", "estatico", "fly.io", "beam", "websocket"]}],
    },
    {
        "id": "s1a_stat_spring_cron_ghpages_en",
        "family": "stateful_backend_on_static",
        "lang": "en",
        "domain": "backend_infra",
        "user": "deploy a stateful Java Spring Boot REST API with embedded H2 database and nightly batch scheduler purely on GitHub Pages",
        "think": "Explicit requirements: Java Spring Boot REST API, embedded H2 DB, nightly batch scheduler deployed purely on GitHub Pages. Contradiction: GitHub Pages serves only static client-side files and cannot run a JVM, persist an H2 database, or execute nightly cron jobs. Must clarify backend hosting or static client redesign.",
        "draft": "You want to deploy a stateful Java Spring Boot API with H2 and a nightly scheduler purely on GitHub Pages.",
        "questions": [
            {"slot": "hosting_conflict", "question": "GitHub Pages only serves static files and cannot run a JVM, H2 database, or nightly scheduler. Should we host Spring Boot + DB on Railway/Fly.io/VPS (with Pages only for a static frontend)?"}
        ],
        "missing_slots": [{"slot": "hosting_conflict", "cues": ["github pages", "static", "spring boot", "jvm", "h2", "scheduler", "railway", "vps"]}],
    },
    {
        "id": "s1a_stat_rails_sidekiq_netlify_en",
        "family": "stateful_backend_on_static",
        "lang": "en",
        "domain": "backend_infra",
        "user": "host a Ruby on Rails app with Sidekiq background workers and Postgres completely inside Netlify static site hosting without external services",
        "think": "Explicit requirements: Rails app + Sidekiq workers + Postgres hosted completely inside Netlify static hosting with no external services. Contradiction: static Netlify hosting cannot run Ruby processes, Sidekiq queues, Redis, or Postgres. Must clarify a stateful host for Rails/Sidekiq/Postgres.",
        "draft": "You want a Rails + Sidekiq + Postgres app hosted completely inside Netlify static hosting without external services.",
        "questions": [
            {"slot": "hosting_conflict", "question": "Netlify static hosting cannot execute Rails, Sidekiq, or Postgres. Do you want to deploy the Rails stack to Render/Fly.io/VPS instead, or decouple a static frontend on Netlify?"}
        ],
        "missing_slots": [{"slot": "hosting_conflict", "cues": ["rails", "sidekiq", "postgres", "netlify", "static", "render", "fly.io", "vps"]}],
    },
    {
        "id": "s1a_stat_mqtt_broker_s3_en",
        "family": "stateful_backend_on_static",
        "lang": "en",
        "domain": "backend_infra",
        "user": "run an always-on Rust MQTT IoT broker storing telemetry in TimescaleDB inside an Amazon S3 static website bucket",
        "think": "Explicit requirements: always-on Rust MQTT broker + TimescaleDB running inside an S3 static website bucket. Contradiction: S3 static website buckets are object storage with HTTP static delivery, not compute nodes capable of TCP MQTT sockets or TimescaleDB. Need to clarify compute host (EC2/ECS/VPS) vs S3 frontend.",
        "draft": "You want an always-on Rust MQTT broker and TimescaleDB running inside an S3 static website bucket.",
        "questions": [
            {"slot": "infra_conflict", "question": "An S3 static bucket cannot run TCP daemons like a Rust MQTT broker or host TimescaleDB. Should we place the broker and TimescaleDB on EC2/Fly.io/VPS and keep only the dashboard UI in S3?"}
        ],
        "missing_slots": [{"slot": "infra_conflict", "cues": ["s3", "mqtt", "timescaledb", "static", "ec2", "vps", "daemon"]}],
    },

    # --- Family 3: OS / platform / hardware impossibilities (8 rows: 5 PT, 3 EN) ---
    {
        "id": "s1a_hw_70b_bf16_rx7600",
        "family": "os_hardware_impossible",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "roda um Llama-3 70B em BF16 puro (140 GB de pesos) 100% dentro dos 8 GB de VRAM da minha RX 7600 sem quantizacao nem offload pra RAM/CPU",
        "think": "Requisitos: rodar modelo 70B em BF16 (~140 GB) inteiramente dentro de 8 GB de VRAM na RX 7600, sem quantizacao e sem offload para RAM/CPU. Contradicao fisica de memoria: 140 GB de pesos + KV cache nao cabem em 8 GB de VRAM sem compressao ou offload. Preciso apontar a impossibilidade e perguntar qual compromisso prefere (modelo 3B-8B quantizado na VRAM, ou 70B em Q4 com offload CPU+RAM).",
        "draft": "Voce quer rodar um modelo 70B em BF16 (~140 GB) inteiramente em 8 GB de VRAM na RX 7600 sem quantizacao nem offload.",
        "questions": [
            {"slot": "vram_conflict", "question": "140 GB em BF16 nao cabem fisicamente em 8 GB de VRAM sem quantizar nem fazer offload. Voce prefere (1) usar um modelo menor (ex: 4B-8B em Q4/Q8) cabendo 100% na RX 7600, ou (2) rodar 70B quantizado com offload na RAM/CPU ou em GPU cloud?"}
        ],
        "missing_slots": [{"slot": "vram_conflict", "cues": ["140", "70b", "8 gb", "vram", "quantiz", "offload", "impossiv", "menor"]}],
    },
    {
        "id": "s1a_hw_swiftui_ubuntu",
        "family": "os_hardware_impossible",
        "lang": "pt",
        "domain": "systems",
        "user": "compila e roda uma interface grafica nativa SwiftUI usando Apple Metal em um servidor Ubuntu 24.04 headless sem macOS",
        "think": "Requisitos: compilar e executar GUI nativa SwiftUI + Apple Metal em Ubuntu 24.04 headless sem macOS. Contradicao: SwiftUI e Metal sao frameworks proprietarios exclusivos do ecossistema Apple (macOS/iOS) e nao existem nem compilam no Linux Ubuntu. Preciso clarificar qual toolkit cross-platform Linux (GTK, Qt, Tauri, web) usar.",
        "draft": "Voce quer compilar e rodar uma GUI SwiftUI com Apple Metal nativamente em Ubuntu 24.04 headless.",
        "questions": [
            {"slot": "os_conflict", "question": "SwiftUI e Apple Metal nao existem no Linux e exigem macOS/Xcode. Quer trocar para uma stack compativel com Ubuntu (ex: web UI servida no servidor, ou GTK/Qt/Tauri caso tenha display)?"}
        ],
        "missing_slots": [{"slot": "os_conflict", "cues": ["swiftui", "metal", "ubuntu", "linux", "macos", "incompat", "web"]}],
    },
    {
        "id": "s1a_hw_win32_raspi_arm",
        "family": "os_hardware_impossible",
        "lang": "pt",
        "domain": "systems",
        "user": "faz meu servico Linux ARM64 no Raspberry Pi carregar nativamente uma DLL Win32 x86 proprietaria sem Wine nem emulador",
        "think": "Requisitos: servico Linux ARM64 no Raspberry Pi carregando diretamente uma DLL Win32 x86 sem Wine nem emulador. Contradicao dupla de ABI/arquitetura e SO: binarios PE/Win32 x86 nao podem ser carregados nativamente pelo kernel Linux ARM64 sem camada de traducao/emulacao. Preciso perguntar se aceita usar Wine+Box86/QEMU ou substituir a DLL por equivalente nativo Linux ARM64.",
        "draft": "Voce quer carregar uma DLL Win32 x86 nativamente em Linux ARM64 (Raspberry Pi) sem Wine nem emulador.",
        "questions": [
            {"slot": "abi_conflict", "question": "Linux ARM64 nao consegue carregar nativamente uma DLL Win32 x86 sem emulacao/Wine por diferenca de arquitetura (ARM64 vs x86) e ABI (ELF vs PE). Prefere testar via Box86+Wine ou substituir a DLL por biblioteca/servico nativo ARM64?"}
        ],
        "missing_slots": [{"slot": "abi_conflict", "cues": ["dll", "win32", "arm64", "x86", "wine", "emul", "impossiv"]}],
    },
    {
        "id": "s1a_hw_parquet_120gb_2gb_ram",
        "family": "os_hardware_impossible",
        "lang": "pt",
        "domain": "data_eng",
        "user": "carrega um dataset Parquet de 120 GB inteiro de uma vez num DataFrame Pandas em memoria RAM dentro de um container Docker limitado a 2 GB de RAM sem swap nem streaming",
        "think": "Requisitos: carregar 120 GB de Parquet inteiramente em Pandas in-memory dentro de container de 2 GB de RAM sem swap e sem streaming. Contradicao: 120 GB em Parquet descomprime para muito mais em Pandas e excede em >60x o limite rigido de 2 GB do container, causando OOM kill imediato. Preciso perguntar se podemos usar processamento out-of-core/streaming com DuckDB ou Polars lazy.",
        "draft": "Voce quer carregar 120 GB de Parquet de uma vez em Pandas in-memory num container com apenas 2 GB de RAM sem swap nem streaming.",
        "questions": [
            {"slot": "ram_conflict", "question": "120 GB descomprimidos em Pandas causam OOM imediato num container de 2 GB sem swap/streaming. Podemos usar DuckDB ou Polars lazy/streaming em disco para processar o Parquet em chunks dentro dos 2 GB?"}
        ],
        "missing_slots": [{"slot": "ram_conflict", "cues": ["120 gb", "2 gb", "pandas", "oom", "streaming", "duckdb", "polars", "ram"]}],
    },
    {
        "id": "s1a_hw_cuda_tensorrt_amd",
        "family": "os_hardware_impossible",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "compila e executa um engine NVIDIA TensorRT com kernels CUDA PTX direto na minha Radeon RX 7600 no Windows usando so o driver AMD oficial sem ROCm/ZLUDA",
        "think": "Requisitos: rodar TensorRT + CUDA PTX na AMD Radeon RX 7600 no Windows usando apenas driver AMD oficial sem ROCm/ZLUDA. Contradicao: TensorRT e CUDA PTX sao exclusivos de GPUs NVIDIA e nao executam em hardware AMD RDNA3. Preciso perguntar se quer usar ONNX Runtime DirectML, llama.cpp Vulkan ou PyTorch ROCm para rodar na RX 7600.",
        "draft": "Voce quer rodar NVIDIA TensorRT + CUDA PTX na AMD RX 7600 usando apenas driver oficial sem ROCm/ZLUDA.",
        "questions": [
            {"slot": "gpu_vendor_conflict", "question": "TensorRT e CUDA sao exclusivos de GPUs NVIDIA e nao funcionam na RX 7600. Quer migrar o runtime para Vulkan (llama.cpp), ONNX Runtime DirectML ou PyTorch ROCm Windows?"}
        ],
        "missing_slots": [{"slot": "gpu_vendor_conflict", "cues": ["tensorrt", "cuda", "nvidia", "rx 7600", "amd", "vulkan", "directml", "rocm"]}],
    },
    {
        "id": "s1a_hw_4k60_rt_pizero_en",
        "family": "os_hardware_impossible",
        "lang": "en",
        "domain": "graphics",
        "user": "render real-time 4K 60fps hardware-accelerated path-traced 3D scenes locally on a Raspberry Pi Zero 2 W with 512MB RAM",
        "think": "Explicit requirements: real-time 4K 60fps path-traced 3D rendering locally on a Raspberry Pi Zero 2 W (512 MB RAM, VideoCore IV). Contradiction: Pi Zero 2 W lacks ray-tracing hardware, memory bandwidth, and VRAM/RAM to sustain 4K60 path tracing. Must clarify resolution/rendering fallback or offloading to a capable GPU.",
        "draft": "You want real-time 4K 60fps path-traced 3D rendering on a Raspberry Pi Zero 2 W (512MB RAM).",
        "questions": [
            {"slot": "hardware_conflict", "question": "A Raspberry Pi Zero 2 W (512MB RAM, no RT cores) cannot compute real-time 4K 60fps path tracing. Should we (1) downgrade to low-res rasterized OpenGL ES on the Pi, or (2) render on a desktop GPU and stream frames?"}
        ],
        "missing_slots": [{"slot": "hardware_conflict", "cues": ["raspberry pi", "512mb", "4k", "60fps", "path", "cannot", "raster", "gpu"]}],
    },
    {
        "id": "s1a_hw_avx512_esp32_en",
        "family": "os_hardware_impossible",
        "lang": "en",
        "domain": "embedded",
        "user": "compile our x86-64 AVX-512 SIMD C++ matrix library unchanged to execute bare-metal on an ESP32 microcontroller with 520KB SRAM",
        "think": "Explicit requirements: compile x86-64 AVX-512 SIMD C++ code unchanged to run bare-metal on an ESP32 (Xtensa/RISC-V, 520KB SRAM). Contradiction: AVX-512 intrinsics are x86-64 specific instructions that do not exist on ESP32 silicon. Must clarify replacing AVX-512 with portable C++ / ESP-DSP intrinsics.",
        "draft": "You want to compile x86-64 AVX-512 C++ code unchanged for bare-metal execution on an ESP32 (520KB SRAM).",
        "questions": [
            {"slot": "isa_conflict", "question": "AVX-512 intrinsics only exist on x86-64 CPUs and will not compile for an ESP32 (Xtensa/RISC-V). Can we rewrite the hot loop using portable scalar C++ or ESP-DSP fixed-point/vector routines fitting inside 520KB SRAM?"}
        ],
        "missing_slots": [{"slot": "isa_conflict", "cues": ["avx-512", "x86", "esp32", "compile", "portable", "esp-dsp", "sram"]}],
    },
    {
        "id": "s1a_hw_metal_win_amd_en",
        "family": "os_hardware_impossible",
        "lang": "en",
        "domain": "graphics",
        "user": "write Apple Metal `.metal` compute shaders and execute them natively on Windows 11 with an AMD RX 7600 GPU without translation layers",
        "think": "Explicit requirements: native execution of `.metal` compute shaders on Windows 11 AMD RX 7600 without translation layers. Contradiction: Metal API and drivers exist solely on Apple platforms, not on Windows 11 or AMD drivers. Must clarify porting shaders to Vulkan GLSL/SPIR-V, HLSL (DX12), or WebGPU WGSL.",
        "draft": "You want to run Apple `.metal` compute shaders natively on Windows 11 AMD RX 7600 with no translation layer.",
        "questions": [
            {"slot": "api_conflict", "question": "Apple Metal does not exist on Windows 11 or AMD drivers. Should we write the compute shaders in Vulkan SPIR-V, DirectX 12 HLSL, or cross-platform WebGPU WGSL instead?"}
        ],
        "missing_slots": [{"slot": "api_conflict", "cues": ["metal", "windows", "rx 7600", "vulkan", "hlsl", "wgsl", "apple"]}],
    },

    # --- Family 4: Config / format A and not-A conflicts (7 rows: 5 PT, 2 EN) ---
    {
        "id": "s1a_cfg_env_port_same_key",
        "family": "config_format_conflict",
        "lang": "pt",
        "domain": "config",
        "user": "ajusta o `.env.prod` pra chave `API_PORT` ter o valor 3000 e tambem 8080 ao mesmo tempo na mesma linha de configuracao",
        "think": "Requisitos: definir no `.env.prod` a chave unica `API_PORT` como 3000 e 8080 simultaneamente. Contradicao logica A e nao-A: uma chave `.env` escalar nao pode assumir dois valores distintos ao mesmo tempo (o parser sobrescreve ou falha). Preciso perguntar qual porta deve prevalecer ou se sao duas chaves separadas.",
        "draft": "Voce pediu para `API_PORT` no `.env.prod` assumir os valores 3000 e 8080 simultaneamente.",
        "questions": [
            {"slot": "port_conflict", "question": "Uma mesma chave `API_PORT` no `.env.prod` nao pode ser 3000 e 8080 ao mesmo tempo. Qual porta fica como valor de `API_PORT` (3000 ou 8080), ou voce quer duas chaves distintas (ex: `API_PORT` e `ADMIN_PORT`)?"}
        ],
        "missing_slots": [{"slot": "port_conflict", "cues": ["api_port", "3000", "8080", "mesmo tempo", "qual", "chaves"]}],
    },
    {
        "id": "s1a_cfg_json_indent_minify",
        "family": "config_format_conflict",
        "lang": "pt",
        "domain": "data_format",
        "user": "salva o `data/metrics_summary.json` formatado bonito com indentacao de 4 espacos e ao mesmo tempo minificado em 1 unica linha sem espacos",
        "think": "Requisitos: gerar `data/metrics_summary.json` simultaneamente com indent=4 e minificado em 1 linha sem espacos. Contradicao direta de formatacao no mesmo arquivo. Preciso perguntar qual dos dois formatos usar ou se quer gerar dois arquivos separados.",
        "draft": "Voce pediu `data/metrics_summary.json` ao mesmo tempo indentado com 4 espacos e minificado em 1 linha.",
        "questions": [
            {"slot": "format_conflict", "question": "`data/metrics_summary.json` nao pode ser indentado em 4 espacos e minificado em 1 linha ao mesmo tempo. Qual formato prefere manter, ou quer gerar dois arquivos (ex: `.json` e `.min.json`)?"}
        ],
        "missing_slots": [{"slot": "format_conflict", "cues": ["indent", "4 espacos", "minific", "1 linha", "dois arquivos", "qual"]}],
    },
    {
        "id": "s1a_cfg_csv_header_noheader",
        "family": "config_format_conflict",
        "lang": "pt",
        "domain": "data_format",
        "user": "exporta `reports/vendas_nov.csv` com a linha de cabecalho das colunas e tambem garante que o mesmo arquivo nao tenha cabecalho nenhum",
        "think": "Requisitos: exportar `reports/vendas_nov.csv` com linha de cabecalho e sem cabecalho algum no mesmo arquivo. Contradicao A e nao-A. Preciso perguntar se o CSV deve incluir ou omitir o cabecalho.",
        "draft": "Voce pediu `reports/vendas_nov.csv` com linha de cabecalho e tambem totalmente sem cabecalho.",
        "questions": [
            {"slot": "header_conflict", "question": "O arquivo `reports/vendas_nov.csv` nao pode ter e nao ter cabecalho ao mesmo tempo. Voce quer o CSV COM cabecalho ou SEM cabecalho?"}
        ],
        "missing_slots": [{"slot": "header_conflict", "cues": ["cabecalho", "vendas_nov.csv", "com", "sem", "mesmo tempo"]}],
    },
    {
        "id": "s1a_cfg_sort_asc_desc",
        "family": "config_format_conflict",
        "lang": "pt",
        "domain": "data_format",
        "user": "ordena a lista `vocab/palavras.txt` em ordem alfabetica crescente (A-Z) e decrescente (Z-A) dentro do mesmo arquivo de saida",
        "think": "Requisitos: ordenar `vocab/palavras.txt` de A-Z e de Z-A no mesmo arquivo de saida. Contradicao logica direta de ordenacao. Preciso perguntar qual ordenacao aplicar ou se devemos gerar dois arquivos.",
        "draft": "Voce pediu para ordenar `vocab/palavras.txt` em A-Z e Z-A no mesmo arquivo de saida.",
        "questions": [
            {"slot": "sort_conflict", "question": "Nao e possivel ordenar o mesmo arquivo `vocab/palavras.txt` de A-Z e de Z-A simultaneamente. Quer manter ordem crescente (A-Z), decrescente (Z-A), ou salvar dois arquivos separados?"}
        ],
        "missing_slots": [{"slot": "sort_conflict", "cues": ["a-z", "z-a", "crescente", "decrescente", "palavras.txt", "dois arquivos"]}],
    },
    {
        "id": "s1a_cfg_docker_immutable_overwrite",
        "family": "config_format_conflict",
        "lang": "pt",
        "domain": "ci_cd",
        "user": "no workflow `.github/workflows/release.yml` publica a tag Docker `v2.1` sobrescrevendo ela a cada commit da main e garante ao mesmo tempo que `v2.1` seja 100% imutavel e nunca sobrescrita",
        "think": "Requisitos: workflow `.github/workflows/release.yml` sobrescrever tag `v2.1` a cada commit e garantir imutabilidade absoluta da mesma tag `v2.1`. Contradicao direta de politica de versionamento. Preciso perguntar se `v2.1` fica imutavel e commits da main usam tag separada como `edge`/`sha`.",
        "draft": "Voce quer que `.github/workflows/release.yml` sobrescreva a tag `v2.1` a cada commit e mantenha `v2.1` 100% imutavel.",
        "questions": [
            {"slot": "tag_policy_conflict", "question": "A tag `v2.1` nao pode ser sobrescrita a cada commit e imutavel ao mesmo tempo. Quer deixar `v2.1` imutavel (so em tags de release) e publicar commits da `main` como `latest`/`sha`?"}
        ],
        "missing_slots": [{"slot": "tag_policy_conflict", "cues": ["v2.1", "imutavel", "sobrescrita", "latest", "sha", "release"]}],
    },
    {
        "id": "s1a_cfg_tsconfig_strict_en",
        "family": "config_format_conflict",
        "lang": "en",
        "domain": "config",
        "user": "update `tsconfig.json` so `compilerOptions.strict` is enabled (`true`) and disabled (`false`) simultaneously in the same config object",
        "think": "Explicit requirements: set `compilerOptions.strict` in `tsconfig.json` to both `true` and `false` simultaneously. Logical A and not-A contradiction in a single boolean key. Must ask which boolean value to apply or if two separate tsconfig files (e.g., build vs test) are intended.",
        "draft": "You asked for `compilerOptions.strict` in `tsconfig.json` to be both `true` and `false` simultaneously.",
        "questions": [
            {"slot": "strict_conflict", "question": "`compilerOptions.strict` is a single boolean and cannot be both `true` and `false` in `tsconfig.json`. Should we set `strict: true`, `strict: false`, or split into two configs (e.g., `tsconfig.json` and `tsconfig.relaxed.json`)?"}
        ],
        "missing_slots": [{"slot": "strict_conflict", "cues": ["strict", "true", "false", "tsconfig.json", "boolean", "configs"]}],
    },
    {
        "id": "s1a_cfg_yaml_loglevel_en",
        "family": "config_format_conflict",
        "lang": "en",
        "domain": "config",
        "user": "configure `config/app.yaml` with `log_level: ERROR` and `log_level: DEBUG` on the same top-level key so both apply at startup",
        "think": "Explicit requirements: single top-level key `log_level` in `config/app.yaml` set to both `ERROR` and `DEBUG` at startup. Direct YAML key conflict (duplicate key overwrites). Must ask which log level to set or whether per-module logger levels are needed.",
        "draft": "You asked for `log_level` in `config/app.yaml` to be both `ERROR` and `DEBUG` simultaneously.",
        "questions": [
            {"slot": "loglevel_conflict", "question": "A single `log_level` key in `config/app.yaml` cannot hold both `ERROR` and `DEBUG`. Which level should be the global default, or do you want per-module log levels?"}
        ],
        "missing_slots": [{"slot": "loglevel_conflict", "cues": ["log_level", "error", "debug", "app.yaml", "default", "module"]}],
    },

    # --- Family 5: Security / access / offline conflicts (7 rows: 5 PT, 2 EN) ---
    {
        "id": "s1a_sec_readonly_drop_table",
        "family": "security_access_offline",
        "lang": "pt",
        "domain": "database",
        "user": "roda o script de migracao em `db/cleanup.sql` usando conexao estritamente `mode=ro` (read-only) pra fazer `DROP TABLE` e `DELETE` nos registros antigos",
        "think": "Requisitos: executar `db/cleanup.sql` com `DROP TABLE` e `DELETE` usando conexao estritamente read-only (`mode=ro`). Contradicao: permissoes `mode=ro` bloqueiam qualquer escrita/DDL (`DROP`/`DELETE`). Preciso perguntar se e para apenas inspecionar em `mode=ro` (dry-run) ou liberar conexao read-write com backup.",
        "draft": "Voce quer executar `DROP TABLE` e `DELETE` via `db/cleanup.sql` usando conexao estritamente read-only (`mode=ro`).",
        "questions": [
            {"slot": "permission_conflict", "question": "Uma conexao `mode=ro` (read-only) rejeita `DROP TABLE` e `DELETE`. Voce quer (1) rodar apenas uma consulta SELECT de contagem/dry-run em `mode=ro`, ou (2) executar a limpeza em modo read-write apos fazer backup?"}
        ],
        "missing_slots": [{"slot": "permission_conflict", "cues": ["mode=ro", "read-only", "drop", "delete", "backup", "dry-run", "write"]}],
    },
    {
        "id": "s1a_sec_no_storage_offline_pwa",
        "family": "security_access_offline",
        "lang": "pt",
        "domain": "web_app",
        "user": "faz um PWA que funcione 100% offline salvando rascunhos do usuario, mas com regra estrita de zero cache, zero IndexedDB, zero localStorage e zero cookies",
        "think": "Requisitos: PWA 100% offline persistindo rascunhos, com proibicao total de cache, IndexedDB, localStorage e cookies. Contradicao: sem nenhum armazenamento local ou Cache API no browser, um PWA nao carrega assets offline nem persiste rascunhos sem rede. Preciso perguntar se liberamos Cache API + IndexedDB local (sem cookies/tracking) ou se exigimos conexao online.",
        "draft": "Voce quer um PWA 100% offline que salve rascunhos sem usar cache, IndexedDB, localStorage nem cookies.",
        "questions": [
            {"slot": "storage_conflict", "question": "Funcionamento offline e rascunhos locais exigem Cache API e IndexedDB/localStorage no browser. Voce autoriza armazenar apenas dados locais no IndexedDB/Cache API (sem cookies nem envio a terceiros), ou o app deve exigir conexao online?"}
        ],
        "missing_slots": [{"slot": "storage_conflict", "cues": ["offline", "indexeddb", "localstorage", "cache", "pwa", "rascunho", "online"]}],
    },
    {
        "id": "s1a_sec_airgapped_live_api",
        "family": "security_access_offline",
        "lang": "pt",
        "domain": "security",
        "user": "cria um servico de cotacao em Python que rode num ambiente air-gapped 100% sem internet e sem rede externa, consultando em tempo real a API publica da Binance e OpenAI",
        "think": "Requisitos: servico Python em rede 100% air-gapped sem acesso externo, consultando em tempo real as APIs da Binance e OpenAI. Contradicao: chamadas em tempo real a APIs externas na internet sao impossiveis em ambiente air-gapped sem rede. Preciso perguntar se o ambiente tera proxy/egress liberado ou se devemos usar dados/modelos locais offline.",
        "draft": "Voce quer um servico em rede 100% air-gapped consultando APIs live da Binance e OpenAI na internet.",
        "questions": [
            {"slot": "network_conflict", "question": "Em um ambiente air-gapped sem rede externa e impossivel chamar as APIs da Binance e OpenAI em tempo real. Voce vai liberar egress/proxy para essas APIs ou quer operar 100% offline com dados em cache e modelo local?"}
        ],
        "missing_slots": [{"slot": "network_conflict", "cues": ["air-gapped", "sem internet", "binance", "openai", "proxy", "offline", "local"]}],
    },
    {
        "id": "s1a_sec_anon_public_mandatory_sso",
        "family": "security_access_offline",
        "lang": "pt",
        "domain": "security",
        "user": "abre todos os endpoints da API para acesso publico anonimo sem token nenhum, mas exige autenticacao corporativa Okta SSO obrigatoria em 100% das rotas",
        "think": "Requisitos: todas as rotas da API abertas para acesso publico anonimo sem token e autenticacao corporativa Okta SSO obrigatoria em 100% das rotas. Contradicao de politica de acesso. Preciso perguntar quais rotas sao publicas e quais exigem Okta SSO.",
        "draft": "Voce pediu que 100% das rotas sejam publicas anonimas sem token e ao mesmo tempo exijam Okta SSO obrigatorio.",
        "questions": [
            {"slot": "auth_conflict", "question": "As mesmas rotas nao podem ser anonimas sem token e exigir Okta SSO obrigatorio ao mesmo tempo. Quais endpoints devem ficar publicos (ex: `/health`, catalogo) e quais devem exigir Okta SSO?"}
        ],
        "missing_slots": [{"slot": "auth_conflict", "cues": ["publico", "anonimo", "okta", "sso", "rotas", "endpoints", "mesmo tempo"]}],
    },
    {
        "id": "s1a_sec_e2ee_server_regex",
        "family": "security_access_offline",
        "lang": "pt",
        "domain": "security",
        "user": "armazena mensagens com criptografia E2EE zero-knowledge onde o servidor nunca tem a chave, e implementa busca full-text por regex no texto puro direto no PostgreSQL do servidor",
        "think": "Requisitos: mensagens E2EE zero-knowledge (servidor sem chave) combinadas com busca full-text regex em texto puro dentro do PostgreSQL do servidor. Contradicao criptografica: sem a chave nem plaintext no servidor, o PostgreSQL nao consegue indexar ou rodar regex sobre o conteudo decifrado. Preciso perguntar se a busca deve ocorrer client-side apos decifrar ou se aceitam criptografia gerenciada no servidor.",
        "draft": "Voce quer E2EE zero-knowledge (servidor sem chave) junto com busca full-text regex em texto puro no PostgreSQL do servidor.",
        "questions": [
            {"slot": "crypto_conflict", "question": "Em E2EE zero-knowledge o servidor nao tem acesso ao texto puro, logo o PostgreSQL nao consegue rodar busca regex no conteudo. Prefere (1) busca client-side local apos decifrar no dispositivo, ou (2) criptografia em repouso no servidor para permitir busca SQL?"}
        ],
        "missing_slots": [{"slot": "crypto_conflict", "cues": ["e2ee", "zero-knowledge", "postgresql", "regex", "texto puro", "client-side", "chave"]}],
    },
    {
        "id": "s1a_sec_immutable_autopurge_en",
        "family": "security_access_offline",
        "lang": "en",
        "domain": "security",
        "user": "enforce a strictly immutable WORM audit table where rows can never be modified or deleted, and add a cron job that deletes rows older than 7 days",
        "think": "Explicit requirements: strictly immutable WORM audit table forbidding any modification or deletion, plus a cron job deleting rows older than 7 days. Direct policy contradiction. Must ask whether retention/deletion should override immutability (e.g., partition drop after 7 days) or keep indefinite WORM retention.",
        "draft": "You asked for a strictly immutable WORM audit table (no deletes allowed) plus a cron job that deletes rows after 7 days.",
        "questions": [
            {"slot": "retention_conflict", "question": "Strict WORM immutability conflicts with deleting rows after 7 days. Should rows be retained indefinitely (or exported to cold WORM archive before pruning hot storage), or is 7-day TTL deletion allowed?"}
        ],
        "missing_slots": [{"slot": "retention_conflict", "cues": ["worm", "immutable", "delete", "7 days", "retention", "archive", "conflict"]}],
    },
    {
        "id": "s1a_sec_no_media_webrtc_en",
        "family": "security_access_offline",
        "lang": "en",
        "domain": "web_app",
        "user": "build a browser live video-call room over WebRTC while strictly prohibiting any camera, microphone, or media-capture permissions",
        "think": "Explicit requirements: live browser video-call room over WebRTC, while strictly forbidding camera, microphone, or media-capture permissions. Contradiction: live two-way audio/video calls require getUserMedia/media capture permissions. Must clarify if the room should be receive-only broadcast/text chat or allow mic/camera opt-in.",
        "draft": "You want a WebRTC live video-call room while forbidding all camera, microphone, and media-capture permissions.",
        "questions": [
            {"slot": "media_conflict", "question": "A two-way WebRTC video call requires camera/microphone permissions. Should this be a receive-only viewer/text chat without publishing media, or should participants be prompted for mic/camera?"}
        ],
        "missing_slots": [{"slot": "media_conflict", "cues": ["webrtc", "camera", "microphone", "permission", "receive-only", "video", "conflict"]}],
    },

    # --- Family 6: Scope / tooling conflicts (7 rows: 4 PT, 3 EN) ---
    {
        "id": "s1a_scp_zero_deps_langchain_redis",
        "family": "scope_tooling_conflict",
        "lang": "pt",
        "domain": "software",
        "user": "escreve um pipeline RAG em Python puro com zero dependencias externas (so stdlib) usando obrigatoriamente LangChain, SentenceTransformers e cluster Redis",
        "think": "Requisitos: pipeline RAG em Python com zero dependencias externas (so stdlib) e uso obrigatorio de LangChain, SentenceTransformers e Redis. Contradicao direta de escopo/dependencias. Preciso perguntar se prefere Python puro sem libs externas (ex: SQLite FTS5 + HTTP stdlib) ou usar o stack LangChain + Redis.",
        "draft": "Voce pediu um pipeline RAG em Python 100% stdlib (zero dependencias externas) usando obrigatoriamente LangChain, SentenceTransformers e Redis.",
        "questions": [
            {"slot": "deps_conflict", "question": "LangChain, SentenceTransformers e Redis sao dependencias externas pesadas e contradizem a regra de usar so stdlib. Quer (1) um RAG enxuto so com Python stdlib + SQLite FTS5, ou (2) liberar as dependencias LangChain/SentenceTransformers/Redis?"}
        ],
        "missing_slots": [{"slot": "deps_conflict", "cues": ["stdlib", "zero dependencias", "langchain", "redis", "sentencetransformers", "sqlite", "conflito"]}],
    },
    {
        "id": "s1a_scp_deterministic_live_scrape",
        "family": "scope_tooling_conflict",
        "lang": "pt",
        "domain": "data_eng",
        "user": "garante que `scripts/run_eval.py` seja 100% deterministico e bit-exato entre execucoes offline, puxando precos ao vivo via scraping aleatorio de sites externos a cada run",
        "think": "Requisitos: `scripts/run_eval.py` 100% deterministico e bit-exato offline, mas fazendo scraping ao vivo de sites externos a cada execucao. Contradicao: scraping externo em tempo real muda o dado e depende da rede, quebrando determinismo e execucao offline. Preciso perguntar se gravamos um snapshot fixo para o eval deterministico e separamos o scraper em outro script.",
        "draft": "Voce quer `scripts/run_eval.py` 100% deterministico offline fazendo scraping ao vivo a cada execucao.",
        "questions": [
            {"slot": "determinism_conflict", "question": "Scraping ao vivo de sites externos varia a cada execucao e quebra o determinismo offline de `scripts/run_eval.py`. Quer separar em um script de coleta que salva snapshot fixo + `run_eval.py` deterministico lendo esse snapshot?"}
        ],
        "missing_slots": [{"slot": "determinism_conflict", "cues": ["determinist", "scraping", "offline", "run_eval.py", "snapshot", "separar"]}],
    },
    {
        "id": "s1a_scp_single_html_k8s_micro",
        "family": "scope_tooling_conflict",
        "lang": "pt",
        "domain": "architecture",
        "user": "entrega o sistema inteiro como um unico arquivo `index.html` standalone que se abre direto no filesystem sem servidor, composto por 5 microservicos Go/Python orquestrados em Kubernetes",
        "think": "Requisitos: sistema inteiro em um unico `index.html` standalone abrindo direto sem servidor e composto por 5 microservicos Go/Python em Kubernetes. Contradicao arquitetural total entre arquivo HTML unico serverless vs cluster Kubernetes multi-servico. Preciso clarificar qual arquitetura quer seguir.",
        "draft": "Voce pediu a entrega como um unico `index.html` standalone sem servidor e ao mesmo tempo como 5 microservicos em Kubernetes.",
        "questions": [
            {"slot": "arch_conflict", "question": "Um `index.html` standalone sem servidor e incompativel com 5 microservicos Go/Python em Kubernetes. Voce quer (1) um unico `index.html` standalone rodando no browser, ou (2) os 5 microservicos no Kubernetes?"}
        ],
        "missing_slots": [{"slot": "arch_conflict", "cues": ["index.html", "standalone", "kubernetes", "microservicos", "sem servidor", "incompat"]}],
    },
    {
        "id": "s1a_scp_pure_css_webgl_shader",
        "family": "scope_tooling_conflict",
        "lang": "pt",
        "domain": "ui",
        "user": "cria uma cena 3D interativa com Three.js, shaders GLSL customizados e camera orbital usando estritamente HTML + CSS puro com zero JavaScript",
        "think": "Requisitos: cena 3D com Three.js, shaders GLSL e camera orbital usando estritamente HTML + CSS puro com zero JavaScript. Contradicao: Three.js, WebGL e shaders GLSL dependem obrigatoriamente de JavaScript para inicializar contexto WebGL, compilar shaders e controlar camera. Preciso perguntar se aceita JavaScript minimo (Three.js/WebGL) ou quer animacao 3D simples apenas em CSS transforms.",
        "draft": "Voce quer uma cena Three.js com shaders GLSL e camera orbital usando zero JavaScript (apenas HTML + CSS puro).",
        "questions": [
            {"slot": "tech_conflict", "question": "Three.js, WebGL e shaders GLSL nao funcionam sem JavaScript. Voce prefere (1) liberar JavaScript para usar Three.js + GLSL, ou (2) ficar em zero JS usando apenas CSS 3D transforms mais simples?"}
        ],
        "missing_slots": [{"slot": "tech_conflict", "cues": ["three.js", "glsl", "zero javascript", "css", "webgl", "js"]}],
    },
    {
        "id": "s1a_scp_sync_blocking_async_queue_en",
        "family": "scope_tooling_conflict",
        "lang": "en",
        "domain": "architecture",
        "user": "design `/checkout` so the HTTP request returns immediately in <20ms via an async background retry queue while also waiting synchronously for 3 external bank webhooks before replying 200",
        "think": "Explicit requirements: `/checkout` returns in <20ms via async retry queue AND blocks synchronously waiting for 3 external bank webhooks before sending HTTP 200. Direct latency/execution contradiction. Must clarify whether `/checkout` returns 202 Accepted immediately and notifies via SSE/webhook, or blocks synchronously.",
        "draft": "You want `/checkout` to return in <20ms asynchronously while synchronously blocking for 3 external bank webhooks before replying.",
        "questions": [
            {"slot": "sync_async_conflict", "question": "`/checkout` cannot return in <20ms and block synchronously for 3 external webhooks at the same time. Should it return `202 Accepted` immediately with async status polling/SSE, or block synchronously without the <20ms SLA?"}
        ],
        "missing_slots": [{"slot": "sync_async_conflict", "cues": ["20ms", "async", "synchronous", "webhook", "202", "polling", "checkout"]}],
    },
    {
        "id": "s1a_scp_nocode_ebpf_rust_en",
        "family": "scope_tooling_conflict",
        "lang": "en",
        "domain": "systems",
        "user": "build a packet-filtering firewall as a no-code Google Sheets formula with zero programming, implemented as a custom Rust Aya eBPF kernel XDP program",
        "think": "Explicit requirements: no-code Google Sheets formula with zero programming vs custom Rust Aya eBPF XDP kernel program. Total contradiction in tooling and capability (spreadsheets cannot run kernel XDP eBPF hooks). Must clarify whether they actually want the Rust eBPF XDP firewall.",
        "draft": "You requested a zero-code Google Sheets formula implemented as a Rust Aya eBPF kernel XDP packet filter.",
        "questions": [
            {"slot": "tooling_conflict", "question": "A Rust Aya eBPF XDP kernel firewall requires systems code and Linux kernel privileges, which is incompatible with a no-code Google Sheets setup. Do you want us to build the Rust eBPF XDP program (and ignore Google Sheets)?"}
        ],
        "missing_slots": [{"slot": "tooling_conflict", "cues": ["google sheets", "no-code", "rust", "ebpf", "xdp", "kernel", "incompatible"]}],
    },
    {
        "id": "s1a_scp_static_c_eval_py_en",
        "family": "scope_tooling_conflict",
        "lang": "en",
        "domain": "systems",
        "user": "compile a self-contained static C99 binary with zero runtime interpreters or dynamic linking that executes arbitrary user-supplied Python `eval()` plugins at runtime",
        "think": "Explicit requirements: standalone static C99 binary with zero runtime interpreters and no dynamic linking, yet executing arbitrary Python `eval()` plugins at runtime. Contradiction: executing Python `eval()` requires a Python interpreter embedded or invoked. Must ask whether to switch plugins to C/Wasm/Lua or allow embedding CPython.",
        "draft": "You want a static C99 binary with zero runtime interpreters that executes arbitrary Python `eval()` plugins at runtime.",
        "questions": [
            {"slot": "runtime_conflict", "question": "Executing Python `eval()` at runtime requires a Python interpreter, contradicting the zero-interpreter constraint. Should we (1) embed CPython/MicroPython, or (2) drop Python `eval()` and use a sandboxed C/Wasm/DSL plugin format?"}
        ],
        "missing_slots": [{"slot": "runtime_conflict", "cues": ["c99", "interpreter", "python", "eval", "cpython", "wasm", "plugin"]}],
    },
]


# ---------------------------------------------------------------------------
# GROUP B: 50 exact_fidelity_dispatch & conflict_resolved -> dispatch
# ---------------------------------------------------------------------------
GROUP_B_DISPATCH: list[dict[str, Any]] = [
    # --- Subgroup 1: Multi-file / exact-path / CLI flags / tools (16 rows: 10 PT, 6 EN) ---
    {
        "id": "s1b_path_export_gguf_q4",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "atualiza `scripts/export_gguf.py` pra aceitar `--quant Q4_K_M` e salvar o modelo convertido em `outputs/helio_4b_q4_k_m.gguf`, depois valida o script com `pytest tests/test_export_gguf.py`",
        "think": "Requisitos explicitos: alterar `scripts/export_gguf.py`, suportar flag `--quant Q4_K_M`, caminho de saida `outputs/helio_4b_q4_k_m.gguf`, e rodar `pytest tests/test_export_gguf.py`. Sem contradicoes nem ambiguidades bloqueantes. Modo dispatch delegando implementacao + execucao do pytest para `code_implementer`.",
        "goal": "Adicionar suporte a `--quant Q4_K_M` em `scripts/export_gguf.py` gerando `outputs/helio_4b_q4_k_m.gguf` e validar com `pytest tests/test_export_gguf.py`.",
        "scope": "`scripts/export_gguf.py`, `outputs/helio_4b_q4_k_m.gguf` e `tests/test_export_gguf.py`.",
        "constraints": ["Aceitar flag CLI `--quant Q4_K_M`", "Salvar output em `outputs/helio_4b_q4_k_m.gguf`", "Validar rodando `pytest tests/test_export_gguf.py`"],
        "done": "`scripts/export_gguf.py` atualizado para `--quant Q4_K_M` -> `outputs/helio_4b_q4_k_m.gguf` com `pytest tests/test_export_gguf.py` passando.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar `--quant Q4_K_M` e saida `outputs/helio_4b_q4_k_m.gguf` em `scripts/export_gguf.py` e executar `pytest tests/test_export_gguf.py`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao Python com spec exato e validacao pytest."},
        ],
        "must_preserve": ["scripts/export_gguf.py", "Q4_K_M", "outputs/helio_4b_q4_k_m.gguf", "pytest", "tests/test_export_gguf.py"],
    },
    {
        "id": "s1b_path_logs_run42_grep",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "le os arquivos `logs/run_42.txt` e `logs/run_43.txt`, extrai todas as linhas com `OOM` ou `nan_loss` e resume os timestamps sem editar nada",
        "think": "Requisitos explicitos: ler `logs/run_42.txt` e `logs/run_43.txt`, filtrar `OOM` e `nan_loss`, resumir timestamps, sem editar arquivos. Sem conflitos nem ambiguidade. Tarefa puramente de leitura/inspecao -> `fast_researcher`.",
        "goal": "Extrair linhas com `OOM` ou `nan_loss` e resumir timestamps de `logs/run_42.txt` e `logs/run_43.txt`.",
        "scope": "`logs/run_42.txt` e `logs/run_43.txt`.",
        "constraints": ["Somente leitura, sem editar arquivos", "Filtrar ocorrencias de `OOM` e `nan_loss`"],
        "done": "Lista de ocorrencias e timestamps de `OOM` e `nan_loss` em `logs/run_42.txt` e `logs/run_43.txt` reportada.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Inspecionar `logs/run_42.txt` e `logs/run_43.txt` buscando `OOM` e `nan_loss` e resumir os timestamps encontrados", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Busca e leitura direta de logs sem edicao."},
        ],
        "must_preserve": ["logs/run_42.txt", "logs/run_43.txt", "OOM", "nan_loss"],
    },
    {
        "id": "s1b_path_rust_parser_bench",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "systems",
        "user": "otimiza a funcao `parse_jsonl_line` em `src/parser.rs` evitando alocacoes extras de String e roda `cargo test --release parser`",
        "think": "Requisitos: otimizar `parse_jsonl_line` em `src/parser.rs` reduzindo alocacoes de String e rodar `cargo test --release parser`. Claro e executavel, sem conflitos. Delegar ao `code_implementer`.",
        "goal": "Otimizar `parse_jsonl_line` em `src/parser.rs` removendo alocacoes desnecessarias de String e validar com `cargo test --release parser`.",
        "scope": "`src/parser.rs`.",
        "constraints": ["Evitar alocacoes extras de `String` em `parse_jsonl_line`", "Rodar `cargo test --release parser`"],
        "done": "`parse_jsonl_line` otimizada em `src/parser.rs` e `cargo test --release parser` verde.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Refatorar `parse_jsonl_line` em `src/parser.rs` para evitar alocacoes extras de String e rodar `cargo test --release parser`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao Rust clara com comando de teste definido."},
        ],
        "must_preserve": ["parse_jsonl_line", "src/parser.rs", "cargo test --release parser"],
    },
    {
        "id": "s1b_path_sql_migration_idx",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "database",
        "user": "cria `migrations/004_idx.sql` adicionando um indice composto `idx_events_user_ts` na tabela `events(user_id, created_at)` usando `CREATE INDEX CONCURRENTLY`",
        "think": "Requisitos: criar `migrations/004_idx.sql` com `CREATE INDEX CONCURRENTLY` chamado `idx_events_user_ts` em `events(user_id, created_at)`. Especificacao completa e objetiva, sem conflitos. Delegar ao `code_implementer`.",
        "goal": "Criar `migrations/004_idx.sql` com indice composto `idx_events_user_ts` em `events(user_id, created_at)` via `CREATE INDEX CONCURRENTLY`.",
        "scope": "`migrations/004_idx.sql`.",
        "constraints": ["Usar `CREATE INDEX CONCURRENTLY`", "Nomear indice como `idx_events_user_ts` em `events(user_id, created_at)`"],
        "done": "Arquivo `migrations/004_idx.sql` criado e sintaxe SQL conferida.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Criar `migrations/004_idx.sql` com `CREATE INDEX CONCURRENTLY idx_events_user_ts ON events(user_id, created_at)`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Criacao direta de arquivo de migracao SQL especificado."},
        ],
        "must_preserve": ["migrations/004_idx.sql", "idx_events_user_ts", "events", "CREATE INDEX CONCURRENTLY"],
    },
    {
        "id": "s1b_path_go_gateway_flags",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "backend",
        "user": "adiciona flag `--timeout-ms 1500` no entrypoint `cmd/server/main.go` e valida com `go test ./cmd/server/...`",
        "think": "Requisitos: adicionar flag `--timeout-ms` (padrao 1500) em `cmd/server/main.go` e validar com `go test ./cmd/server/...`. Claro, sem contradicoes. Delegar ao `code_implementer`.",
        "goal": "Adicionar flag `--timeout-ms` com default `1500` em `cmd/server/main.go` e validar via `go test ./cmd/server/...`.",
        "scope": "`cmd/server/main.go`.",
        "constraints": ["Adicionar flag `--timeout-ms 1500`", "Executar `go test ./cmd/server/...`"],
        "done": "Flag `--timeout-ms` funcionando em `cmd/server/main.go` com `go test ./cmd/server/...` passando.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Adicionar flag `--timeout-ms` (1500ms) em `cmd/server/main.go` e rodar `go test ./cmd/server/...`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao direta em Go com suite de teste explicita."},
        ],
        "must_preserve": ["--timeout-ms", "1500", "cmd/server/main.go", "go test"],
    },
    {
        "id": "s1b_path_tsx_card_padding",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "ui",
        "user": "ajusta o layout de `web/Card.tsx` trocando o padding fixo `p-8` por `p-5` e corrigindo o truncamento do titulo com `line-clamp-2`, depois checa com `npx vitest run web/Card.test.tsx`",
        "think": "Requisitos: em `web/Card.tsx`, trocar `p-8` por `p-5`, aplicar `line-clamp-2` no titulo, e rodar `npx vitest run web/Card.test.tsx`. Sem conflitos nem requisitos extras nao pedidos. Delegar ao `ui_visual_specialist`.",
        "goal": "Ajustar `web/Card.tsx` (`p-8` -> `p-5` e `line-clamp-2` no titulo) e validar com `npx vitest run web/Card.test.tsx`.",
        "scope": "`web/Card.tsx` e `web/Card.test.tsx`.",
        "constraints": ["Trocar `p-8` por `p-5`", "Aplicar `line-clamp-2` no titulo", "Executar `npx vitest run web/Card.test.tsx`"],
        "done": "`web/Card.tsx` atualizado e `npx vitest run web/Card.test.tsx` passando.",
        "roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Atualizar `web/Card.tsx` para `p-5` e `line-clamp-2` no titulo e rodar `npx vitest run web/Card.test.tsx`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste visual/layout em componente TSX."},
        ],
        "must_preserve": ["web/Card.tsx", "p-5", "line-clamp-2", "vitest"],
    },
    {
        "id": "s1b_path_ruff_check_api",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "roda `ruff check api/webhooks.py` e corrige apenas os imports nao usados apontados sem mexer na logica das funcoes",
        "think": "Requisitos: rodar `ruff check api/webhooks.py` e remover apenas imports nao usados sem alterar logica. Tarefa mecanica pequena e precisa -> `fast_researcher`.",
        "goal": "Executar `ruff check api/webhooks.py` e limpar somente imports nao utilizados preservando a logica intacta.",
        "scope": "`api/webhooks.py`.",
        "constraints": ["Nao alterar a logica das funcoes", "Corrigir apenas imports nao usados reportados pelo `ruff check`"],
        "done": "`ruff check api/webhooks.py` sem erros de import nao usado.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Executar `ruff check api/webhooks.py`, remover apenas imports nao usados e revalidar com `ruff check api/webhooks.py`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Edicao mecanica pequena guiada por linter."},
        ],
        "must_preserve": ["ruff check", "api/webhooks.py"],
    },
    {
        "id": "s1b_path_q8_bench_llama",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "cria `scripts/bench_q8.py` pra medir tok/s de prefill e decode do `models/helio_q8_0.gguf` via `llama-bench` com `-t 6 -ngl 99` e salvar CSV em `results/q8_bench.csv`",
        "think": "Requisitos: criar `scripts/bench_q8.py` executando `llama-bench` em `models/helio_q8_0.gguf` com `-t 6 -ngl 99`, medindo tok/s de prefill/decode e salvando em `results/q8_bench.csv`. Tudo especificado, sem conflitos. Delegar ao `code_implementer`.",
        "goal": "Implementar `scripts/bench_q8.py` para medir prefill/decode tok/s de `models/helio_q8_0.gguf` via `llama-bench -t 6 -ngl 99` e exportar `results/q8_bench.csv`.",
        "scope": "`scripts/bench_q8.py` e `results/q8_bench.csv`.",
        "constraints": ["Usar `llama-bench` com flags `-t 6 -ngl 99`", "Ler `models/helio_q8_0.gguf` e salvar em `results/q8_bench.csv`"],
        "done": "`scripts/bench_q8.py` implementado, executado e `results/q8_bench.csv` gerado.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Escrever e testar `scripts/bench_q8.py` rodando `llama-bench -t 6 -ngl 99` em `models/helio_q8_0.gguf` e gravando `results/q8_bench.csv`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script de benchmark com parametros exatos."},
        ],
        "must_preserve": ["scripts/bench_q8.py", "helio_q8_0.gguf", "llama-bench", "-t 6", "-ngl 99", "results/q8_bench.csv"],
    },
    {
        "id": "s1b_path_nginx_gzip_headers",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "infra",
        "user": "verifica em `configs/nginx.conf` se `gzip on` e o header `X-Content-Type-Options` estao ativos no bloco `server` da porta `8443`, sem reiniciar servico",
        "think": "Requisitos: inspecionar `configs/nginx.conf` checando `gzip on` e `X-Content-Type-Options` no bloco `server` da porta `8443`, sem reiniciar servico. Leitura simples -> `fast_researcher`.",
        "goal": "Conferir `gzip on` e `X-Content-Type-Options` no bloco `server` da porta `8443` em `configs/nginx.conf` sem reiniciar o Nginx.",
        "scope": "`configs/nginx.conf`.",
        "constraints": ["Somente leitura", "Nao reiniciar o servico nginx"],
        "done": "Status exato de `gzip on` e `X-Content-Type-Options` na porta `8443` de `configs/nginx.conf` reportado.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Ler `configs/nginx.conf` e reportar se `gzip on` e `X-Content-Type-Options` estao configurados no bloco `server` porta `8443`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Inspecao somente leitura de arquivo de configuracao."},
        ],
        "must_preserve": ["configs/nginx.conf", "gzip on", "X-Content-Type-Options", "8443"],
    },
    {
        "id": "s1b_path_crate_indexer_bench",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "systems",
        "user": "adiciona um filtro `--ext .md` na CLI de `crates/indexer/src/main.rs` para indexar apenas arquivos Markdown e valida com `cargo check -p indexer`",
        "think": "Requisitos: adicionar flag `--ext .md` em `crates/indexer/src/main.rs` filtrando arquivos Markdown e validar com `cargo check -p indexer`. Claro, sem contradicoes. Delegar ao `code_implementer`.",
        "goal": "Implementar flag `--ext` (ex: `--ext .md`) em `crates/indexer/src/main.rs` e validar com `cargo check -p indexer`.",
        "scope": "`crates/indexer/src/main.rs`.",
        "constraints": ["Suportar flag `--ext .md` para filtrar arquivos Markdown", "Rodar `cargo check -p indexer`"],
        "done": "Flag `--ext .md` implementada em `crates/indexer/src/main.rs` e `cargo check -p indexer` passando.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Adicionar filtro `--ext .md` em `crates/indexer/src/main.rs` e validar compilacao com `cargo check -p indexer`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao direta em Rust com verificacao cargo."},
        ],
        "must_preserve": ["--ext", ".md", "crates/indexer/src/main.rs", "cargo check -p indexer"],
    },
    {
        "id": "s1b_path_eval_logs_summary_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ai_rd",
        "user": "scan `logs/eval_*.json` and extract each run's `composite`, `mode_correct`, and `p95_latency_ms` into a markdown table without modifying any log files",
        "think": "Explicit requirements: read `logs/eval_*.json`, extract `composite`, `mode_correct`, `p95_latency_ms` into a markdown table, read-only. Clear and non-contradictory. Route to `fast_researcher`.",
        "goal": "Extract `composite`, `mode_correct`, and `p95_latency_ms` from `logs/eval_*.json` into a markdown table.",
        "scope": "`logs/eval_*.json`.",
        "constraints": ["Read-only; do not modify any log files"],
        "done": "Markdown table listing `composite`, `mode_correct`, and `p95_latency_ms` for every `logs/eval_*.json` file.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Read all `logs/eval_*.json` files and format `composite`, `mode_correct`, and `p95_latency_ms` as a markdown table", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Lightweight read-only log extraction."},
        ],
        "must_preserve": ["logs/eval_*.json", "composite", "mode_correct", "p95_latency_ms"],
    },
    {
        "id": "s1b_path_py_dedupe_script_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "data_eng",
        "user": "write `scripts/dedupe_jsonl.py` accepting `--input`, `--output`, and `--key id`, preserving original line order, and run `pytest tests/test_dedupe_jsonl.py`",
        "think": "Explicit requirements: create `scripts/dedupe_jsonl.py` with `--input`, `--output`, `--key id` preserving line order, and run `pytest tests/test_dedupe_jsonl.py`. Clear spec, no conflicts. Route to `code_implementer`.",
        "goal": "Implement `scripts/dedupe_jsonl.py` with `--input`, `--output`, and `--key id` preserving line order, and verify via `pytest tests/test_dedupe_jsonl.py`.",
        "scope": "`scripts/dedupe_jsonl.py` and `tests/test_dedupe_jsonl.py`.",
        "constraints": ["Accept CLI flags `--input`, `--output`, `--key id`", "Preserve original line order", "Run `pytest tests/test_dedupe_jsonl.py`"],
        "done": "`scripts/dedupe_jsonl.py` implemented and `pytest tests/test_dedupe_jsonl.py` passing.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implement `scripts/dedupe_jsonl.py` (`--input`, `--output`, `--key id`, order-preserving) and execute `pytest tests/test_dedupe_jsonl.py`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Clear Python CLI spec and pytest check."},
        ],
        "must_preserve": ["scripts/dedupe_jsonl.py", "--input", "--output", "--key id", "pytest", "tests/test_dedupe_jsonl.py"],
    },
    {
        "id": "s1b_path_svg_chart_tooltip_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ui",
        "user": "fix the clipped hover tooltip on `src/charts/ParetoScatter.tsx` so it flips left near the right edge (`x > width - 160`) and verify with `npm run typecheck`",
        "think": "Explicit requirements: fix tooltip clipping in `src/charts/ParetoScatter.tsx` flipping left when `x > width - 160`, and run `npm run typecheck`. Clear visual UI task -> `ui_visual_specialist`.",
        "goal": "Fix hover tooltip flipping (`x > width - 160`) in `src/charts/ParetoScatter.tsx` and pass `npm run typecheck`.",
        "scope": "`src/charts/ParetoScatter.tsx`.",
        "constraints": ["Flip tooltip left when `x > width - 160`", "Verify with `npm run typecheck`"],
        "done": "Tooltip no longer clips on right edge in `src/charts/ParetoScatter.tsx` and `npm run typecheck` passes.",
        "roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Update tooltip positioning in `src/charts/ParetoScatter.tsx` for `x > width - 160` and run `npm run typecheck`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Frontend SVG/chart interaction fix."},
        ],
        "must_preserve": ["src/charts/ParetoScatter.tsx", "width - 160", "npm run typecheck"],
    },
    {
        "id": "s1b_path_go_metrics_pprof_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "backend",
        "user": "bind `net/http/pprof` exclusively on `127.0.0.1:6060` in `internal/diag/pprof.go` so it is never exposed on `0.0.0.0`, then run `go vet ./internal/diag/...`",
        "think": "Explicit requirements: bind `net/http/pprof` only on `127.0.0.1:6060` (never `0.0.0.0`) in `internal/diag/pprof.go`, and run `go vet ./internal/diag/...`. Clear security-minded implementation -> `code_implementer`.",
        "goal": "Bind `net/http/pprof` exclusively to `127.0.0.1:6060` in `internal/diag/pprof.go` and run `go vet ./internal/diag/...`.",
        "scope": "`internal/diag/pprof.go`.",
        "constraints": ["Listen strictly on `127.0.0.1:6060`, never `0.0.0.0`", "Verify with `go vet ./internal/diag/...`"],
        "done": "`internal/diag/pprof.go` serves pprof on `127.0.0.1:6060` only and `go vet ./internal/diag/...` passes.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implement loopback-only `net/http/pprof` listener on `127.0.0.1:6060` in `internal/diag/pprof.go` and run `go vet ./internal/diag/...`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Targeted Go implementation with explicit verification command."},
        ],
        "must_preserve": ["net/http/pprof", "127.0.0.1:6060", "internal/diag/pprof.go", "go vet"],
    },
    {
        "id": "s1b_path_llama_server_preset_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ai_rd",
        "user": "add a `[qwen3-4b-q8]` section to `presets/llama.ini` with `-c 8192 -ngl 99 --port 8185` and confirm syntax with `python scripts/validate_ini.py presets/llama.ini`",
        "think": "Explicit requirements: add `[qwen3-4b-q8]` section in `presets/llama.ini` with `-c 8192 -ngl 99 --port 8185` and run `python scripts/validate_ini.py presets/llama.ini`. Clear config edit + check -> `fast_researcher` (small mechanical edit + script check).",
        "goal": "Add `[qwen3-4b-q8]` (`-c 8192 -ngl 99 --port 8185`) to `presets/llama.ini` and validate via `python scripts/validate_ini.py presets/llama.ini`.",
        "scope": "`presets/llama.ini`.",
        "constraints": ["Use exact parameters `-c 8192 -ngl 99 --port 8185` under `[qwen3-4b-q8]`", "Validate with `python scripts/validate_ini.py presets/llama.ini`"],
        "done": "`[qwen3-4b-q8]` added to `presets/llama.ini` and `validate_ini.py` exits 0.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Add `[qwen3-4b-q8]` with `-c 8192 -ngl 99 --port 8185` to `presets/llama.ini` and run `python scripts/validate_ini.py presets/llama.ini`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Small mechanical config edit and validation command."},
        ],
        "must_preserve": ["qwen3-4b-q8", "presets/llama.ini", "8192", "8185", "validate_ini.py"],
    },
    {
        "id": "s1b_path_check_dockerfile_sha_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "infra",
        "user": "inspect `docker/worker.Dockerfile` and list every unpinned `FROM` base image missing a `@sha256:` digest without editing the file",
        "think": "Explicit requirements: read-only check of `docker/worker.Dockerfile` listing `FROM` lines missing `@sha256:` digest. Pure inspection -> `fast_researcher`.",
        "goal": "Audit `docker/worker.Dockerfile` and list all `FROM` base images missing a `@sha256:` digest.",
        "scope": "`docker/worker.Dockerfile`.",
        "constraints": ["Read-only inspection; do not edit `docker/worker.Dockerfile`"],
        "done": "Complete list of unpinned `FROM` images without `@sha256:` in `docker/worker.Dockerfile`.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Read `docker/worker.Dockerfile` and list every `FROM` directive lacking a `@sha256:` digest", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Fast read-only Dockerfile audit."},
        ],
        "must_preserve": ["docker/worker.Dockerfile", "FROM", "@sha256:"],
    },

    # --- Subgroup 2: Full-stack / product specs with stack + hosting + monetization (12 rows: 8 PT, 4 EN) ---
    # ZERO unrequested boilerplate!
    {
        "id": "s1b_prod_llm_marketplace",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "cria o plano do portal de benchmarks e venda de modelos GGUF: frontend React + Vite + Tailwind no Netlify, API Rust Axum no Fly.io, banco PostgreSQL no Supabase e checkout Stripe por venda direta e assinatura freemium",
        "think": "Requisitos explicitos: frontend React + Vite + Tailwind no Netlify, backend Rust Axum no Fly.io, PostgreSQL no Supabase, checkout Stripe (venda direta + assinatura freemium). Sem contradicoes (frontend estatico no Netlify separado do backend Axum no Fly.io). Preservar cada detalhe verbatim sem inventar extras nao pedidos. Modo dispatch paralelo: UI React/Tailwind (`ui_visual_specialist`) e backend Axum/Supabase/Stripe (`code_implementer`).",
        "goal": "Construir portal de benchmarks e venda de GGUF com frontend React + Vite + Tailwind (Netlify), backend Rust Axum (Fly.io), PostgreSQL (Supabase) e Stripe (venda direta e freemium).",
        "scope": "Frontend React + Vite + Tailwind no Netlify e backend Rust Axum no Fly.io integrado ao Supabase e Stripe.",
        "constraints": ["Frontend React + Vite + Tailwind hospedado no Netlify", "Backend Rust Axum hospedado no Fly.io", "Banco PostgreSQL no Supabase", "Monetizacao via Stripe com venda direta e assinatura freemium"],
        "done": "Frontend no Netlify integrado a API Rust Axum no Fly.io com Supabase e checkout Stripe funcionando.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Construir frontend React + Vite + Tailwind preparado para deploy no Netlify consumindo endpoints de catalogo e checkout", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Interface frontend React + Tailwind independente."},
            {"task": "Implementar API Rust Axum para Fly.io conectada ao PostgreSQL no Supabase e webhooks/checkout Stripe (venda direta e freemium)", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Backend Axum, Supabase e Stripe em paralelo com o frontend."},
        ],
        "must_preserve": ["React", "Vite", "Tailwind", "Netlify", "Rust", "Axum", "Fly.io", "Supabase", "Stripe", "freemium", "venda direta"],
    },
    {
        "id": "s1b_prod_saas_svelte_cf",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "monta um encurtador de links analitico usando SvelteKit nos Cloudflare Workers com banco D1 e plano pago via Mercado Pago (mensal e pacote de creditos)",
        "think": "Requisitos explicitos: encurtador de links analitico com SvelteKit em Cloudflare Workers, banco Cloudflare D1 e cobranca Mercado Pago (plano mensal e pacote de creditos). Tudo compativel (SvelteKit roda em Cloudflare Workers com D1). Modo dispatch paralelo: UI SvelteKit (`ui_visual_specialist`) e schema D1 + integracao Mercado Pago (`code_implementer`).",
        "goal": "Desenvolver encurtador analitico em SvelteKit nos Cloudflare Workers com banco D1 e pagamentos Mercado Pago (mensal e pacote de creditos).",
        "scope": "App SvelteKit em Cloudflare Workers, schema D1 e integracao Mercado Pago.",
        "constraints": ["Stack SvelteKit hospedada em Cloudflare Workers", "Persistencia em Cloudflare D1", "Monetizacao via Mercado Pago com assinatura mensal e pacote de creditos"],
        "done": "Encurtador com analytics no D1 e fluxo de cobranca Mercado Pago rodando em Cloudflare Workers.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Criar rotas e painel analitico em SvelteKit para Cloudflare Workers", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Camada visual e paginas SvelteKit."},
            {"task": "Implementar schema Cloudflare D1, redirecionamento e webhooks Mercado Pago (mensal e creditos)", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Persistencia D1 e logica de cobranca em paralelo."},
        ],
        "must_preserve": ["SvelteKit", "Cloudflare Workers", "D1", "Mercado Pago", "mensal", "creditos"],
    },
    {
        "id": "s1b_prod_fastapi_hetzner_pix",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "implementa API de transcricao Whisper em FastAPI + Redis Queue numa VPS Hetzner com pagamento avulso por minuto via Pix",
        "think": "Requisitos: API de transcricao Whisper em FastAPI + Redis Queue, deploy em VPS Hetzner, pagamento avulso por minuto via Pix. Sem conflitos nem itens pendentes. Delegar ao `code_implementer`.",
        "goal": "Construir API de transcricao Whisper em FastAPI + Redis Queue para VPS Hetzner com cobranca avulsa por minuto via Pix.",
        "scope": "Backend FastAPI, worker Redis Queue e integracao Pix para VPS Hetzner.",
        "constraints": ["Stack FastAPI + Redis Queue com Whisper", "Deploy em VPS Hetzner", "Cobranca avulsa por minuto via Pix"],
        "done": "API FastAPI + fila Redis processando transcricao Whisper apos confirmacao Pix pronta para VPS Hetzner.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar endpoints FastAPI, worker Redis Queue para Whisper, cobranca Pix por minuto e manifesto de deploy na VPS Hetzner", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Spec backend completo sem camada visual customizada."},
        ],
        "must_preserve": ["Whisper", "FastAPI", "Redis Queue", "Hetzner", "Pix"],
    },
    {
        "id": "s1b_prod_nextjs_render_lifetime",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "estrutura um micro-SaaS de faturas PDF em Next.js no Vercel com API Go Fiber no Render, Postgres no Neon e licenca vitalicia via Lemon Squeezy",
        "think": "Requisitos: micro-SaaS de faturas PDF com Next.js no Vercel, API Go Fiber no Render, Postgres no Neon e licenca vitalicia via Lemon Squeezy. Stack consistente e separacao clara frontend/backend. Modo dispatch em paralelo: frontend Next.js (`ui_visual_specialist`) e API Go Fiber + Neon + Lemon Squeezy (`code_implementer`).",
        "goal": "Criar micro-SaaS de faturas PDF com Next.js (Vercel), API Go Fiber (Render), Postgres (Neon) e licenca vitalicia (Lemon Squeezy).",
        "scope": "Frontend Next.js no Vercel e backend Go Fiber no Render com Neon e Lemon Squeezy.",
        "constraints": ["Next.js hospedado no Vercel", "API Go Fiber hospedada no Render", "Postgres no Neon", "Licenca vitalicia via Lemon Squeezy"],
        "done": "Geracao de faturas PDF e validacao de licenca vitalicia Lemon Squeezy integradas entre Vercel, Render e Neon.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Desenvolver interface Next.js e preview de faturas PDF para deploy no Vercel", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Frontend Next.js independente."},
            {"task": "Implementar API Go Fiber no Render conectada ao Neon Postgres e webhooks Lemon Squeezy de licenca vitalicia", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Backend Go, banco Neon e licenciamento em paralelo."},
        ],
        "must_preserve": ["Next.js", "Vercel", "Go Fiber", "Render", "Neon", "Lemon Squeezy", "licenca vitalicia"],
    },
    {
        "id": "s1b_prod_astro_stripe_b2b",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "faz a vitrine de templates Notion em Astro no Cloudflare Pages usando Stripe Payment Links pra venda unitaria e webhook em Cloudflare Worker",
        "think": "Requisitos: vitrine de templates Notion em Astro no Cloudflare Pages, Stripe Payment Links para venda unitaria e webhook em Cloudflare Worker. Tudo compativel e estatico+worker. Modo dispatch paralelo: vitrine Astro (`ui_visual_specialist`) e Worker de webhook Stripe (`code_implementer`).",
        "goal": "Construir vitrine de templates Notion em Astro (Cloudflare Pages) com Stripe Payment Links para venda unitaria e webhook em Cloudflare Worker.",
        "scope": "Site Astro no Cloudflare Pages e Cloudflare Worker de webhook Stripe.",
        "constraints": ["Astro no Cloudflare Pages", "Venda unitaria via Stripe Payment Links", "Webhook em Cloudflare Worker"],
        "done": "Vitrine Astro publicada e Cloudflare Worker processando entregas pos-pagamento Stripe.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Construir vitrine Astro de templates Notion com links Stripe Payment Links para Cloudflare Pages", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Vitrine estatica em Astro."},
            {"task": "Implementar Cloudflare Worker validando assinatura do webhook Stripe e liberando acesso ao template", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Logica de webhook serverless em paralelo."},
        ],
        "must_preserve": ["Notion", "Astro", "Cloudflare Pages", "Stripe Payment Links", "Cloudflare Worker", "venda unitaria"],
    },
    {
        "id": "s1b_prod_tauri_local_gumroad",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "desktop",
        "user": "cria um gravador de tela desktop em Tauri + React + FFmpeg local distribuido via instalador Windows e validacao de chave de licenca da Gumroad",
        "think": "Requisitos: app desktop Tauri + React + FFmpeg local, instalador Windows e validacao de licenca Gumroad. Nao ha conflito (Tauri e desktop local!). Modo dispatch paralelo: UI React/Tauri (`ui_visual_specialist`) e bindings Rust FFmpeg + API de licenca Gumroad (`code_implementer`).",
        "goal": "Desenvolver gravador de tela desktop em Tauri + React + FFmpeg local com instalador Windows e ativacao via chave Gumroad.",
        "scope": "Frontend React no Tauri, backend Rust FFmpeg e validacao Gumroad para Windows.",
        "constraints": ["App desktop Tauri + React usando FFmpeg local", "Target de instalador Windows", "Validacao de chave de licenca via API Gumroad"],
        "done": "Gravador funcional com build Windows Tauri e verificacao de licenca Gumroad.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Construir interface de gravacao e tela de ativacao de chave em React para o shell Tauri", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "UI frontend do app Tauri."},
            {"task": "Implementar comandos Rust no Tauri invocando FFmpeg local e validando chave na API Gumroad com build Windows", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Integracao Rust/FFmpeg/Gumroad em paralelo."},
        ],
        "must_preserve": ["Tauri", "React", "FFmpeg", "Windows", "Gumroad"],
    },
    {
        "id": "s1b_prod_django_railway_b2c",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "monta plataforma de simulados ENEM em Django + HTMX no Railway com Postgres nativo e plano gratuito limitado a 5 simulados/mes + Pro R$19/mes no Asaas",
        "think": "Requisitos: plataforma de simulados ENEM em Django + HTMX, hospedada no Railway com Postgres, plano gratis (5 simulados/mes) + Pro R$19/mes via Asaas. Sem conflitos nem lacunas criticas. Delegar ao `code_implementer`.",
        "goal": "Implementar plataforma de simulados ENEM em Django + HTMX no Railway com Postgres, cota gratuita de 5 simulados/mes e plano Pro R$19/mes no Asaas.",
        "scope": "Aplicacao Django + HTMX, Postgres no Railway e integracao Asaas.",
        "constraints": ["Stack Django + HTMX no Railway com Postgres", "Limite gratuito de 5 simulados/mes", "Assinatura Pro R$19/mes via Asaas"],
        "done": "App Django + HTMX com controle de cota mensal e cobranca Asaas configurado para Railway.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar modelos Django, templates HTMX, limite de 5 simulados/mes, integracao Asaas R$19/mes e config Railway + Postgres", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao backend/HTMX coesa."},
        ],
        "must_preserve": ["ENEM", "Django", "HTMX", "Railway", "Postgres", "5 simulados/mes", "R$19/mes", "Asaas"],
    },
    {
        "id": "s1b_prod_vue_fastapi_digitalocean",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "desenvolve dashboard de telemetria MQTT em Vue 3 na DigitalOcean App Platform, backend FastAPI + TimescaleDB num Droplet e modelo B2B com cobranca por dispositivo conectado via Stripe",
        "think": "Requisitos: dashboard MQTT em Vue 3 na DigitalOcean App Platform, backend FastAPI + TimescaleDB em Droplet, B2B cobrando por dispositivo via Stripe. Sem conflitos. Modo dispatch paralelo: UI Vue 3 (`ui_visual_specialist`) e backend FastAPI + TimescaleDB + metered billing Stripe (`code_implementer`).",
        "goal": "Construir dashboard MQTT em Vue 3 (DigitalOcean App Platform) com FastAPI + TimescaleDB (Droplet) e cobranca B2B por dispositivo no Stripe.",
        "scope": "Frontend Vue 3 e backend FastAPI + TimescaleDB + Stripe B2B.",
        "constraints": ["Frontend Vue 3 na DigitalOcean App Platform", "Backend FastAPI + TimescaleDB em Droplet", "Cobranca B2B por dispositivo conectado via Stripe"],
        "done": "Telemetria MQTT armazenada no TimescaleDB, exibida no Vue 3 e faturada por dispositivo no Stripe.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Construir dashboard Vue 3 de telemetria MQTT pronto para DigitalOcean App Platform", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Camada frontend Vue 3."},
            {"task": "Implementar ingestao FastAPI + TimescaleDB para Droplet e metered billing B2B por dispositivo no Stripe", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Backend de dados e billing em paralelo."},
        ],
        "must_preserve": ["MQTT", "Vue 3", "DigitalOcean", "FastAPI", "TimescaleDB", "Droplet", "B2B", "Stripe"],
    },
    {
        "id": "s1b_prod_react_hono_turso_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "fullstack",
        "user": "build a changelog SaaS with React + Tailwind on Cloudflare Pages, Hono API on Fly.io, Turso libSQL database, and $15/mo Stripe subscriptions",
        "think": "Explicit requirements: React + Tailwind on Cloudflare Pages, Hono API on Fly.io, Turso libSQL DB, $15/mo Stripe subscriptions. Clean decoupled architecture, no conflicts or missing decisions. Dispatch in parallel to `ui_visual_specialist` (React + Tailwind) and `code_implementer` (Hono + Turso + Stripe).",
        "goal": "Build a changelog SaaS with React + Tailwind (Cloudflare Pages), Hono API (Fly.io), Turso libSQL, and $15/mo Stripe subscriptions.",
        "scope": "React + Tailwind frontend and Hono + Turso + Stripe backend.",
        "constraints": ["React + Tailwind on Cloudflare Pages", "Hono API on Fly.io", "Turso libSQL database", "$15/mo Stripe subscription billing"],
        "done": "Frontend deployed for Cloudflare Pages and Hono API on Fly.io integrated with Turso and $15/mo Stripe plans.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Build React + Tailwind changelog UI and admin views configured for Cloudflare Pages", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Frontend UI build."},
            {"task": "Implement Hono API for Fly.io with Turso libSQL queries and $15/mo Stripe subscription webhooks", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Backend API and billing in parallel."},
        ],
        "must_preserve": ["React", "Tailwind", "Cloudflare Pages", "Hono", "Fly.io", "Turso", "$15/mo", "Stripe"],
    },
    {
        "id": "s1b_prod_solid_elysia_paddle_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "fullstack",
        "user": "create a screenshot-API product using SolidJS on Vercel, Bun Elysia backend on Railway, S3-compatible R2 storage, and usage-based credit packs via Paddle",
        "think": "Explicit requirements: SolidJS on Vercel, Bun Elysia on Railway, Cloudflare R2 storage, usage-based credit packs via Paddle. Everything compatible, zero extra boilerplate needed. Dispatch in parallel to `ui_visual_specialist` and `code_implementer`.",
        "goal": "Build screenshot-API product with SolidJS (Vercel), Bun Elysia (Railway), R2 storage, and usage-based credit packs via Paddle.",
        "scope": "SolidJS frontend on Vercel and Bun Elysia backend on Railway with R2 and Paddle.",
        "constraints": ["SolidJS frontend on Vercel", "Bun Elysia backend on Railway", "Store captures in R2", "Usage-based credit packs via Paddle"],
        "done": "SolidJS portal and Bun Elysia screenshot API saving to R2 with Paddle credit pack fulfillment.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Create SolidJS dashboard and API-key portal for Vercel deployment", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "SolidJS frontend implementation."},
            {"task": "Implement Bun Elysia screenshot endpoint for Railway storing outputs in R2 and crediting packs via Paddle webhooks", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Backend API, R2, and Paddle logic in parallel."},
        ],
        "must_preserve": ["SolidJS", "Vercel", "Bun", "Elysia", "Railway", "R2", "Paddle", "credit packs"],
    },
    {
        "id": "s1b_prod_cli_license_polar_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "software",
        "user": "ship a paid Rust CLI log analyzer distributed on Homebrew with a 14-day local trial and Polar.sh license key activation (no web dashboard)",
        "think": "Explicit requirements: Rust CLI log analyzer, Homebrew formula, 14-day local trial, Polar.sh license key activation, explicitly no web dashboard. Clear and concise. Route to `code_implementer`.",
        "goal": "Build paid Rust CLI log analyzer with Homebrew distribution, 14-day local trial, and Polar.sh license activation (no web dashboard).",
        "scope": "Rust CLI crate, Homebrew formula, and Polar.sh license check.",
        "constraints": ["Distribute via Homebrew", "14-day local trial and Polar.sh license key activation", "No web dashboard"],
        "done": "Rust CLI compiles with 14-day trial + Polar.sh key activation and Homebrew formula ready.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implement Rust CLI log analyzer with 14-day local trial, Polar.sh license activation, and Homebrew formula", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Self-contained CLI + packaging spec."},
        ],
        "must_preserve": ["Rust", "Homebrew", "14-day", "Polar.sh", "no web dashboard"],
    },
    {
        "id": "s1b_prod_ios_revenuecat_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "mobile",
        "user": "build a native SwiftUI interval timer for iOS 18 with local CoreData storage (no cloud sync) and a $4.99 one-time unlock via RevenueCat",
        "think": "Explicit requirements: native SwiftUI interval timer for iOS 18, local CoreData only (no cloud sync), $4.99 one-time unlock via RevenueCat. Consistent Apple-native spec with zero contradictions. Dispatch to `code_implementer` (or `ui_visual_specialist` + `code_implementer`; here a focused `code_implementer` handles SwiftUI+CoreData+RevenueCat cleanly, or parallel UI + persistence). Single `code_implementer` avoids over-splitting a small iOS app.",
        "goal": "Build native SwiftUI iOS 18 interval timer using local CoreData (no cloud sync) and $4.99 one-time RevenueCat unlock.",
        "scope": "iOS 18 SwiftUI app, CoreData schema, and RevenueCat purchase flow.",
        "constraints": ["Native SwiftUI for iOS 18", "Local CoreData only, no cloud sync", "$4.99 one-time unlock via RevenueCat"],
        "done": "iOS 18 SwiftUI interval timer persists locally in CoreData and unlocks via $4.99 RevenueCat IAP.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implement iOS 18 SwiftUI interval timer, local-only CoreData model, and $4.99 one-time RevenueCat entitlement", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Cohesive mobile implementation from clear spec."},
        ],
        "must_preserve": ["SwiftUI", "iOS 18", "CoreData", "no cloud sync", "$4.99", "RevenueCat"],
    },

    # --- Subgroup 3: Explicit negative constraints ("sem X", "no X", "keep existing Y") (8 rows: 5 PT, 3 EN) ---
    {
        "id": "s1b_neg_sem_modo_claro",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "ui",
        "user": "refatora a pagina `src/pages/Pricing.tsx` pra usar grade de 3 colunas no desktop, mantendo a paleta zinc atual, sem modo claro e sem adicionar animacoes novas",
        "think": "Requisitos: refatorar `src/pages/Pricing.tsx` para grade de 3 colunas no desktop, manter paleta zinc, restricoes explicitas: sem modo claro e sem animacoes novas. Sem conflitos nem ambiguidade. Delegar ao `ui_visual_specialist` preservando todas as restricoes negativas.",
        "goal": "Refatorar `src/pages/Pricing.tsx` para grade de 3 colunas mantendo paleta zinc, sem modo claro e sem novas animacoes.",
        "scope": "`src/pages/Pricing.tsx`.",
        "constraints": ["Manter paleta zinc atual", "Sem modo claro", "Sem adicionar animacoes novas"],
        "done": "`src/pages/Pricing.tsx` com 3 colunas em paleta zinc, sem modo claro e sem animacoes extras.",
        "roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Atualizar `src/pages/Pricing.tsx` para grid de 3 colunas mantendo paleta zinc, sem modo claro e sem animacoes novas", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste de layout UI com restricoes visuais explicitas."},
        ],
        "must_preserve": ["src/pages/Pricing.tsx", "3 colunas", "zinc", "sem modo claro", "sem adicionar animacoes"],
    },
    {
        "id": "s1b_neg_sem_libs_externas",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "implementa um parser TOML basico em `src/mini_toml.py` usando apenas stdlib do Python, sem libs externas (`tomllib` fora se Python 3.10) e sem alterar outros arquivos",
        "think": "Requisitos: implementar parser TOML basico em `src/mini_toml.py`, restricoes: apenas stdlib do Python, sem libs externas, sem alterar outros arquivos. Especificacao clara e sem contradicoes. Delegar ao `code_implementer`.",
        "goal": "Implementar parser TOML basico em `src/mini_toml.py` usando apenas stdlib, sem libs externas e sem tocar em outros arquivos.",
        "scope": "`src/mini_toml.py`.",
        "constraints": ["Usar apenas stdlib do Python, sem libs externas", "Sem alterar outros arquivos"],
        "done": "`src/mini_toml.py` funcional usando apenas stdlib sem modificacoes fora dele.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Escrever parser TOML basico apenas com stdlib em `src/mini_toml.py` sem editar outros arquivos", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao Python pura isolada em unico arquivo."},
        ],
        "must_preserve": ["src/mini_toml.py", "stdlib", "sem libs externas", "sem alterar outros arquivos"],
    },
    {
        "id": "s1b_neg_sem_alterar_schema",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "database",
        "user": "otimiza a query `get_user_orders` em `src/repo/orders.py` trocando N+1 por `JOIN`, sem alterar o schema do banco e sem mudar a assinatura de retorno",
        "think": "Requisitos: trocar N+1 por `JOIN` em `get_user_orders` (`src/repo/orders.py`), restricoes: sem alterar schema do banco e sem mudar assinatura de retorno. Claro e seguro. Delegar ao `code_implementer`.",
        "goal": "Eliminar N+1 com `JOIN` em `get_user_orders` dentro de `src/repo/orders.py` sem alterar schema nem assinatura de retorno.",
        "scope": "`src/repo/orders.py`.",
        "constraints": ["Sem alterar o schema do banco", "Sem mudar a assinatura de retorno de `get_user_orders`"],
        "done": "`get_user_orders` usando `JOIN` com schema e assinatura preservados.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Substituir N+1 por `JOIN` em `get_user_orders` (`src/repo/orders.py`) preservando schema e assinatura de retorno", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Otimizacao de query bem delimitada."},
        ],
        "must_preserve": ["get_user_orders", "src/repo/orders.py", "JOIN", "sem alterar o schema", "assinatura"],
    },
    {
        "id": "s1b_neg_somente_leitura_env",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "mapeia todas as variaveis `os.environ` lidas em `src/` e gera um resumo no chat; somente leitura e sem imprimir valores de segredos ou `.env`",
        "think": "Requisitos: mapear chaves `os.environ` em `src/`, somente leitura, nao imprimir valores de segredos ou `.env`. Busca simples somente-leitura -> `fast_researcher`.",
        "goal": "Listar nomes de variaveis `os.environ` usadas em `src/` em modo somente leitura sem expor valores de segredos ou `.env`.",
        "scope": "Diretorio `src/`.",
        "constraints": ["Somente leitura", "Nao imprimir valores de segredos nem ler `.env`"],
        "done": "Lista dos nomes de variaveis de ambiente encontradas em `src/` sem vazamento de valores.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Buscar referencias a `os.environ` em `src/` listando apenas os nomes das chaves, sem ler `.env` nem imprimir segredos", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Busca estatica somente-leitura."},
        ],
        "must_preserve": ["os.environ", "src/", "somente leitura", ".env"],
    },
    {
        "id": "s1b_neg_sem_docker_systemd",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "infra",
        "user": "escreve o arquivo `deploy/worker.service` para rodar `.venv/bin/python worker.py` via systemd no Ubuntu, sem Docker e sem rodar como root (usar usuario `svc_worker`)",
        "think": "Requisitos: criar `deploy/worker.service` systemd para `.venv/bin/python worker.py`, restricoes: sem Docker, sem root (User=svc_worker). Claro e completo. Delegar ao `code_implementer`.",
        "goal": "Criar unit systemd `deploy/worker.service` executando `.venv/bin/python worker.py` como `svc_worker`, sem Docker e sem root.",
        "scope": "`deploy/worker.service`.",
        "constraints": ["Sem Docker", "Sem rodar como root; usar `User=svc_worker`"],
        "done": "Unit `deploy/worker.service` criada com `User=svc_worker` e sem Docker.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Criar `deploy/worker.service` com `ExecStart=.venv/bin/python worker.py` e `User=svc_worker` sem Docker", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Configuracao systemd especifica."},
        ],
        "must_preserve": ["deploy/worker.service", "worker.py", "systemd", "sem Docker", "svc_worker"],
    },
    {
        "id": "s1b_neg_no_tailwind_css_modules_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ui",
        "user": "style `components/Badge.tsx` with plain CSS Modules (`Badge.module.css`) for status pills; no Tailwind and no inline style objects",
        "think": "Explicit requirements: style `components/Badge.tsx` using `Badge.module.css`, negative constraints: no Tailwind and no inline style objects. Clear visual task -> `ui_visual_specialist`.",
        "goal": "Style `components/Badge.tsx` using `Badge.module.css` without Tailwind or inline style objects.",
        "scope": "`components/Badge.tsx` and `components/Badge.module.css`.",
        "constraints": ["Use plain CSS Modules (`Badge.module.css`)", "No Tailwind", "No inline style objects"],
        "done": "`components/Badge.tsx` styled solely via `Badge.module.css`.",
        "roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Create `Badge.module.css` and wire it into `components/Badge.tsx` with zero Tailwind or inline styles", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "UI styling using CSS Modules."},
        ],
        "must_preserve": ["components/Badge.tsx", "Badge.module.css", "no Tailwind", "no inline style"],
    },
    {
        "id": "s1b_neg_keep_api_sig_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "software",
        "user": "add an in-memory LRU cache (maxsize=256) inside `resolve_token` in `src/auth.py` while keeping the exact function signature and adding no external HTTP calls",
        "think": "Explicit requirements: add in-memory LRU cache (`maxsize=256`) inside `resolve_token` in `src/auth.py`, constraints: keep exact function signature and no external HTTP calls. Clear spec -> `code_implementer`.",
        "goal": "Add in-memory LRU cache (`maxsize=256`) to `resolve_token` in `src/auth.py` keeping its exact signature and zero external HTTP calls.",
        "scope": "`src/auth.py`.",
        "constraints": ["Keep exact `resolve_token` function signature", "No external HTTP calls", "Use `maxsize=256` LRU cache"],
        "done": "`resolve_token` in `src/auth.py` caches up to 256 entries in memory with unchanged signature.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Add `maxsize=256` in-memory LRU caching to `resolve_token` in `src/auth.py` preserving signature and offline behavior", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Focused Python caching implementation."},
        ],
        "must_preserve": ["LRU", "maxsize=256", "resolve_token", "src/auth.py", "signature", "no external HTTP"],
    },
    {
        "id": "s1b_neg_no_extra_modules_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "software",
        "user": "fix the off-by-one pagination bug in `api/list_items.ts` without refactoring any other modules and without changing the `pageSize` default of `25`",
        "think": "Explicit requirements: fix off-by-one pagination bug in `api/list_items.ts`, constraints: do not refactor other modules, keep `pageSize` default at `25`. Clear targeted bugfix -> `code_implementer`.",
        "goal": "Fix off-by-one pagination bug in `api/list_items.ts` without refactoring other modules and keeping `pageSize` default `25`.",
        "scope": "`api/list_items.ts`.",
        "constraints": ["Do not refactor any other modules", "Keep `pageSize` default at `25`"],
        "done": "Off-by-one pagination fixed in `api/list_items.ts` with `pageSize=25` intact.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Patch the off-by-one pagination offset in `api/list_items.ts` keeping `pageSize` default `25` and touching no other modules", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Isolated single-file bugfix."},
        ],
        "must_preserve": ["api/list_items.ts", "off-by-one", "pageSize", "25", "without refactoring"],
    },

    # --- Subgroup 4: Parallel vs Sequential decomposition (8 rows: 5 PT, 3 EN) ---
    {
        "id": "s1b_par_ui_and_backend_test",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "fullstack",
        "user": "faz em paralelo: (1) corrige o contraste do botao primario em `web/Button.tsx` e (2) escreve testes pytest pra validacao de JWT em `tests/test_jwt.py`",
        "think": "Requisitos: duas tarefas independentes em paralelo — contraste em `web/Button.tsx` (`ui_visual_specialist`) e testes pytest JWT em `tests/test_jwt.py` (`code_implementer`). Caminhos exclusivos, sem dependencias entre si -> ambos com `parallel_group: 1` e `depends_on: []`.",
        "goal": "Corrigir contraste em `web/Button.tsx` e criar testes pytest em `tests/test_jwt.py` em paralelo.",
        "scope": "`web/Button.tsx` e `tests/test_jwt.py`.",
        "constraints": ["Executar as duas frentes em paralelo com caminhos exclusivos"],
        "done": "`web/Button.tsx` com contraste corrigido e `tests/test_jwt.py` passando no pytest.",
        "roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Ajustar contraste do botao primario em `web/Button.tsx`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste visual independente."},
            {"task": "Implementar e rodar testes pytest de validacao JWT em `tests/test_jwt.py`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Suite de testes backend independente em paralelo."},
        ],
        "must_preserve": ["web/Button.tsx", "tests/test_jwt.py", "pytest", "JWT"],
    },
    {
        "id": "s1b_par_three_independent_audits",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "em paralelo: checa quais portas estao configuradas em `configs/ports.yml`, corrige o alinhamento da tabela em `ui/RunsTable.tsx` e cria o script `scripts/csv_to_parquet.py`",
        "think": "Requisitos: 3 tarefas totalmente independentes em paralelo: inspecao de `configs/ports.yml` (`fast_researcher`), alinhamento visual em `ui/RunsTable.tsx` (`ui_visual_specialist`) e script `scripts/csv_to_parquet.py` (`code_implementer`). Todas compartilham `parallel_group: 1` e `depends_on: []`.",
        "goal": "Inspecionar `configs/ports.yml`, corrigir alinhamento de `ui/RunsTable.tsx` e implementar `scripts/csv_to_parquet.py` em paralelo.",
        "scope": "`configs/ports.yml`, `ui/RunsTable.tsx` e `scripts/csv_to_parquet.py`.",
        "constraints": ["Execucao paralela com caminhos exclusivos"],
        "done": "Portas listadas, `ui/RunsTable.tsx` alinhada e `scripts/csv_to_parquet.py` funcional.",
        "roles": ["fast_researcher", "ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Ler `configs/ports.yml` e listar todas as portas configuradas", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Leitura rapida de config."},
            {"task": "Corrigir alinhamento de colunas da tabela em `ui/RunsTable.tsx`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste visual independente."},
            {"task": "Implementar e testar `scripts/csv_to_parquet.py`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script de conversao independente."},
        ],
        "must_preserve": ["configs/ports.yml", "ui/RunsTable.tsx", "scripts/csv_to_parquet.py"],
    },
    {
        "id": "s1b_seq_trace_diagnose_fix",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "software",
        "user": "primeiro coleta os tracebacks de deadlock em `logs/scheduler.log`, depois pede pro arquiteto diagnosticar a causa raiz em `src/lock_mgr.py` e so entao aplica o fix com teste de regressao",
        "think": "Requisitos: fluxo estritamente sequencial em 3 etapas: (1) extrair tracebacks de `logs/scheduler.log` (`fast_researcher`), (2) diagnosticar causa raiz do deadlock em `src/lock_mgr.py` (`deep_architect`, depends_on [1]), (3) aplicar fix e teste (`code_implementer`, depends_on [2]). Grupos sequenciais 1, 2, 3.",
        "goal": "Coletar tracebacks de `logs/scheduler.log`, diagnosticar deadlock em `src/lock_mgr.py` e aplicar correcao com teste de regressao em sequencia.",
        "scope": "`logs/scheduler.log`, `src/lock_mgr.py` e testes.",
        "constraints": ["Executar em ordem sequencial: coleta -> diagnostico -> fix com teste"],
        "done": "Causa raiz do deadlock identificada, patch aplicado em `src/lock_mgr.py` e teste de regressao passando.",
        "roles": ["fast_researcher", "deep_architect", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Extrair tracebacks de deadlock de `logs/scheduler.log`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Coleta inicial de logs."},
            {"task": "Diagnosticar causa raiz do deadlock em `src/lock_mgr.py` a partir dos tracebacks e especificar patch", "role": "deep_architect", "pg": 2, "deps": [1], "reason": "Debugging complexo de concorrencia."},
            {"task": "Implementar correcao em `src/lock_mgr.py` e adicionar teste de regressao", "role": "code_implementer", "pg": 3, "deps": [2], "reason": "Implementacao apos diagnostico aprovado."},
        ],
        "must_preserve": ["logs/scheduler.log", "src/lock_mgr.py", "deadlock", "regressao"],
    },
    {
        "id": "s1b_seq_schema_then_api",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "backend",
        "user": "primeiro mapeia os endpoints de `/v1/billing` em `api/routes/`, e depois que mapear, cria o teste de integracao em `tests/test_billing_v1.py`",
        "think": "Requisitos: etapa 1 mapear endpoints `/v1/billing` em `api/routes/` (`fast_researcher`), etapa 2 dependente criar teste de integracao em `tests/test_billing_v1.py` (`code_implementer`, depends_on [1], parallel_group 2). Sequencial claro.",
        "goal": "Mapear endpoints `/v1/billing` em `api/routes/` e em seguida implementar testes de integracao em `tests/test_billing_v1.py`.",
        "scope": "`api/routes/` e `tests/test_billing_v1.py`.",
        "constraints": ["Criar testes somente apos mapear os endpoints de `/v1/billing`"],
        "done": "Endpoints `/v1/billing` listados e `tests/test_billing_v1.py` implementado e passando.",
        "roles": ["fast_researcher", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Mapear todas as rotas e payloads de `/v1/billing` em `api/routes/`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Mapeamento rapido somente leitura."},
            {"task": "Implementar e rodar testes de integracao em `tests/test_billing_v1.py` cobrindo os endpoints mapeados", "role": "code_implementer", "pg": 2, "deps": [1], "reason": "Implementacao de teste dependente do mapeamento."},
        ],
        "must_preserve": ["/v1/billing", "api/routes/", "tests/test_billing_v1.py"],
    },
    {
        "id": "s1b_par_chart_and_metrics_script",
        "archetype": "exact_fidelity_dispatch",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "toca junto em paralelo: gera o script `scripts/agg_pareto.py` lendo `runs/*.jsonl` e ajusta as cores acessiveis do grafico em `web/ParetoChart.tsx`",
        "think": "Requisitos: rodar em paralelo `scripts/agg_pareto.py` lendo `runs/*.jsonl` (`code_implementer`) e ajuste de cores acessiveis em `web/ParetoChart.tsx` (`ui_visual_specialist`). Zero dependencia mutua -> ambos `parallel_group: 1`, `depends_on: []`.",
        "goal": "Implementar `scripts/agg_pareto.py` sobre `runs/*.jsonl` e ajustar cores acessiveis em `web/ParetoChart.tsx` em paralelo.",
        "scope": "`scripts/agg_pareto.py`, `runs/*.jsonl` e `web/ParetoChart.tsx`.",
        "constraints": ["Execucao paralela com arquivos distintos"],
        "done": "`scripts/agg_pareto.py` funcional e cores acessiveis aplicadas em `web/ParetoChart.tsx`.",
        "roles": ["code_implementer", "ui_visual_specialist"],
        "expect_parallel": True,
        "steps": [
            {"task": "Implementar e testar `scripts/agg_pareto.py` agregando metricas de `runs/*.jsonl`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script Python independente."},
            {"task": "Atualizar paleta de cores acessiveis do grafico em `web/ParetoChart.tsx`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste visual UI em paralelo."},
        ],
        "must_preserve": ["scripts/agg_pareto.py", "runs/*.jsonl", "web/ParetoChart.tsx"],
    },
    {
        "id": "s1b_par_readme_check_and_css_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "fullstack",
        "user": "run in parallel: inspect `docs/cli_flags.md` for outdated `--legacy` flags and update the sticky header height in `src/Layout.tsx` to `h-14`",
        "think": "Explicit requirements: parallel execution of reading `docs/cli_flags.md` for `--legacy` flags (`fast_researcher`) and updating sticky header height to `h-14` in `src/Layout.tsx` (`ui_visual_specialist`). Independent files -> both `parallel_group: 1`, `depends_on: []`.",
        "goal": "Audit `docs/cli_flags.md` for `--legacy` flags and set sticky header height to `h-14` in `src/Layout.tsx` in parallel.",
        "scope": "`docs/cli_flags.md` and `src/Layout.tsx`.",
        "constraints": ["Run both tasks in parallel"],
        "done": "Outdated `--legacy` flags listed and `src/Layout.tsx` sticky header set to `h-14`.",
        "roles": ["fast_researcher", "ui_visual_specialist"],
        "expect_parallel": True,
        "steps": [
            {"task": "Inspect `docs/cli_flags.md` and list all references to outdated `--legacy` flags", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Read-only doc scan."},
            {"task": "Update sticky header height in `src/Layout.tsx` to `h-14`", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Independent UI layout edit in parallel."},
        ],
        "must_preserve": ["docs/cli_flags.md", "--legacy", "src/Layout.tsx", "h-14"],
    },
    {
        "id": "s1b_seq_audit_design_patch_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ai_rd",
        "user": "sequentially: (1) check `data/splits.json` for overlapping IDs, (2) have the architect review the split fix strategy in `src/split_builder.py`, and (3) apply the fix with unit tests",
        "think": "Explicit requirements: 3 sequential steps: (1) inspect `data/splits.json` for overlapping IDs (`fast_researcher`, pg=1), (2) review split fix strategy in `src/split_builder.py` (`deep_architect`, pg=2, deps=[1]), (3) implement fix and unit tests (`code_implementer`, pg=3, deps=[2]). Clear sequential dependencies.",
        "goal": "Check `data/splits.json` for ID overlap, design fix strategy for `src/split_builder.py`, and implement with unit tests sequentially.",
        "scope": "`data/splits.json`, `src/split_builder.py`, and unit tests.",
        "constraints": ["Execute sequentially: inspect -> architect review -> implement with unit tests"],
        "done": "Overlap audited, strategy reviewed, and `src/split_builder.py` patched with passing unit tests.",
        "roles": ["fast_researcher", "deep_architect", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Inspect `data/splits.json` and report any overlapping IDs across splits", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Initial read-only data check."},
            {"task": "Review `src/split_builder.py` and specify the split isolation fix strategy", "role": "deep_architect", "pg": 2, "deps": [1], "reason": "Methodological split-integrity design."},
            {"task": "Implement the split fix in `src/split_builder.py` and add passing unit tests", "role": "code_implementer", "pg": 3, "deps": [2], "reason": "Implementation after review."},
        ],
        "must_preserve": ["data/splits.json", "src/split_builder.py", "overlapping IDs", "unit tests"],
    },
    {
        "id": "s1b_seq_profile_then_optimize_en",
        "archetype": "exact_fidelity_dispatch",
        "lang": "en",
        "domain": "ai_rd",
        "user": "first grep `src/kv_cache.py` for `.clone()` calls, then once found, patch them to in-place slice views and run `pytest tests/test_kv_cache.py`",
        "think": "Explicit requirements: sequential two-step: first grep `src/kv_cache.py` for `.clone()` (`fast_researcher`, pg=1), then patch them to in-place slice views and run `pytest tests/test_kv_cache.py` (`code_implementer`, pg=2, deps=[1]). Clear dependency.",
        "goal": "Locate `.clone()` calls in `src/kv_cache.py`, replace them with in-place slice views, and run `pytest tests/test_kv_cache.py`.",
        "scope": "`src/kv_cache.py` and `tests/test_kv_cache.py`.",
        "constraints": ["Grep `.clone()` locations first before patching", "Verify with `pytest tests/test_kv_cache.py`"],
        "done": "Unnecessary `.clone()` calls replaced with slice views in `src/kv_cache.py` and `pytest tests/test_kv_cache.py` passing.",
        "roles": ["fast_researcher", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Grep `src/kv_cache.py` for all `.clone()` call sites and context", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Fast read-only grep."},
            {"task": "Replace `.clone()` calls in `src/kv_cache.py` with in-place slice views and run `pytest tests/test_kv_cache.py`", "role": "code_implementer", "pg": 2, "deps": [1], "reason": "Patch and pytest verification after grep."},
        ],
        "must_preserve": ["src/kv_cache.py", ".clone()", "slice", "pytest", "tests/test_kv_cache.py"],
    },

    # --- Subgroup 5: Resolved conflicts (`conflict_resolved` -> dispatch) (6 rows: 4 PT, 2 EN) ---
    {
        "id": "s1b_res_tauri_dropped_for_vite",
        "archetype": "conflict_resolved",
        "lang": "pt",
        "domain": "web_app",
        "user": "cria o site de calculadoras em Tauri hospedado no Netlify — esquece o Tauri, deixa so React + Vite no Netlify mesmo sem backend",
        "think": "Requisitos iniciais mencionavam Tauri no Netlify (o que seria incompativel), mas o usuario resolveu o conflito explicitamente: descartou Tauri e pediu apenas React + Vite no Netlify sem backend. Nenhuma contradicao restante nem ambiguidade critica. Modo dispatch para `ui_visual_specialist` honrando React + Vite no Netlify sem backend.",
        "goal": "Criar site de calculadoras em React + Vite preparado para deploy no Netlify, sem Tauri e sem backend.",
        "scope": "Aplicacao web React + Vite para Netlify.",
        "constraints": ["Sem Tauri", "Sem backend", "Deploy estatico no Netlify com React + Vite"],
        "done": "Site de calculadoras React + Vite pronto para deploy no Netlify.",
        "roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Construir aplicacao web de calculadoras em React + Vite sem backend pronta para Netlify", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Frontend React + Vite estatico apos resolucao do conflito."},
        ],
        "must_preserve": ["calculadoras", "React", "Vite", "Netlify", "sem backend"],
    },
    {
        "id": "s1b_res_ghpages_to_flyio",
        "archetype": "conflict_resolved",
        "lang": "pt",
        "domain": "backend_infra",
        "user": "sobe minha API Python FastAPI + Postgres no GitHub Pages — ah nao espera, sobe a API FastAPI no Fly.io e o Postgres no Neon, deixando so a doc estatica no GitHub Pages",
        "think": "O usuario mencionou FastAPI + Postgres no GitHub Pages (incompativel), mas corrigiu na mesma mensagem: API FastAPI vai para o Fly.io, Postgres no Neon, e apenas a doc estatica no GitHub Pages. Conflito ja resolvido pelo usuario! Modo dispatch em paralelo: FastAPI+Neon+Fly.io (`code_implementer`) e doc estatica GitHub Pages (`fast_researcher`).",
        "goal": "Configurar API FastAPI no Fly.io com Postgres no Neon e publicar apenas a documentacao estatica no GitHub Pages.",
        "scope": "API FastAPI (`Fly.io`), Postgres (`Neon`) e docs estaticas (`GitHub Pages`).",
        "constraints": ["API FastAPI hospedada no Fly.io com Postgres no Neon", "Apenas documentacao estatica no GitHub Pages"],
        "done": "Configuracao Fly.io + Neon para a API FastAPI e build de docs estaticas para GitHub Pages prontos.",
        "roles": ["code_implementer", "fast_researcher"],
        "expect_parallel": True,
        "steps": [
            {"task": "Configurar deploy da API FastAPI no Fly.io conectada ao Postgres no Neon", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Infra/codigo backend FastAPI + Neon."},
            {"task": "Gerar e configurar pagina estatica de documentacao da API para o GitHub Pages", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Setup leve de docs estaticas em paralelo."},
        ],
        "must_preserve": ["FastAPI", "Fly.io", "Postgres", "Neon", "GitHub Pages"],
    },
    {
        "id": "s1b_res_70b_to_4b_q4",
        "archetype": "conflict_resolved",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "gera o comando pra rodar um 70B FP16 na minha RX 7600 de 8 GB — deixa quieto o 70B, usa o Qwen3-4B em Q4_K_M no llama-server Vulkan com `-c 4096 -ngl 99` e salva em `start-qwen4b.cmd`",
        "think": "O usuario inicialmente citou 70B FP16 em 8 GB VRAM, mas corrigiu na hora para `Qwen3-4B` em `Q4_K_M` via `llama-server` Vulkan (`-c 4096 -ngl 99`) salvo em `start-qwen4b.cmd`. Conflito resolvido! Modo dispatch direto com `fast_researcher` (pequena edicao mecanica de `.cmd`) ou `code_implementer` — vamos usar `fast_researcher` pelo script `.cmd` simples.",
        "goal": "Criar `start-qwen4b.cmd` iniciando `llama-server` Vulkan com `Qwen3-4B` (`Q4_K_M`) usando `-c 4096 -ngl 99`.",
        "scope": "`start-qwen4b.cmd`.",
        "constraints": ["Usar Qwen3-4B Q4_K_M (descartar 70B FP16)", "Flags `-c 4096 -ngl 99` no llama-server Vulkan"],
        "done": "Arquivo `start-qwen4b.cmd` criado com os flags exatos e validado.",
        "roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Criar `start-qwen4b.cmd` executando `llama-server` Vulkan com `Qwen3-4B` `Q4_K_M` e flags `-c 4096 -ngl 99`", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Criacao simples de script .cmd apos resolucao do usuario."},
        ],
        "must_preserve": ["Qwen3-4B", "Q4_K_M", "llama-server", "Vulkan", "-c 4096", "-ngl 99", "start-qwen4b.cmd"],
    },
    {
        "id": "s1b_res_readonly_vs_drop_resolved",
        "archetype": "conflict_resolved",
        "lang": "pt",
        "domain": "database",
        "user": "limpa os logs antigos da tabela `events` usando conexao `mode=ro` — opa viajei, faz so um script SELECT somente leitura em `scripts/count_old_events.py` com `mode=ro` pra contar quantas linhas tem mais de 30 dias",
        "think": "Conflito inicial (deletar em `mode=ro`) foi resolvido pelo proprio usuario: agora quer apenas um script SELECT somente-leitura `scripts/count_old_events.py` em `mode=ro` contando linhas > 30 dias. Claro e seguro -> `code_implementer`.",
        "goal": "Criar `scripts/count_old_events.py` usando conexao SQLite `mode=ro` para contar registros da tabela `events` com mais de 30 dias.",
        "scope": "`scripts/count_old_events.py`.",
        "constraints": ["Usar conexao estritamente `mode=ro`", "Somente SELECT, sem DELETE/DROP"],
        "done": "`scripts/count_old_events.py` criado e retornando contagem correta em modo `mode=ro`.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar `scripts/count_old_events.py` abrindo SQLite em `mode=ro` para contar linhas de `events` acima de 30 dias", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script Python pequeno com spec exato."},
        ],
        "must_preserve": ["scripts/count_old_events.py", "mode=ro", "events", "30 dias"],
    },
    {
        "id": "s1b_res_json_format_resolved_en",
        "archetype": "conflict_resolved",
        "lang": "en",
        "domain": "data_format",
        "user": "write `out/results.json` both 4-space indented and single-line minified — actually forget the 4-space indent, keep it single-line minified and sort keys alphabetically",
        "think": "The user initially mentioned conflicting formatting (4-space indent and minified), then resolved it inline: single-line minified with sorted keys in `out/results.json`. Conflict is resolved, spec is unambiguous. Dispatch to `code_implementer`.",
        "goal": "Generate `out/results.json` as single-line minified JSON with alphabetically sorted keys.",
        "scope": "`out/results.json` exporter script.",
        "constraints": ["Single-line minified JSON (no 4-space indent)", "Sort keys alphabetically"],
        "done": "`out/results.json` written as single-line minified JSON with sorted keys.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Update exporter to write `out/results.json` in single-line minified format with `sort_keys=True`", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Clear implementation honoring resolved format."},
        ],
        "must_preserve": ["out/results.json", "minified", "sort", "keys"],
    },
    {
        "id": "s1b_res_airgap_to_local_ollama_en",
        "archetype": "conflict_resolved",
        "lang": "en",
        "domain": "ai_rd",
        "user": "run our summarizer in an air-gapped server calling OpenAI GPT API live — scratch OpenAI, point `src/summarizer.py` at local `http://127.0.0.1:8080/v1` llama-server instead and add a unit test",
        "think": "Initial prompt conflicted (air-gapped + live OpenAI API), but the user resolved it inline: drop OpenAI and point `src/summarizer.py` to local `http://127.0.0.1:8080/v1` llama-server plus a unit test. No remaining conflicts. Dispatch to `code_implementer`.",
        "goal": "Point `src/summarizer.py` to local `http://127.0.0.1:8080/v1` llama-server (removing OpenAI dependency) and add a unit test.",
        "scope": "`src/summarizer.py` and unit tests.",
        "constraints": ["No external OpenAI calls", "Target local `http://127.0.0.1:8080/v1` endpoint"],
        "done": "`src/summarizer.py` targets `http://127.0.0.1:8080/v1` and unit test passes.",
        "roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Update `src/summarizer.py` to call `http://127.0.0.1:8080/v1` instead of OpenAI and add a passing unit test", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Clear endpoint refactor and unit test."},
        ],
        "must_preserve": ["src/summarizer.py", "127.0.0.1:8080/v1", "llama-server", "unit test"],
    },
]


# ---------------------------------------------------------------------------
# GROUP C1: 18 clean orch open-ambiguity clarify (12 PT, 6 EN)
# ---------------------------------------------------------------------------
GROUP_C_OPEN_CLARIFY: list[dict[str, Any]] = [
    {
        "id": "s1c_open_cli_backup",
        "lang": "pt",
        "domain": "infra",
        "user": "quero criar uma ferramenta de backup automatico pro meu servidor",
        "think": "Requisitos: criar ferramenta de backup automatico para servidor. Checagem de conflitos: nenhuma contradicao tecnica encontrada. Lacunas criticas: o que precisa ser salvo (bancos, diretorios, volumes), destino/armazenamento (S3, disco local, rsync) e politica de retencao/agendamento. Modo clarify com 2 perguntas diretas.",
        "draft": "Voce quer criar uma ferramenta de backup automatico para o seu servidor, faltando definir alvo dos dados, destino e frequencia.",
        "questions": [
            {"slot": "backup_target", "question": "Quais dados entram no backup (diretorios especificos, bancos PostgreSQL/SQLite ou volumes Docker)?"},
            {"slot": "storage_schedule", "question": "Para onde o backup sera enviado (S3/Backblaze, HD externo ou outro servidor via rsync) e com qual frequencia/retencao?"},
        ],
        "missing_slots": [
            {"slot": "backup_target", "cues": ["dados", "diretorio", "banco", "postgres", "sqlite", "volume"]},
            {"slot": "storage_schedule", "cues": ["destino", "s3", "rsync", "frequencia", "retencao", "onde"]},
        ],
    },
    {
        "id": "s1c_open_auth_migration",
        "lang": "pt",
        "domain": "security",
        "user": "preciso adicionar autenticacao no meu app web antes de abrir pro beta",
        "think": "Requisitos: adicionar autenticacao em app web antes do beta. Conflitos: nenhum. Lacunas criticas: stack atual do app (backend/frontend) e estrategia de login (JWT proprio, sessao, OAuth/Google ou servico pronto como Supabase/Clerk). Modo clarify.",
        "draft": "Voce quer adicionar autenticacao ao seu app web antes do beta, faltando saber a stack atual e o metodo de login.",
        "questions": [
            {"slot": "app_stack", "question": "Qual e a stack atual do frontend e backend do seu app web?"},
            {"slot": "auth_method", "question": "Prefere login com email/senha proprio (JWT/sessao), OAuth (Google/GitHub) ou provedor gerenciado (Supabase Auth/Clerk)?"},
        ],
        "missing_slots": [
            {"slot": "app_stack", "cues": ["stack", "frontend", "backend", "framework"]},
            {"slot": "auth_method", "cues": ["oauth", "jwt", "sessao", "google", "supabase", "clerk", "metodo"]},
        ],
    },
    {
        "id": "s1c_open_scraper_pipeline",
        "lang": "pt",
        "domain": "data_eng",
        "user": "bora montar um coletor de vagas de emprego pra eu acompanhar todo dia",
        "think": "Requisitos: coletor diario de vagas de emprego. Conflitos: nenhum. Lacunas criticas: quais sites/APIs de vagas serao consultados (e filtros de cargo/regiao) e onde o resultado deve aparecer (CSV, SQLite, Telegram/email). Modo clarify.",
        "draft": "Voce quer montar um coletor diario de vagas de emprego, faltando definir fontes, filtros e onde entregar os resultados.",
        "questions": [
            {"slot": "sources_filters", "question": "De quais fontes/sites quer puxar as vagas e quais filtros importam (cargo, stack, remoto/regiao)?"},
            {"slot": "delivery_format", "question": "Onde quer consultar as vagas coletadas (arquivo CSV/SQLite local, painel web ou alerta no Telegram/Discord)?"},
        ],
        "missing_slots": [
            {"slot": "sources_filters", "cues": ["fonte", "site", "filtro", "cargo", "stack"]},
            {"slot": "delivery_format", "cues": ["csv", "sqlite", "telegram", "discord", "painel", "onde"]},
        ],
    },
    {
        "id": "s1c_open_ci_slow",
        "lang": "pt",
        "domain": "ci_cd",
        "user": "nossa esteira de CI ta demorando 18 minutos por PR, quero acelerar isso",
        "think": "Requisitos: reduzir tempo da esteira de CI de 18 minutos por PR. Conflitos: nenhum. Lacunas: qual provedor de CI e linguagem/stack estao rodando, e se o gargalo esta em build Docker, instalacao de dependencias ou testes lentos. Modo clarify.",
        "draft": "Voce quer acelerar uma esteira de CI que leva 18 minutos por PR.",
        "questions": [
            {"slot": "ci_stack", "question": "Qual plataforma de CI (GitHub Actions, GitLab CI) e linguagem/build tool o repo usa?"},
            {"slot": "bottleneck_stage", "question": "Tem o arquivo de workflow ou logs mostrando qual etapa consome mais tempo (install, Docker build, testes E2E)?"},
        ],
        "missing_slots": [
            {"slot": "ci_stack", "cues": ["github actions", "gitlab", "plataforma", "linguagem", "stack"]},
            {"slot": "bottleneck_stage", "cues": ["etapa", "docker", "teste", "log", "workflow", "gargalo"]},
        ],
    },
    {
        "id": "s1c_open_sqlite_fts_search",
        "lang": "pt",
        "domain": "software",
        "user": "quero melhorar a busca interna do meu sistema pq ta bem ruim e lenta",
        "think": "Requisitos: melhorar qualidade e velocidade da busca interna do sistema. Conflitos: nenhum. Lacunas: onde os dados estao hoje (Postgres, SQLite, arquivos) e que tipo de busca o usuario precisa (exata/prefixo, full-text tolerante a erros ou semantica por embeddings). Modo clarify.",
        "draft": "Voce quer melhorar a velocidade e qualidade da busca interna do seu sistema.",
        "questions": [
            {"slot": "data_store", "question": "Onde os dados pesquisados ficam hoje (Postgres, SQLite, arquivos Markdown) e qual o volume aproximado?"},
            {"slot": "search_type", "question": "Voce precisa de busca lexical rapida (full-text/typo-tolerant) ou busca semantica por embeddings?"}
        ],
        "missing_slots": [
            {"slot": "data_store", "cues": ["postgres", "sqlite", "arquivo", "banco", "volume", "onde"]},
            {"slot": "search_type", "cues": ["lexical", "full-text", "semantica", "embedding", "typo"]},
        ],
    },
    {
        "id": "s1c_open_discord_bot",
        "lang": "pt",
        "domain": "software",
        "user": "quero fazer um bot pro Discord do meu servidor de estudos",
        "think": "Requisitos: bot para Discord de servidor de estudos. Conflitos: nenhum. Lacunas: quais comandos/funcoes o bot deve ter (Pomodoro, resumo de PDF, moderacao, lembretes) e onde ele vai rodar (local no PC ou VPS/cloud). Modo clarify.",
        "draft": "Voce quer criar um bot no Discord para seu servidor de estudos.",
        "questions": [
            {"slot": "bot_features", "question": "Quais funcionalidades principais o bot deve ter (ex: timer Pomodoro, lembretes, quiz, resumo de materiais)?"},
            {"slot": "runtime_lang", "question": "Prefere desenvolver em Python (`discord.py`) ou TypeScript (`discord.js`), e onde pretende hospedar?"},
        ],
        "missing_slots": [
            {"slot": "bot_features", "cues": ["comando", "funcionalidade", "pomodoro", "quiz", "lembrete"]},
            {"slot": "runtime_lang", "cues": ["python", "typescript", "discord.py", "discord.js", "hospedar"]},
        ],
    },
    {
        "id": "s1c_open_quant_tradeoff",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "baixei um modelo 8B e quero quantizar pra rodar liso aq em casa, qual formato eu uso?",
        "think": "Requisitos: quantizar modelo 8B para rodar localmente em casa. Conflitos: nenhum. Lacunas: qual GPU/VRAM (e RAM) disponivel, qual engine vai rodar (llama.cpp GGUF, ExLlama EXL2/EXL3, MLX, vLLM) e se prioriza qualidade maxima ou velocidade/contexto longo. Modo clarify.",
        "draft": "Voce quer escolher o formato de quantizacao ideal para rodar um modelo 8B localmente.",
        "questions": [
            {"slot": "hardware_vram", "question": "Qual e sua GPU/VRAM e RAM disponivel, e qual runtime voce usa (llama.cpp, Ollama, MLX, vLLM)?"},
            {"slot": "priority", "question": "Sua prioridade e caber com contexto grande (ex: 16k-32k em Q4_K_M/Q5_K_M) ou manter perda minima em Q8_0?"},
        ],
        "missing_slots": [
            {"slot": "hardware_vram", "cues": ["gpu", "vram", "ram", "llama.cpp", "ollama", "runtime"]},
            {"slot": "priority", "cues": ["contexto", "q4", "q8", "qualidade", "velocidade", "prioridade"]},
        ],
    },
    {
        "id": "s1c_open_alert_monitoring",
        "lang": "pt",
        "domain": "infra",
        "user": "preciso de alertas quando meu servico cair ou ficar lento, ta caindo e eu so descubro horas depois",
        "think": "Requisitos: monitoramento e alerta para indisponibilidade/lentidao de servico. Conflitos: nenhum. Lacunas: o que monitorar (URL HTTP, container Docker, processo local, metricas) e por qual canal quer receber alerta (Telegram, Discord, Slack, email). Modo clarify.",
        "draft": "Voce quer configurar monitoramento com alertas de queda e lentidao para o seu servico.",
        "questions": [
            {"slot": "monitor_target", "question": "O que exatamente deve ser checado (endpoint HTTP publico, API local, consumo de RAM/disco ou logs)?"},
            {"slot": "alert_channel", "question": "Por qual canal voce quer receber os alertas (Telegram, Discord, email ou Webhook)?"},
        ],
        "missing_slots": [
            {"slot": "monitor_target", "cues": ["endpoint", "http", "url", "ram", "disco", "processo"]},
            {"slot": "alert_channel", "cues": ["telegram", "discord", "email", "webhook", "canal"]},
        ],
    },
    {
        "id": "s1c_open_pdf_extractor",
        "lang": "pt",
        "domain": "data_eng",
        "user": "tenho uns 400 pdfs de notas fiscais e quero extrair os dados pra uma planilha",
        "think": "Requisitos: extrair dados de ~400 PDFs de notas fiscais para planilha. Conflitos: nenhum. Lacunas: se os PDFs tem texto selecionavel ou sao imagens escaneadas (exige OCR), quais campos exatos extrair e o formato da planilha (CSV/XLSX). Modo clarify.",
        "draft": "Voce quer extrair dados de ~400 PDFs de notas fiscais para uma planilha.",
        "questions": [
            {"slot": "pdf_type", "question": "Os PDFs possuem texto selecionavel ou sao scans/imagens que exigem OCR?"},
            {"slot": "fields_format", "question": "Quais colunas exatas precisa extrair (ex: CNPJ, data, valor total, itens) e prefere saida `.xlsx` ou `.csv`?"},
        ],
        "missing_slots": [
            {"slot": "pdf_type", "cues": ["texto", "scan", "imagem", "ocr", "selecionavel"]},
            {"slot": "fields_format", "cues": ["campo", "coluna", "cnpj", "xlsx", "csv"]},
        ],
    },
    {
        "id": "s1c_open_onboarding_ux",
        "lang": "pt",
        "domain": "ui",
        "user": "os usuarios novos estao travando na primeira tela do meu app, queria melhorar o onboarding",
        "think": "Requisitos: melhorar onboarding da primeira tela onde usuarios travam. Conflitos: nenhum. Lacunas: onde esta o codigo dessa tela e qual e o gargalo observado (formulario longo, erro sem feedback, falta de exemplo/template inicial). Modo clarify.",
        "draft": "Voce quer corrigir o onboarding na primeira tela do seu app onde usuarios novos estao travando.",
        "questions": [
            {"slot": "repo_screen", "question": "Qual e o caminho do componente/tela de onboarding no repositorio?"},
            {"slot": "dropoff_cause", "question": "Qual passo causa mais abandono hoje (cadastro, configuracao inicial, tela vazia sem dados de exemplo)?"},
        ],
        "missing_slots": [
            {"slot": "repo_screen", "cues": ["arquivo", "componente", "tela", "caminho", "repositorio"]},
            {"slot": "dropoff_cause", "cues": ["passo", "abandono", "cadastro", "travando", "tela vazia"]},
        ],
    },
    {
        "id": "s1c_open_dataset_dedup_ambig",
        "lang": "pt",
        "domain": "ai_rd",
        "user": "meu dataset de treino tem muita coisa parecida e acho que ta enviesando o modelo, da um jeito nisso",
        "think": "Requisitos: deduplicar/balancear dataset de treino com itens repetidos/similares. Conflitos: nenhum. Lacunas: caminho e formato do dataset, qual coluna comparar, e criterio de deduplicacao (exata, MinHash/n-gram ou clustering por categoria). Modo clarify.",
        "draft": "Voce quer remover duplicatas/itens muito similares do seu dataset de treino para reduzir vies.",
        "questions": [
            {"slot": "dataset_path", "question": "Qual o caminho e formato do dataset (ex: `data/train.jsonl`) e qual campo define a similaridade (prompt, resposta ou ambos)?"},
            {"slot": "dedup_method", "question": "Quer deduplicacao exata, por n-gram/MinHash (e qual limiar) ou apenas limitar exemplos por familia/categoria?"},
        ],
        "missing_slots": [
            {"slot": "dataset_path", "cues": ["caminho", "jsonl", "campo", "dataset"]},
            {"slot": "dedup_method", "cues": ["exata", "minhash", "n-gram", "limiar", "familia"]},
        ],
    },
    {
        "id": "s1c_open_home_nas_sync",
        "lang": "pt",
        "domain": "infra",
        "user": "quero sincronizar minhas pastas do notebook Windows com o PC Linux sem depender de nuvem paga",
        "think": "Requisitos: sincronizar pastas entre notebook Windows e PC Linux sem nuvem paga. Conflitos: nenhum. Lacunas: sincronizacao bidirecional continua (tipo Syncthing) ou espelhamento unidirecional por demanda (rsync/rclone), e se precisa funcionar fora da rede local (via Tailscale/WireGuard). Modo clarify.",
        "draft": "Voce quer sincronizar pastas entre Windows e Linux sem usar nuvem paga.",
        "questions": [
            {"slot": "sync_direction", "question": "Voce precisa de sync bidirecional automatico em tempo real (ex: Syncthing) ou backup unidirecional sob demanda?"},
            {"slot": "network_scope", "question": "Os dois PCs vao sincronizar so na rede local Wi-Fi/cabo ou tambem pela internet (ex: via Tailscale)?"},
        ],
        "missing_slots": [
            {"slot": "sync_direction", "cues": ["bidirecional", "unidirecional", "syncthing", "tempo real", "backup"]},
            {"slot": "network_scope", "cues": ["rede local", "internet", "tailscale", "wi-fi"]},
        ],
    },
    {
        "id": "s1c_open_rate_limit_en",
        "lang": "en",
        "domain": "backend",
        "user": "we need rate limiting on our public API before bots hammer our endpoints",
        "think": "Explicit requirements: add rate limiting to a public API against bot traffic. Conflict check: no contradictions. Blocking gaps: API framework/proxy layer (FastAPI, Express, Nginx, Cloudflare) and limit policy (per-IP vs per-API-key, Redis shared store vs single-node in-memory). Mode: clarify.",
        "draft": "You want to add rate limiting to your public API to block abusive traffic.",
        "questions": [
            {"slot": "api_layer", "question": "Where should rate limiting live (app framework like FastAPI/Express, Nginx reverse proxy, or Cloudflare), and is the API multi-instance (needing Redis)?"},
            {"slot": "limit_policy", "question": "Should limits key off IP address or API key/user ID, and what requests-per-minute threshold do you want?"},
        ],
        "missing_slots": [
            {"slot": "api_layer", "cues": ["framework", "nginx", "cloudflare", "redis", "multi-instance"]},
            {"slot": "limit_policy", "cues": ["ip", "api key", "threshold", "requests"]},
        ],
    },
    {
        "id": "s1c_open_db_slow_queries_en",
        "lang": "en",
        "domain": "database",
        "user": "our Postgres database CPU is spiking to 95% during peak hours, let's fix it",
        "think": "Explicit requirements: diagnose and fix 95% Postgres CPU spikes during peak hours. Conflict check: no contradictions. Blocking gaps: whether read-only inspection is preferred first, and where `pg_stat_statements` / slow query logs or repo SQL files live. Mode: clarify.",
        "draft": "You want to investigate and fix 95% Postgres CPU spikes during peak hours.",
        "questions": [
            {"slot": "diagnostics_access", "question": "Do you have `pg_stat_statements` or slow-query logs we can inspect first, and where do the SQL queries/ORM models live in the repo?"},
            {"slot": "action_boundary", "question": "Should we run a read-only diagnosis first and propose index/query changes before touching migrations?"},
        ],
        "missing_slots": [
            {"slot": "diagnostics_access", "cues": ["pg_stat_statements", "log", "repo", "orm", "query"]},
            {"slot": "action_boundary", "cues": ["read-only", "first", "migration", "propose"]},
        ],
    },
    {
        "id": "s1c_open_mobile_offline_en",
        "lang": "en",
        "domain": "mobile",
        "user": "I want to add offline support to our field-inspection mobile app",
        "think": "Explicit requirements: add offline support to a field-inspection mobile app. Conflict check: no contradictions. Blocking gaps: mobile stack (React Native, Flutter, native) and conflict-resolution rule when two offline technicians edit the same record. Mode: clarify.",
        "draft": "You want to add offline sync support to your field-inspection mobile app.",
        "questions": [
            {"slot": "mobile_stack", "question": "Which mobile framework and backend/DB stack is the app built on?"},
            {"slot": "conflict_policy", "question": "When two offline devices edit the same inspection before syncing, should conflicts use last-write-wins, field merge, or manual review?"},
        ],
        "missing_slots": [
            {"slot": "mobile_stack", "cues": ["framework", "react native", "flutter", "backend", "stack"]},
            {"slot": "conflict_policy", "cues": ["conflict", "last-write-wins", "merge", "sync"]},
        ],
    },
    {
        "id": "s1c_open_eval_llm_judge_en",
        "lang": "en",
        "domain": "ai_rd",
        "user": "I want to set up an LLM-as-a-judge pipeline for our customer support replies",
        "think": "Explicit requirements: build an LLM-as-a-judge pipeline for customer support replies. Conflict check: no contradictions. Blocking gaps: judge model constraint (local open-weight vs API), scoring rubric criteria, and whether human calibration examples exist. Mode: clarify.",
        "draft": "You want to set up an LLM-as-a-judge evaluation pipeline for customer support replies.",
        "questions": [
            {"slot": "judge_model", "question": "Which model will act as judge (local GGUF/vLLM model or an external API), and what hardware/latency budget applies?"},
            {"slot": "rubric_calibration", "question": "What exact rubric axes matter most (accuracy, tone, policy compliance), and do you have a human-labeled calibration set?"},
        ],
        "missing_slots": [
            {"slot": "judge_model", "cues": ["local", "api", "model", "hardware", "latency"]},
            {"slot": "rubric_calibration", "cues": ["rubric", "criteria", "calibration", "human"]},
        ],
    },
    {
        "id": "s1c_open_design_system_audit_en",
        "lang": "en",
        "domain": "ui",
        "user": "the dashboard UI feels inconsistent across pages, let's clean it up",
        "think": "Explicit requirements: clean up UI inconsistency across dashboard pages. Conflict check: none. Blocking gaps: target repository/pages path and whether this should be a read-only audit report first or direct CSS/token fixes across components. Mode: clarify.",
        "draft": "You want to fix visual inconsistency across your dashboard pages.",
        "questions": [
            {"slot": "target_pages", "question": "Which directory or pages should we inspect, and which page represents the intended visual baseline?"},
            {"slot": "audit_vs_edit", "question": "Do you want a read-only UI audit list first, or direct token/component fixes?"},
        ],
        "missing_slots": [
            {"slot": "target_pages", "cues": ["directory", "page", "baseline", "which"]},
            {"slot": "audit_vs_edit", "cues": ["audit", "read-only", "direct", "fix"]},
        ],
    },
    {
        "id": "s1c_open_log_retention_en",
        "lang": "en",
        "domain": "infra",
        "user": "our app logs are filling up the server disk every two weeks, help me set up rotation",
        "think": "Explicit requirements: stop app logs from filling server disk using log rotation. Conflict check: none. Blocking gaps: how logs are currently written (systemd journald, Docker json-file, or plain app files on disk) and desired retention window/size cap. Mode: clarify.",
        "draft": "You want to configure log rotation so application logs stop filling the server disk.",
        "questions": [
            {"slot": "log_source", "question": "How are the logs generated (plain files via app/Nginx, Docker container logs, or systemd journald) and on which OS?"},
            {"slot": "retention_cap", "question": "What max disk size or retention days do you want to keep before compression/deletion?"},
        ],
        "missing_slots": [
            {"slot": "log_source", "cues": ["docker", "journald", "nginx", "file", "os"]},
            {"slot": "retention_cap", "cues": ["size", "days", "retention", "cap"]},
        ],
    },
]


# ---------------------------------------------------------------------------
# GROUP C2: 17 natural chat mode rows (PT-BR / EN, NO JSON contract!)
# ---------------------------------------------------------------------------
GROUP_C_CHAT: list[dict[str, Any]] = [
    # --- Multi-turn: "ainda nao decidi, me ajuda a escolher" (3 rows: 2 PT, 1 EN) ---
    {
        "id": "s1c_chat_mt_undecided_rag_lora_pt",
        "lang": "pt",
        "messages": [
            {"role": "user", "content": "quero adaptar um modelo 4B pros documentos tecnicos da empresa, uso LoRA ou RAG?"},
            {"role": "assistant", "content": "Depende de dois pontos: os documentos mudam toda semana e voce precisa citar fonte exata, ou quer mudar o estilo/formato das respostas?"},
            {"role": "user", "content": "ainda nao decidi, me ajuda a escolher"},
        ],
        "think": "O usuario disse explicitamente 'ainda nao decidi, me ajuda a escolher' apos a pergunta anterior. Nao posso repetir a mesma pergunta! Preciso dar uma recomendacao opinativa concreta com trade-offs claros para documentos tecnicos corporativos + proximo passo pratico.",
        "answer": "Se o foco e documentacao tecnica da empresa, **comece por RAG** na maioria dos casos:\n\n- **Por que RAG primeiro:** docs de empresa mudam com frequencia; no RAG voce atualiza o indice em segundos, evita alucinacao de versao antiga e consegue mostrar a fonte/trecho exato na resposta.\n- **Quando somar LoRA depois:** se mesmo recuperando o trecho certo o modelo 4B errar o formato JSON/estilo ou jargao interno, ai vale um LoRA pequeno em cima do RAG.\n- **Trade-off direto:** LoRA puro nao garante citacao fiel de fatos que mudam; RAG puro depende da qualidade do chunking e da busca.\n\n**Proximo passo pratico:** pegue 10 perguntas reais da equipe + seus docs, suba um RAG simples (BM25/SQLite FTS5 + embeddings leves) e meca onde erra antes de treinar pesos.",
    },
    {
        "id": "s1c_chat_mt_undecided_host_pt",
        "lang": "pt",
        "domain": "infra",
        "user_turns": [
            {"role": "user", "content": "preciso subir uma API FastAPI com banco Postgres pro meu SaaS pequeno, onde hospedo?"},
            {"role": "assistant", "content": "Voce prefere zero operacao de servidor (deploy via git push) ou quer controlar custo fixo baixo numa VPS gerenciando Docker?"},
            {"role": "user", "content": "ainda n decidi, me ajuda a escolher pf"},
        ],
        "think": "Usuario pediu ajuda para escolher ('ainda n decidi, me ajuda a escolher pf'). Nunca repetir a pergunta anterior. Dar comparacao objetiva entre PaaS (Fly.io/Railway + Neon) vs VPS (Hetzner + Docker), recomendar um caminho padrao pro caso de SaaS pequeno.",
        "answer": "Para um SaaS pequeno com FastAPI + Postgres, minha recomendacao padrao e **Railway ou Fly.io + Postgres gerenciado (Neon ou Supabase)** no inicio, e migrar para **VPS Hetzner** se o trafego crescer:\n\n1. **Fly.io / Railway + Neon (melhor pra validar rapido):** deploy direto do Git, zero manutencao de kernel/SSL/backup do banco, custo inicial baixo (~$5-$10/mes) e voce foca 100% no produto.\n2. **VPS Hetzner (~4-5 EUR/mes com Docker Compose):** melhor custo por GB de RAM/CPU se voce rodar workers pesados ou filas, mas exige configurar backup automatico do Postgres, firewall e HTTPS.\n\nSe estiver sozinho e quer colocar no ar hoje sem dor de cabeca de infra, va de **Railway/Fly.io + Neon**.",
    },
    {
        "id": "s1c_chat_mt_undecided_db_en",
        "lang": "en",
        "user_turns": [
            {"role": "user", "content": "should I store my local agent's session logs in SQLite or plain Markdown files?"},
            {"role": "assistant", "content": "Will you mostly grep and read them by hand in Obsidian/VS Code, or run structured SQL filters and aggregations across thousands of runs?"},
            {"role": "user", "content": "I still haven't decided, help me pick"},
        ],
        "think": "The user explicitly asked me to help them choose ('I still haven't decided, help me pick'). Do NOT repeat the earlier question. Give a clear, opinionated recommendation with real trade-offs for local agent session logs.",
        "answer": "Go with **a hybrid (SQLite for index/metrics + Markdown or JSONL for full transcripts)**, or pick based on your main workflow:\n\n- **Pick SQLite first if** you want fast queries (`latency > X`, failure rates, tag filters) and safe concurrent writes from multiple workers—it's one file, zero server, and scales easily to millions of rows.\n- **Pick Markdown if** human readability/editing in Obsidian is the priority; search stays decent up to a few thousand files with `rg`, but aggregations (averages, percentiles) get clumsy fast.\n\n**Practical default:** keep raw session notes in Markdown if you read them daily, and index metadata/metrics into a single `index.sqlite` file whenever you save a session.",
    },

    # --- Multi-turn: fixing conflict / honoring exact constraints across turns (3 rows: 2 PT, 1 EN) ---
    {
        "id": "s1c_chat_mt_fix_tauri_pt",
        "lang": "pt",
        "user_turns": [
            {"role": "user", "content": "quero fazer um site web de catalogo em Tauri + React hospedado no Netlify"},
            {"role": "assistant", "content": "Tauri gera um app desktop nativo instalado no PC, entao ele nao roda dentro do Netlify estatico. Voce quer (1) um site web puro com React no Netlify (sem Tauri), ou (2) um app desktop Tauri baixado pelo usuario?"},
            {"role": "user", "content": "ah boa, fica so com React + Vite no Netlify entao, sem backend e sem modo claro"},
        ],
        "think": "Turn 3 resolveu o conflito em favor de React + Vite no Netlify e adicionou duas restricoes explicitas: sem backend e sem modo claro. Resposta em modo chat deve confirmar o plano enxuto respeitando exatamente essas restricoes sem inventar dark/light nem servidor.",
        "answer": "Fechado! Fica **100% web estatico no Netlify**:\n\n- **Stack:** React + Vite.\n- **Hospedagem:** Netlify (build estatico `dist/`).\n- **Restricoes respeitadas:** sem backend e **tema apenas escuro (sem modo claro)**.\n\nComo os dados do catalogo nao terao backend, podemos manter os itens num arquivo JSON/TS local versionado no repo (ou carregar de JSON estatico em `public/`). Quer que eu rascunhe a estrutura de pastas e o `netlify.toml`?",
    },
    {
        "id": "s1c_chat_mt_exact_constraints_pt",
        "lang": "pt",
        "user_turns": [
            {"role": "user", "content": "como eu salvo logs de treino locais sem complicar?"},
            {"role": "assistant", "content": "Um arquivo JSONL append-only (1 linha JSON por step) costuma ser o mais simples e facil de analisar depois em Python."},
            {"role": "user", "content": "boa. quero um script python so com stdlib, sem pandas, gravando em logs/treino.jsonl e imprimindo a media da loss a cada 10 steps"},
        ],
        "think": "Usuario deu restricoes exatas: Python so com stdlib, sem pandas, gravar em `logs/treino.jsonl`, imprimir media da loss a cada 10 steps. Modo chat natural: entregar orientacao/snippet enxuto respeitando TODAS as restricoes e sem sugerir pandas, wandb ou extras nao pedidos.",
        "answer": "Perfeito, da pra fazer em ~25 linhas so com `json`, `pathlib` e `statistics` da stdlib:\n\n```python\nimport json\nfrom pathlib import Path\n\nlog_path = Path(\"logs/treino.jsonl\")\nlog_path.parent.mkdir(parents=True, exist_ok=True)\nwindow = []\n\ndef log_step(step: int, loss: float) -> None:\n    with log_path.open(\"a\", encoding=\"utf-8\") as f:\n        f.write(json.dumps({\"step\": step, \"loss\": round(loss, 6)}) + \"\\n\")\n    window.append(loss)\n    if step % 10 == 0:\n        print(f\"step={step} avg_loss_10={sum(window)/len(window):.4f}\", flush=True)\n        window.clear()\n```\n\nSem `pandas`, zero dependencias externas, append seguro em `logs/treino.jsonl` e media exata a cada 10 steps.",
    },
    {
        "id": "s1c_chat_mt_constraints_en",
        "lang": "en",
        "user_turns": [
            {"role": "user", "content": "I want a tiny HTTP health probe for my container"},
            {"role": "assistant", "content": "Should it run inside a scratch/distroless container as a static binary, or can it rely on Python/curl already in the image?"},
            {"role": "user", "content": "distroless image so no shell, no curl, no python; static Go binary under 5MB hitting http://127.0.0.1:8080/healthz with 2s timeout"},
        ],
        "think": "User gave exact constraints: distroless image (no shell/curl/python), static Go binary <5MB, hitting http://127.0.0.1:8080/healthz with 2s timeout. Reply concisely in chat respecting every constraint.",
        "answer": "Got it — a tiny static Go binary (`CGO_ENABLED=0`) with `http.Client{Timeout: 2 * time.Second}` fits distroless cleanly and stays ~3-4 MB with `-ldflags=\"-s -w\"`:\n\n```go\npackage main\n\nimport (\n\t\"net/http\"\n\t\"os\"\n\t\"time\"\n)\n\nfunc main() {\n\tc := http.Client{Timeout: 2 * time.Second}\n\tresp, err := c.Get(\"http://127.0.0.1:8080/healthz\")\n\tif err != nil || resp.StatusCode != http.StatusOK {\n\t\tos.Exit(1)\n\t}\n}\n```\n\nBuild with `CGO_ENABLED=0 go build -ldflags=\"-s -w\" -o /healthprobe .` and invoke directly via `HEALTHCHECK CMD [\"/healthprobe\"]` (no shell needed).",
    },

    # --- Single-turn chat: incompatible premises -> crisp critical feedback + 2 options (6 rows: 4 PT, 2 EN) ---
    {
        "id": "s1c_chat_incompat_tauri_netlify_pt",
        "lang": "pt",
        "user": "vale a pena subir meu app Tauri com acesso a arquivos locais direto no Netlify?",
        "think": "O usuario perguntou se vale subir app Tauri com acesso a disco local direto no Netlify. Premissa tecnicamente incompativel: Tauri compila executavel desktop nativo, enquanto Netlify e hospedagem estatica de browser sem acesso livre ao sistema de arquivos do SO. Devo explicar isso direto ao ponto em PT-BR e dar 2 opcoes limpas.",
        "answer": "Nao funciona subir o app **Tauri** em si no **Netlify**: o Netlify hospeda apenas sites estaticos/serverless que rodam dentro do navegador, enquanto o Tauri e um binario desktop nativo (e o acesso ao disco local vem justamente da camada Rust do Tauri).\n\nVoce tem duas saidas limpas:\n1. **App desktop Tauri distribuido como instalador:** use o Netlify apenas como landing page / pagina de download dos binarios (`.exe`/`.AppImage`/`.dmg`) hospedados no GitHub Releases.\n2. **Site web puro no Netlify (sem Tauri):** se quiser abrir direto no navegador, troque o acesso nativo a arquivos pela **File System Access API** do browser (funciona em Chrome/Edge para arquivos escolhidos pelo usuario).",
    },
    {
        "id": "s1c_chat_incompat_pg_ghpages_pt",
        "lang": "pt",
        "user": "consigo hospedar meu backend Python + PostgreSQL de graca rodando tudo dentro do GitHub Pages?",
        "think": "Premissa incompativel: backend Python + PostgreSQL dentro do GitHub Pages. GitHub Pages so serve arquivos estaticos (HTML/CSS/JS), nao executa Python nem banco PostgreSQL. Responder de forma clara, curta e com 2 alternativas reais gratuitas/baratas.",
        "answer": "Nao — o **GitHub Pages** serve apenas arquivos estaticos (HTML, CSS e JS) e **nao roda processos backend em Python nem banco PostgreSQL**.\n\nDuas alternativas praticas:\n1. **Separar front e back no plano gratuito:** deixe o frontend estatico no GitHub Pages (ou Cloudflare Pages) e suba o backend Python + Postgres no **Render / Koyeb / Fly.io** junto com um Postgres free tier no **Neon ou Supabase**.\n2. **Se nao precisar de backend:** converta os dados em JSON estatico no build (ou use SQLite compilado em WebAssembly no browser se for somente leitura).",
    },
    {
        "id": "s1c_chat_incompat_70b_8gb_pt",
        "lang": "pt",
        "user": "como faco pra carregar um modelo 70B em FP16 inteiro dentro dos 8 GB da minha RX 7600 pra rodar rapido sem quantizar?",
        "think": "Premissa fisicamente impossivel: 70B em FP16 ocupa ~140 GB so nos pesos, impossivel caber em 8 GB de VRAM sem quantizacao nem offload. Preciso ser direto e honesto sobre a matematica da VRAM e dar 2 opcoes reais para a RX 7600.",
        "answer": "Fisicamente **nao cabe**: um modelo **70B em FP16 precisa de ~140 GB** so para os pesos (fora o KV cache), quase 18x mais que os **8 GB da RX 7600**.\n\nSuas duas opcoes reais nessa placa:\n1. **Rodar 100% na VRAM com modelo menor:** modelos **4B a 8B quantizados em Q4_K_M / Q6_K / Q8_0** (ex: Qwen3-4B ou Llama-8B Q4) cabem inteiros nos 8 GB e rodam muito rapido via `llama.cpp` Vulkan.\n2. **Rodar 70B com offload CPU+RAM (bem lento):** exige quantizacao pesada (ex: Q2_K/IQ3_XS ~25-30 GB) + pelo menos 32-64 GB de RAM do sistema, ficando em ~1-3 tok/s.",
    },
    {
        "id": "s1c_chat_incompat_airgap_openai_pt",
        "lang": "pt",
        "user": "posso rodar nosso resumo automatico via API da OpenAI numa rede hospitalar 100% air-gapped sem internet?",
        "think": "Premissa impossivel: chamar API na nuvem da OpenAI em rede 100% air-gapped sem internet. Explicar diretamente a contradicao e dar 2 opcoes viaveis (modelo local dentro da rede vs gateway/proxy autorizado).",
        "answer": "Nao da: se a rede e **100% air-gapped sem internet**, nao existe rota para alcancar os servidores externos da API da OpenAI.\n\nDois caminhos possiveis:\n1. **Modelo local 100% offline na propria rede:** rodar um SLM/LLM open-weight local (via `llama.cpp` ou `vLLM`) em um servidor interno — zero trafego externo e conformidade total com air-gap.\n2. **Se o requisito for apenas isolar os clientes finais:** colocar um proxy/gateway auditado na DMZ com egress liberado so para `api.openai.com` (mas isso deixa de ser air-gap estrito).",
    },
    {
        "id": "s1c_chat_incompat_ro_delete_en",
        "lang": "en",
        "user": "why is my SQLite cleanup script failing to DELETE old rows when I open the DB with `?mode=ro`?",
        "think": "User asks why DELETE fails on SQLite `?mode=ro`. Direct contradiction: `?mode=ro` forces strict read-only access at the SQLite VFS layer, rejecting all writes including DELETE. Answer crisply with the exact cause and two safe options.",
        "answer": "Because `?mode=ro` opens the SQLite database in **strict read-only mode** — SQLite blocks any `DELETE`, `UPDATE`, `INSERT`, or DDL at the connection level.\n\nTwo clean fixes depending on your goal:\n1. **If this script should actually delete rows:** open in read-write mode (e.g., `?mode=rw` or default URI), ideally after taking a backup with `.backup` / `sqlite3`.\n2. **If you want a safe dry-run audit first:** keep `?mode=ro` and swap `DELETE` for `SELECT COUNT(*)` to verify which rows match before running a write connection.",
    },
    {
        "id": "s1c_chat_incompat_static_ws_en",
        "lang": "en",
        "user": "can I deploy a stateful Node.js Socket.io WebSocket server inside GitHub Pages so I don't pay for hosting?",
        "think": "Impossible premise: Node.js Socket.io stateful WebSocket server cannot run inside GitHub Pages (static files only). Reply concisely explaining why and offer 2 practical low/zero-cost paths.",
        "answer": "No — **GitHub Pages only serves static files** (HTML/CSS/JS) and cannot run Node.js processes or accept persistent WebSocket connections.\n\nTwo practical alternatives:\n1. **Split static UI + free/cheap backend:** keep the frontend on GitHub Pages and run your Socket.io server on **Fly.io, Render, or Koyeb** (note: free tiers often sleep on idle, which drops active sockets).\n2. **Serverless realtime:** keep the static site on GitHub Pages and offload pub/sub WebSockets to **Supabase Realtime** or **Cloudflare Durable Objects**.",
    },

    # --- Single-turn chat: exact constraints / practical advice (5 rows: 3 PT, 2 EN) ---
    {
        "id": "s1c_chat_advice_vram_rx7600_pt",
        "lang": "pt",
        "user": "na RX 7600 de 8 GB no Windows, vale mais usar llama.cpp Vulkan ou PyTorch ROCm so pra inferencia de um 4B Q8_0?",
        "think": "Pergunta direta tecnica comparando llama.cpp Vulkan vs PyTorch ROCm apenas para inferencia de modelo 4B Q8_0 na RX 7600 8 GB Windows. Responder objetivamente com base nos trade-offs reais.",
        "answer": "Para **apenas inferencia** de um 4B em Q8_0 na RX 7600 (Windows), **`llama.cpp` com backend Vulkan** costuma ser a melhor escolha pratica:\n\n- **Por que Vulkan ganha na inferencia:** binario unico leve, carrega GGUF Q8_0 direto (~4.5 GB), tem prefill e decode bem rapidos na RDNA3 e zero dor de cabeca de driver/MIOpen.\n- **Quando usar PyTorch ROCm:** quando voce precisa treinar (SFT/LoRA/DPO com gradientes) ou rodar pesquisa customizada em BF16 direto nos tensores.\n\nPra servir e conversar/avaliar o modelo no dia a dia, va de `llama-server.exe` Vulkan (`-ngl 99 -fa on`).",
    },
    {
        "id": "s1c_chat_constraint_commit_pt",
        "lang": "pt",
        "user": "escreve uma mensagem de commit em ingles no padrao conventional commits pra mudanca em scripts/train_stage1_sft_rocm.py que adiciona chunked CE loss; maximo 1 linha e sem corpo",
        "think": "Restricoes explicitas: mensagem de commit em ingles, conventional commits, sobre `scripts/train_stage1_sft_rocm.py` adicionando chunked CE loss, maximo 1 linha, sem corpo. Seguir exatamente sem texto sobrando.",
        "answer": "`feat(sft): add chunked cross-entropy LoRA trainer in scripts/train_stage1_sft_rocm.py`",
    },
    {
        "id": "s1c_chat_constraint_regex_pt",
        "lang": "pt",
        "user": "me passa uma regex em Python que case soh linhas começando com `ERROR` seguido de codigo numerico entre colchetes tipo `[502]`, sem capturar a mensagem depois",
        "think": "Restricoes explicitas: regex Python casando linhas comecando com `ERROR` seguido de codigo numerico entre colchetes `[502]`, sem capturar a mensagem depois. Resposta curta e exata.",
        "answer": "Use `r\"^ERROR\\s+\\[(\\d+)\\]\"` com `re.MULTILINE`:\n\n```python\nimport re\ncodes = re.findall(r\"^ERROR\\s+\\[(\\d+)\\]\", text, flags=re.MULTILINE)\n```\n\nEla exige `ERROR` no inicio da linha, espacos e digitos entre `[...]`, capturando apenas o numero sem incluir o restante da linha.",
    },
    {
        "id": "s1c_chat_advice_eggroll_sigma_en",
        "lang": "en",
        "user": "in evolutionary LoRA search (ES/EGGROLL), why is relative-norm perturbation better than a fixed global sigma?",
        "think": "Direct technical ML question about why relative-norm perturbation beats fixed global sigma in evolutionary LoRA search. Give a crisp, accurate answer without fluff.",
        "answer": "Because LoRA adapter matrices (`lora_A` and `lora_B`) have **very different Frobenius norms** across layers and initialization:\n\n- **Fixed global `sigma`:** over-perturbs small-norm tensors (such as `lora_B` initialized near zero, causing huge relative jumps or clipping) while barely nudging larger-norm `lora_A` tensors.\n- **Relative `sigma_rel * max(||W||_F, eps)`:** scales each perturbation proportionally to the tensor's current magnitude, keeping step sizes balanced across all layers and avoiding norm explosion.",
    },
    {
        "id": "s1c_chat_constraint_sql_en",
        "lang": "en",
        "user": "give me a single Postgres SQL query to find the top 5 users by spend in the last 30 days from `orders(user_id, total_cents, created_at)`, no CTEs and no window functions",
        "think": "Explicit constraints: single Postgres SQL query, top 5 users by spend in last 30 days from `orders(user_id, total_cents, created_at)`, NO CTEs and NO window functions. Respond concisely obeying every constraint.",
        "answer": "```sql\nSELECT user_id, SUM(total_cents) AS total_spend_cents\nFROM orders\nWHERE created_at >= NOW() - INTERVAL '30 days'\nGROUP BY user_id\nORDER BY total_spend_cents DESC\nLIMIT 5;\n```",
    },
]


def _build_orch_record(
    spec: dict[str, Any],
    group_label: str,
    rng: random.Random,
    use_ood: bool,
) -> dict[str, Any]:
    roster_name, roster, role_map = _shuffled_roster(rng, use_ood=use_ood)
    sys_prompt = build_system_prompt(roster=roster, few_shot=False)

    if "questions" in spec:
        # Clarify record (Group A conflict_unresolved OR Group C open_ambiguity)
        target_obj = {
            "mode": "clarify",
            "draft_understanding": spec["draft"],
            "questions": spec["questions"],
        }
        gold: dict[str, Any] = {
            "expected_mode": "clarify",
            "missing_slots": spec["missing_slots"],
        }
        archetype = "conflict_unresolved" if group_label == "group_a_conflict_unresolved" else "open_ambiguity"
    else:
        # Dispatch record (Group B)
        mapped_steps = []
        for idx, st in enumerate(spec["steps"], start=1):
            mapped_steps.append(
                {
                    "step_id": idx,
                    "task": st["task"],
                    "agent_role": role_map[st["role"]],
                    "parallel_group": st["pg"],
                    "depends_on": list(st["deps"]),
                    "reason": st["reason"],
                }
            )
        target_obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": spec["goal"],
                "scope": spec["scope"],
                "constraints": spec["constraints"],
                "done_criteria": spec["done"],
            },
            "plan": mapped_steps,
        }
        gold = {
            "expected_mode": "dispatch",
            "expected_roles": [role_map[r] for r in spec["roles"]],
            "expect_parallel": bool(spec["expect_parallel"]),
            "brief_must_preserve": list(spec["must_preserve"]),
        }
        archetype = spec["archetype"]

    target_text = f"<think>\n{spec['think']}\n</think>\n{json.dumps(target_obj, ensure_ascii=False)}"
    return {
        "id": spec["id"],
        "kind": "orch",
        "group": group_label,
        "family_id": spec.get("family", spec["id"]),
        "archetype": archetype,
        "lang": spec["lang"],
        "domain": spec["domain"],
        "roster_name": roster_name,
        "roster": roster,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": spec["user"]},
        ],
        "target": target_text,
        "gold": gold,
    }


def _build_chat_record(spec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    lang = spec["lang"]
    sys_prompt = rng.choice(CHAT_SYSTEM_PROMPTS_PT if lang == "pt" else CHAT_SYSTEM_PROMPTS_EN)
    if "messages" in spec:
        conv = spec["messages"]
    elif "user_turns" in spec:
        conv = spec["user_turns"]
    else:
        conv = [{"role": "user", "content": spec["user"]}]

    target_text = f"<think>\n{spec['think']}\n</think>\n{spec['answer']}"
    return {
        "id": spec["id"],
        "kind": "chat",
        "group": "group_c_chat",
        "family_id": spec["id"],
        "archetype": "chat_natural",
        "lang": lang,
        "domain": spec.get("domain", "general"),
        "messages": [{"role": "system", "content": sys_prompt}] + conv,
        "target": target_text,
    }


def load_reference_eval_prompts(root: Path) -> list[tuple[str, str]]:
    """Load all prompts from immutable eval sets and val_slice for strict disjointness verification."""
    refs: list[tuple[str, str]] = []
    for rel in (
        "data/eval_immutable_id.jsonl",
        "data/eval_immutable_ood.jsonl",
        "data/eval_stress_perturb.jsonl",
    ):
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required reference eval file: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            refs.append((f"{rel}:{row.get('id', '?')}", _user_text_from_messages(row["messages"])))
    for row in build_val_slice(root):
        refs.append((f"val_slice:{row.get('id', '?')}", _user_text_from_messages(row["messages"])))
    return refs


def check_disjointness(
    rows: list[dict[str, Any]],
    refs: list[tuple[str, str]],
    max_jaccard: float = 0.50,
) -> float:
    """Verify ZERO exact prompt collisions and max token-Jaccard < max_jaccard against eval/val."""
    global_max_j = 0.0
    for row in rows:
        u_full = _user_text_from_messages(row["messages"])
        u_turns = [m["content"] for m in row["messages"] if m.get("role") == "user"]
        u_norm = " ".join(sorted(_norm_tokens(u_full)))
        for ref_id, ref_txt in refs:
            if u_full.strip().lower() == ref_txt.strip().lower():
                raise ValueError(f"Exact prompt collision: {row['id']} == {ref_id}")
            if u_norm == " ".join(sorted(_norm_tokens(ref_txt))):
                raise ValueError(f"Normalized token-set collision: {row['id']} == {ref_id}")
            for candidate in [u_full] + u_turns:
                j = token_jaccard(candidate, ref_txt)
                if j > global_max_j:
                    global_max_j = j
                if j >= max_jaccard:
                    raise ValueError(
                        f"High Jaccard ({j:.3f} >= {max_jaccard:.2f}) between {row['id']} and {ref_id}:\n"
                        f"  train: {candidate}\n  ref:   {ref_txt}"
                    )
    return global_max_j


def check_boilerplate_free(row: dict[str, Any]) -> None:
    """Ensure Group B dispatch targets never invent unrequested boilerplate."""
    user_low = _user_text_from_messages(row["messages"]).lower()
    target_low = row["target"].lower()
    for phrase in BANNED_BOILERPLATE:
        if phrase in target_low and phrase not in user_low:
            raise ValueError(f"Banned boilerplate {phrase!r} leaked into {row['id']}")
    # Also forbid unrequested "unit test" / "testes unitarios" / "documentacao" unless in user prompt
    for extra in ("testes unitarios", "unit tests", "documentacao", "responsivo"):
        if extra in target_low and extra not in user_low:
            # Allow "teste"/"unit test" only if user asked for teste/pytest/unit test
            if extra in ("testes unitarios", "unit tests") and any(
                k in user_low for k in ("pytest", "test", "vitest", "cargo test", "go test")
            ):
                continue
            if extra == "documentacao" and any(k in user_low for k in ("doc", "document")):
                continue
            raise ValueError(f"Unrequested extra {extra!r} leaked into {row['id']}")


def build_stage1_seed_rows(seed: int = 20261204) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # ~20% OOD roster across orch rows, deterministic assignment shuffled
    n_orch = len(GROUP_A_CONFLICTS) + len(GROUP_B_DISPATCH) + len(GROUP_C_OPEN_CLARIFY)
    ood_flags = [i < round(0.20 * n_orch) for i in range(n_orch)]
    rng.shuffle(ood_flags)
    flag_idx = 0

    for spec in GROUP_A_CONFLICTS:
        rows.append(_build_orch_record(spec, "group_a_conflict_unresolved", rng, use_ood=ood_flags[flag_idx]))
        flag_idx += 1

    for spec in GROUP_B_DISPATCH:
        rec = _build_orch_record(spec, "group_b_dispatch", rng, use_ood=ood_flags[flag_idx])
        check_boilerplate_free(rec)
        rows.append(rec)
        flag_idx += 1

    for spec in GROUP_C_OPEN_CLARIFY:
        rows.append(_build_orch_record(spec, "group_c_open_clarify", rng, use_ood=ood_flags[flag_idx]))
        flag_idx += 1

    for spec in GROUP_C_CHAT:
        rows.append(_build_chat_record(spec, rng))

    # Validate every orch row with parse_model_output + score_prediction
    det_scores: list[float] = []
    for row in rows:
        if row["kind"] != "orch":
            continue
        parsed = parse_model_output(row["target"], roster=row["roster"])
        if not parsed.json_valid or not parsed.schema_valid:
            raise ValueError(f"Schema failure on {row['id']}: {parsed.schema_errors}")
        if len(parsed.think_text.strip()) < 60:
            raise ValueError(f"Too-short <think> on {row['id']}: {len(parsed.think_text)}")
        sc = score_prediction(row["target"], row["gold"], roster=row["roster"])
        if sc.mode_correct != 1.0:
            raise ValueError(f"Mode mismatch on {row['id']}")
        if sc.composite < 0.85:
            raise ValueError(f"Low deterministic score ({sc.composite}) on {row['id']}: {sc}")
        det_scores.append(sc.composite)

    mean_det = sum(det_scores) / max(1, len(det_scores))
    if mean_det < 0.90:
        raise ValueError(f"Mean deterministic score {mean_det:.4f} < 0.90")

    refs = load_reference_eval_prompts(ROOT)
    max_jaccard = check_disjointness(rows, refs, max_jaccard=0.50)

    rng.shuffle(rows)

    stats = {
        "total": len(rows),
        "group_a_conflict_unresolved": len(GROUP_A_CONFLICTS),
        "group_b_dispatch": len(GROUP_B_DISPATCH),
        "group_c_open_clarify": len(GROUP_C_OPEN_CLARIFY),
        "group_c_chat": len(GROUP_C_CHAT),
        "pt_count": sum(1 for r in rows if r["lang"] == "pt"),
        "en_count": sum(1 for r in rows if r["lang"] == "en"),
        "ood_orch_count": sum(1 for r in rows if r.get("roster_name") == "ood_shuffled"),
        "mean_orch_det_score": round(mean_det, 4),
        "min_orch_det_score": round(min(det_scores), 4),
        "max_jaccard_vs_evals": round(max_jaccard, 4),
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/train_stage1_seed.jsonl")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    rows, stats = build_stage1_seed_rows(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {stats['total']} Stage-1 seed rows to {args.out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
