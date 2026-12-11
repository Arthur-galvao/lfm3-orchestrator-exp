"""Build curated 70% PT-BR / 30% EN seed dataset and zero-leakage immutable eval splits.

No proprietary LLM distillation: all examples come from domain-expert scenario families
with controlled hard negatives (short-but-clear, long-but-ambiguous, multi-turn resolution)
and deterministic linguistic perturbations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import ID_TO_OOD_ROLE, ROSTER_ID, ROSTER_OOD, build_system_prompt  # noqa: E402

# ---------------------------------------------------------------------------
# Scenario families (each has a unique family_id; splits NEVER share a family)
# ---------------------------------------------------------------------------

CLARIFY_SHORT_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "cs_finetune_method",
        "domain": "ai_rd",
        "variants_pt": [
            "quero fazer um fine tune num modelo pequeno pro meu projeto mas n sei por onde comecar",
            "to pensando em treinar um slm local pra ajudar nas minhas tarefas, oq vc recomenda?",
            "me ajuda a montar um experimento de fine-tuning aq pro meu pc",
        ],
        "variants_en": [
            "I want to fine-tune a small local model for my workflow, help me plan it",
        ],
        "draft_pt": "Voce quer planejar um fine-tuning de modelo pequeno local, mas ainda nao definiu tarefa-alvo, dados nem limite de hardware.",
        "draft_en": "You want to fine-tune a small local model, but the target task, data source, and hardware budget are not defined yet.",
        "missing_slots": [
            {"slot": "task_goal", "cues": ["tarefa", "objetivo", "foco", "task", "goal", "uso", "resolver"]},
            {"slot": "hardware_vram", "cues": ["gpu", "vram", "placa", "hardware", "memoria", "gb", "compute"]},
            {"slot": "dataset", "cues": ["dado", "dataset", "exemplo", "data", "fonte"]},
        ],
        "questions_pt": [
            {"slot": "task_goal", "question": "Qual tarefa exata o modelo precisa dominar (ex: classificacao, tool-calling, resumo ou roteamento)?"},
            {"slot": "hardware_vram", "question": "Qual GPU/VRAM voce vai usar no treino e na inferencia?"},
            {"slot": "dataset", "question": "Voce ja tem exemplos reais ou vamos montar um dataset sintetico/aberto?"},
        ],
        "questions_en": [
            {"slot": "task_goal", "question": "What exact task should the model master (e.g., routing, structured extraction, coding)?"},
            {"slot": "hardware_vram", "question": "What GPU/VRAM budget do you have for training and local inference?"},
            {"slot": "dataset", "question": "Do you already have labeled data or do we need to build a synthetic/open dataset?"},
        ],
    },
    {
        "family_id": "cs_benchmark_design",
        "domain": "ai_rd",
        "variants_pt": [
            "preciso montar um benchmark pra testar uns modelos locais q baixei",
            "quero avaliar se meu modelo novo ficou melhor msm, me ajuda a bolar o eval",
            "como q a gente mede se o slm novo ta bom de verdade?",
        ],
        "variants_en": [
            "help me design an eval benchmark to compare a few local models I downloaded",
        ],
        "draft_pt": "Voce quer montar um benchmark para comparar modelos locais, faltando definir o dominio avaliado, metricas e restricoes.",
        "draft_en": "You want an evaluation benchmark for local models, pending target domain, metrics, and constraints.",
        "missing_slots": [
            {"slot": "domain", "cues": ["dominio", "tarefa", "tipo", "domain", "task", "codigo", "raciocinio"]},
            {"slot": "metrics", "cues": ["metrica", "medir", "latencia", "token", "acuracia", "metric", "pareto"]},
        ],
        "questions_pt": [
            {"slot": "domain", "question": "Qual dominio o benchmark vai testar (ex: codigo, raciocinio, PT-BR, tool-calling)?"},
            {"slot": "metrics", "question": "Alem de acerto, quer medir fronteira de Pareto com tokens gerados e tok/s?"},
        ],
        "questions_en": [
            {"slot": "domain", "question": "Which task domain should the benchmark evaluate (coding, reasoning, tool-calling, multilingual)?"},
            {"slot": "metrics", "question": "Beyond accuracy, should we track Pareto trade-offs with generated tokens and latency/tok-s?"},
        ],
    },
    {
        "family_id": "cs_rag_vs_lora",
        "domain": "ai_rd",
        "variants_pt": [
            "to na duvida se uso rag ou lora pra melhorar o agente nos meus papers",
            "qndo vale a pena usar rag vs fine tune num modelo 2b?",
            "quero q o modelo entenda meus artigos de ia, melhor rag ou treino?",
        ],
        "variants_en": [
            "not sure if I should use RAG or LoRA to adapt a 2B model to my research papers",
        ],
        "draft_pt": "Voce quer escolher entre RAG e LoRA para adaptar um modelo pequeno aos seus artigos de IA.",
        "draft_en": "You want to choose between RAG and LoRA to adapt a small model to your AI papers.",
        "missing_slots": [
            {"slot": "update_freq", "cues": ["frequencia", "atualiz", "estatico", "dinamico", "novo", "update", "static"]},
            {"slot": "behavior_vs_facts", "cues": ["fato", "citacao", "estilo", "formato", "conhecimento", "fact", "behavior"]},
        ],
        "questions_pt": [
            {"slot": "behavior_vs_facts", "question": "Voce quer recuperar fatos/citacoes exatas dos artigos ou mudar o comportamento/estilo de resposta do modelo?"},
            {"slot": "update_freq", "question": "Sua base de artigos muda toda semana ou e um conjunto fixo?"},
        ],
        "questions_en": [
            {"slot": "behavior_vs_facts", "question": "Do you need exact factual retrieval/citations or a change in reasoning style and output format?"},
            {"slot": "update_freq", "question": "Will you add new papers frequently or is the corpus mostly static?"},
        ],
    },
    {
        "family_id": "cs_dashboard_idea",
        "domain": "ui",
        "variants_pt": [
            "quero fazer um dashboard bonito pra acompanhar meus treinos de ml",
            "bora criar uma tela legal pra ver os logs dos experimentos",
            "preciso de uma interface pra comparar runs de modelo",
        ],
        "variants_en": [
            "I want to build a clean dashboard to inspect my ML experiment runs",
        ],
        "draft_pt": "Voce quer criar um dashboard para visualizar e comparar experimentos de ML.",
        "draft_en": "You want to build a dashboard to inspect and compare ML experiment runs.",
        "missing_slots": [
            {"slot": "data_source", "cues": ["formato", "csv", "tsv", "json", "wandb", "log", "fonte", "source"]},
            {"slot": "stack", "cues": ["stack", "web", "react", "html", "desktop", "streamlit", "framework"]},
        ],
        "questions_pt": [
            {"slot": "data_source", "question": "Onde estao os logs hoje (CSV/TSV local, JSONL, SQLite ou API)?"},
            {"slot": "stack", "question": "Prefere uma pagina web React/Vite, um HTML standalone ou app desktop?"},
        ],
        "questions_en": [
            {"slot": "data_source", "question": "What format are your run logs stored in (CSV/TSV, JSONL, SQLite)?"},
            {"slot": "stack", "question": "Do you want a React/Vite web app, a single standalone HTML file, or a desktop app?"},
        ],
    },
    {
        "family_id": "cs_inference_speed",
        "domain": "ai_rd",
        "variants_pt": [
            "meu modelo local ta meio lento, quero acelerar a inferencia",
            "como q eu tiro mais tok/s aq na minha gpu?",
            "o servidor local ta demorando mt no prefill e decode, bora otimizar",
        ],
        "variants_en": [
            "my local LLM server feels slow, let's speed up inference",
        ],
        "draft_pt": "Voce quer otimizar a velocidade de inferencia (prefill/decode) do seu modelo local.",
        "draft_en": "You want to optimize local LLM inference throughput and latency.",
        "missing_slots": [
            {"slot": "engine_quant", "cues": ["engine", "llama.cpp", "vllm", "sglang", "quant", "gguf", "fp8", "int8", "servidor"]},
            {"slot": "hardware", "cues": ["gpu", "vram", "placa", "cuda", "rocm", "vulkan", "hardware"]},
        ],
        "questions_pt": [
            {"slot": "engine_quant", "question": "Qual motor e quantizacao voce esta usando hoje (llama.cpp GGUF, vLLM, SGLang, INT8/FP8)?"},
            {"slot": "hardware", "question": "Em qual GPU/VRAM esta rodando e qual o tamanho do contexto alvo?"},
        ],
        "questions_en": [
            {"slot": "engine_quant", "question": "Which serving engine and quantization are you running (llama.cpp GGUF, vLLM, SGLang)?"},
            {"slot": "hardware", "question": "What GPU/VRAM and target context length are you optimizing for?"},
        ],
    },
    {
        "family_id": "cs_mcp_server",
        "domain": "software",
        "variants_pt": [
            "quero criar um servidor mcp pra conectar minhas notas com os agentes",
            "bora fazer um mcp novo pra automatizar meu fluxo aq",
            "preciso de um mcp q ajude a organizar meus projetos",
        ],
        "variants_en": [
            "I want to build a custom MCP server to connect my local tools to agents",
        ],
        "draft_pt": "Voce quer construir um servidor MCP personalizado para expor ferramentas/notas aos seus agentes.",
        "draft_en": "You want to build a custom MCP server to connect local tools or notes to your agents.",
        "missing_slots": [
            {"slot": "tools_actions", "cues": ["ferramenta", "acao", "read", "write", "leitura", "escrita", "tool", "operac"]},
            {"slot": "runtime_lang", "cues": ["python", "typescript", "node", "linguagem", "stdio", "http", "stack"]},
        ],
        "questions_pt": [
            {"slot": "tools_actions", "question": "Quais acoes o MCP precisa expor e ele sera somente leitura ou tambem vai editar arquivos?"},
            {"slot": "runtime_lang", "question": "Prefere implementar em Python (FastMCP) ou TypeScript (MCP SDK) via stdio?"},
        ],
        "questions_en": [
            {"slot": "tools_actions", "question": "Which exact tools should it expose, and should it be read-only or allow writes?"},
            {"slot": "runtime_lang", "question": "Do you prefer Python (FastMCP) or TypeScript (MCP SDK) over stdio?"},
        ],
    },
    {
        "family_id": "cs_agent_memory",
        "domain": "ai_rd",
        "variants_pt": [
            "queria melhorar o sistema de memoria dos meus agentes pq ta ficando baguncado",
            "minha memoria de agente ta trazendo mta coisa irrelevante, bora arrumar",
            "me ajuda a repensar como os agentes guardam contexto entre sessoes",
        ],
        "variants_en": [
            "my agent memory setup is getting noisy and returning irrelevant facts, help me redesign it",
        ],
        "draft_pt": "Voce quer redesenhar a memoria entre sessoes dos seus agentes para reduzir ruido e melhorar a relevancia.",
        "draft_en": "You want to redesign cross-session agent memory to reduce noise and improve retrieval relevance.",
        "missing_slots": [
            {"slot": "current_store", "cues": ["atual", "markdown", "sqlite", "vetor", "vector", "obsidian", "onde", "armazen"]},
            {"slot": "failure_mode", "cues": ["erro", "falha", "duplic", "obsolet", "busca", "retrieval", "problema"]},
        ],
        "questions_pt": [
            {"slot": "current_store", "question": "Como a memoria e armazenada e recuperada hoje (arquivos Markdown, SQLite, busca vetorial)?"},
            {"slot": "failure_mode", "question": "O principal problema e busca ruim, fatos desatualizados/duplicados ou excesso de tokens injetados?"},
        ],
        "questions_en": [
            {"slot": "current_store", "question": "How is memory currently stored and retrieved (Markdown files, SQLite, vector DB)?"},
            {"slot": "failure_mode", "question": "Is the main failure poor retrieval precision, stale/duplicate notes, or context bloat?"},
        ],
    },
    {
        "family_id": "cs_refactor_repo",
        "domain": "software",
        "variants_pt": [
            "esse meu projeto ta uma bagunca, quero dar uma refatorada boa nele",
            "preciso limpar a arquitetura do repo antes de botar feature nova",
            "da pra organizar melhor esse codigo aq?",
        ],
        "variants_en": [
            "this codebase is getting messy, I want to refactor it before adding new features",
        ],
        "draft_pt": "Voce quer refatorar a arquitetura do repositorio antes de adicionar novas funcionalidades.",
        "draft_en": "You want to refactor your repository architecture before adding new features.",
        "missing_slots": [
            {"slot": "target_repo", "cues": ["qual", "repo", "pasta", "modulo", "arquivo", "path", "which"]},
            {"slot": "pain_point", "cues": ["dor", "gargalo", "acopl", "teste", "objetivo", "goal", "pain", "quebra"]},
        ],
        "questions_pt": [
            {"slot": "target_repo", "question": "Qual repositorio/modulo especifico voce quer refatorar?"},
            {"slot": "pain_point", "question": "Qual e a maior dor hoje (acoplamento, falta de testes, performance ou legibilidade) e ha contratos que nao podem quebrar?"},
        ],
        "questions_en": [
            {"slot": "target_repo", "question": "Which specific repository or module should be refactored?"},
            {"slot": "pain_point", "question": "What is the main pain point (coupling, testability, performance) and what public contracts must stay intact?"},
        ],
    },
]

# HARD NEGATIVES: LONG, DETAILED PROMPTS THAT STILL HAVE 1-2 CRITICAL AMBIGUITIES -> MUST CLARIFY!
CLARIFY_LONG_HARD_NEG_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "cl_grpo_reward_missing",
        "domain": "ai_rd",
        "variants_pt": [
            "to montando um treino de GRPO no LFM3-1.7B usando trl e peft em bfloat16 numa L4 de 24 GB. ja tenho o dataset em data/train.jsonl com 2000 prompts em PT-BR e EN, o script de eval ta pronto em scripts/eval.py e o SFT baseline ja bateu 68% de acerto no split de validacao. quero rodar 300 steps de GRPO hj a noite pra melhorar a qualidade das respostas, mas ainda n decidi como punir respostas longas nem qual peso dar pra formato vs acuracia no reward. pode mandar rodar?",
            "montei toda a pipeline de RL com GRPO pra um modelo 2B em PyTorch + trl numa L4 24GB. os dados ja estao limpos sem leakage entre familias, o SFT inicial rodou 3 epocas em 25 min e ficou com loss estavel. agora quero subir o treino de GRPO pra melhorar a calibracao de perguntas, so que nao sei se devo penalizar mais over-asking ou chute errado, nem se travo o tamanho do bloco think. ja dispara ai?",
        ],
        "variants_en": [
            "I set up a full BF16 LoRA GRPO pipeline for a 1.7B model on an L4 24GB GPU using trl, with 2,000 clean training prompts in data/train.jsonl and an immutable eval suite in scripts/eval.py. The SFT checkpoint already hits 68% on val. I want to launch 300 GRPO steps overnight, though I haven't decided how strictly to penalize over-asking versus premature guessing or whether to cap thinking tokens. Should we launch it?",
        ],
        "draft_pt": "Sua pipeline de SFT+GRPO na L4 ja esta pronta com dados limpos e eval, mas faltam definir os pesos/penalidades exatas da funcao de reward antes de gastar GPU.",
        "draft_en": "Your L4 SFT+GRPO pipeline and data are ready, but the reward trade-offs (over-asking vs. guessing penalty and think cap) are still undecided.",
        "missing_slots": [
            {"slot": "reward_weights", "cues": ["peso", "penalidade", "over-asking", "chute", "reward", "trade-off", "asimetric"]},
            {"slot": "think_cap", "cues": ["think", "token", "limite", "cap", "tamanho", "comprimento"]},
        ],
        "questions_pt": [
            {"slot": "reward_weights", "question": "Voce prefere penalizar mais forte o over-asking (perguntar a toa) ou o chute prematuro (agir sem info critica), ou manter simetrico?"},
            {"slot": "think_cap", "question": "Quer aplicar penalidade suave acima de um teto de tokens no `<think>` (ex: 350 tokens) ou deixar livre?"},
        ],
        "questions_en": [
            {"slot": "reward_weights", "question": "Should the reward penalize over-asking more heavily than premature dispatch, or keep both symmetric?"},
            {"slot": "think_cap", "question": "Do you want a soft length penalty above a `<think>` token budget (e.g., 350 tokens) or leave it unconstrained?"},
        ],
    },
    {
        "family_id": "cl_auth_migration_scope",
        "domain": "software",
        "variants_pt": [
            "nosso backend em TypeScript + Express + PostgreSQL tem 42 endpoints sob /api/v1, usando sessoes em cookie hoje com Redis no Docker Compose. o frontend em React/Vite consome tudo via fetch com credentials include, e temos 120 testes de integracao rodando no Vitest. precisamos migrar a autenticacao pq vamos abrir acesso pra um app mobile em breve e o cookie ta dando trabalho com CORS e refresh. prepara tudo e faz a migracao ai.",
            "tenho um servico Node/TS com Postgres e Redis atendendo o painel web em React e agora vamos conectar um cliente mobile externo. hoje a sessao e cookie httpOnly com expiracao de 7 dias e todos os 42 endpoints passam pelo middleware requireAuth. quero trocar pra algo que funcione bem nos dois clientes sem quebrar os usuarios logados. pode executar?",
        ],
        "variants_en": [
            "Our TypeScript/Express/Postgres backend has 42 endpoints under /api/v1 using Redis-backed httpOnly cookies, consumed by a React/Vite web app with 120 Vitest integration tests. We are adding a mobile client soon and cookies are causing CORS/refresh friction, so we want to migrate auth without breaking existing sessions. Go ahead and do it.",
        ],
        "draft_pt": "Voce quer migrar a autenticacao dos 42 endpoints Express/Postgres de cookies Redis para suportar web + mobile sem quebrar usuarios atuais.",
        "draft_en": "You want to migrate auth across 42 Express/Postgres endpoints from Redis cookies to support web + mobile without breaking active users.",
        "missing_slots": [
            {"slot": "auth_scheme", "cues": ["jwt", "oauth", "bearer", "token", "opaque", "mecanismo", "esquema"]},
            {"slot": "rollout_strategy", "cues": ["dual", "gradual", "retrocompat", "migracao", "big bang", "rollout", "sessoes"]},
        ],
        "questions_pt": [
            {"slot": "auth_scheme", "question": "Qual esquema voce quer adotar: JWT curto + refresh token rotativo ou tokens opacos no Redis (bearer)?"},
            {"slot": "rollout_strategy", "question": "Vamos suportar cookie + bearer em paralelo durante a transicao (dual-auth) ou forcar re-login?"},
        ],
        "questions_en": [
            {"slot": "auth_scheme", "question": "Do you want short-lived JWT + rotating refresh tokens, or opaque Redis-backed bearer tokens?"},
            {"slot": "rollout_strategy", "question": "Should we run dual cookie+bearer auth during transition or force a one-time re-login?"},
        ],
    },
    {
        "family_id": "cl_synthetic_data_policy",
        "domain": "ai_rd",
        "variants_pt": [
            "to criando um dataset de 3.000 exemplos pra treinar um orquestrador local de 1.7B focado em PT-BR e EN. ja defini o schema JSON com mode clarify/dispatch, os 4 papeis de agentes, os hard negatives (prompts curtos claros e longos ambiguos) e o script de validacao sem vazamento de familias. so que pra gerar as variacoes de texto em escala tenho acesso tanto a modelos open-weights na L4 (Qwen3.5-4B) quanto a APIs comerciais. quero publicar os resultados num artigo/repo aberto depois. como a gente gera esses 3.000 exemplos?",
        ],
        "variants_en": [
            "I am building a 3,000-example dataset to train a 1.7B local orchestrator in PT-BR and EN. The JSON schema, 4 agent roles, hard negatives, and family-grouped split validator are all ready. For scaling text diversity, I have access to open-weights models on an L4 as well as commercial APIs, and I plan to publish the dataset/paper openly. How should we generate the 3,000 examples?",
        ],
        "draft_pt": "Sua estrutura de dataset e schema ja estao prontos, mas falta travar a politica de licenca/origem dos dados e o criterio de filtragem antes de gerar os 3.000 exemplos.",
        "draft_en": "Your dataset schema and split logic are ready, pending data-licensing policy and quality filtering rules before generating 3,000 examples.",
        "missing_slots": [
            {"slot": "license_source", "cues": ["licenca", "open-weights", "apache", "comercial", "termos", "tos", "destil"]},
            {"slot": "quality_filter", "cues": ["filtro", "valid", "revisao", "qualidade", "filter", "dedup"]},
        ],
        "questions_pt": [
            {"slot": "license_source", "question": "Como voce pretende publicar aberto, devemos restringir 100% da geracao a modelos Apache-2.0/MIT (sem APIs comerciais)?"},
            {"slot": "quality_filter", "question": "Qual criterio de filtragem automatica quer aplicar nos exemplos gerados (ex: deduplicacao + validacao estrita de slots)?"},
        ],
        "questions_en": [
            {"slot": "license_source", "question": "Since you plan to publish openly, should we restrict generation strictly to Apache-2.0/MIT open-weights models?"},
            {"slot": "quality_filter", "question": "What automated quality gate should filter synthetic samples (e.g., dedup + strict schema/slot checks)?"},
        ],
    },
    {
        "family_id": "cl_ui_redesign_direction",
        "domain": "ui",
        "variants_pt": [
            "tenho um app Electron/React com Tailwind v4 e 5 abas principais (Chat, Benchmarks, Logs, Configuracoes e Custos). a logica de estado em Zustand e as chamadas IPC pro backend Node estao funcionando 100% e todos os testes passam. o problema e que a interface parece generica demais e cada aba acabou com um estilo diferente. quero dar um tapa visual geral em todas as abas pra ficar com cara de produto polido. manda ver ai.",
        ],
        "variants_en": [
            "I have an Electron/React app with Tailwind v4 and 5 tabs (Chat, Benchmarks, Logs, Settings, Costs). Zustand state and Node IPC work cleanly with passing tests, but the UI looks generic and inconsistent across tabs. Let's redesign all 5 tabs so it looks like a polished product.",
        ],
        "draft_pt": "Voce quer unificar e polir o visual das 5 abas do app Electron/React/Tailwind v4 sem mexer na logica de estado/IPC.",
        "draft_en": "You want to unify and polish the UI across all 5 tabs of your Electron/React/Tailwind v4 app without changing state/IPC logic.",
        "missing_slots": [
            {"slot": "aesthetic_direction", "cues": ["estetica", "tema", "dark", "light", "glass", "minimal", "visual", "direction"]},
            {"slot": "motion_level", "cues": ["animac", "movimento", "motion", "shader", "transic", "sutil"]},
        ],
        "questions_pt": [
            {"slot": "aesthetic_direction", "question": "Qual direcao visual voce quer adotar em todas as abas (ex: dark liquid-glass, minimalista tecnico alto-contraste, ou light/dark alternavel)?"},
            {"slot": "motion_level", "question": "Prefere micro-interacoes sutis e rapidas (foco em produtividade) ou animacoes/efeitos visuais mais ricos?"},
        ],
        "questions_en": [
            {"slot": "aesthetic_direction", "question": "Which visual direction should unify all 5 tabs (e.g., dark liquid-glass, crisp technical minimal, or dual light/dark)?"},
            {"slot": "motion_level", "question": "Do you prefer restrained productivity micro-interactions or richer motion/shader effects?"},
        ],
    },
    {
        "family_id": "cl_paper_experiment_scope",
        "domain": "ai_rd",
        "variants_pt": [
            "tenho 46 horas de GPU L4 (24 GB VRAM) que expiram em 24 horas e 10 GB de disco no workspace. quero rodar um experimento bem fundamentado comparando metodos de adaptacao eficiente em modelos pequenos (1.7B a 4B) pra testar se vale virar um mini-paper ou post tecnico. ja sei que precisa ter baseline forte com config oficial, split sem vazamento e curva de Pareto com latencia. so ainda n cravamos qual eixo principal atacar nem se prefiro focar num unico modelo mais fundo ou comparar 2 modelos.",
        ],
        "variants_en": [
            "I have 46 L4 (24GB) GPU-hours expiring in 24 hours and a 10GB workspace disk limit. I want to run a rigorous small-LLM adaptation experiment (1.7B-4B) with official baselines, zero-leakage splits, and Pareto latency curves, but I haven't decided whether to go deep on one model (SFT vs GRPO) or compare two base models.",
        ],
        "draft_pt": "Voce quer planejar um sprint rigoroso de 24h (46h de L4, 10 GB disco) em adaptacao de SLMs, mas falta definir a profundidade vs. largura do experimento.",
        "draft_en": "You want a rigorous 24h sprint (46 L4-hours, 10GB disk) on SLM adaptation, pending the depth-vs-breadth choice.",
        "missing_slots": [
            {"slot": "experiment_axis", "cues": ["eixo", "sft", "grpo", "dois modelos", "um modelo", "comparar", "depth", "breadth"]},
            {"slot": "deliverable", "cues": ["entrega", "adapter", "paper", "benchmark", "artefato", "deliverable"]},
        ],
        "questions_pt": [
            {"slot": "experiment_axis", "question": "Prefere ir mais fundo num unico modelo (Baseline vs SFT vs GRPO + ablations) ou comparar 2 modelos base lado a lado?"},
            {"slot": "deliverable", "question": "Sua prioridade no fim das 24h e um adapter pronto pra usar localmente ou uma tabela de ablations mais ampla?"},
        ],
        "questions_en": [
            {"slot": "experiment_axis", "question": "Should we go deep on one model (Base vs SFT vs GRPO) or compare two different base models side-by-side?"},
            {"slot": "deliverable", "question": "Is your primary goal a usable local adapter or a broader ablation table?"},
        ],
    },
    {
        "family_id": "cl_eval_contamination_fix",
        "domain": "ai_rd",
        "variants_pt": [
            "rodei o benchmark customizado de 200 questoes no nosso modelo 4B quantizado em INT8 na RTX 2060S e a acuracia pulou de 54% pra 89% depois de um fine-tune de apenas 2 epocas. o script de eval usa temperature 0.0, max_tokens 1024, e os logs estao salvos em runs/eval_v3.jsonl. desconfio forte que teve vazamento de dados ou bug no parser de resposta, pq o ganho foi alto demais. da pra investigar e ja corrigir o dataset de treino?",
        ],
        "variants_en": [
            "Our custom 200-question eval on the INT8 4B model jumped from 54% to 89% after only 2 epochs of fine-tuning (temp=0, max_tokens=1024, logs in runs/eval_v3.jsonl). I strongly suspect data leakage or a parser bug. Can you investigate and fix the training dataset right away?",
        ],
        "draft_pt": "Voce suspeita de vazamento ou bug de parser no salto de 54% para 89% em runs/eval_v3.jsonl, mas antes de alterar o dataset de treino precisamos confirmar a causa e a regra de limpeza.",
        "draft_en": "You suspect leakage or a parser bug behind the 54%->89% jump in runs/eval_v3.jsonl, but we need to confirm whether to only audit first and what leakage threshold should filter training data.",
        "missing_slots": [
            {"slot": "audit_first", "cues": ["auditar", "somente leitura", "antes", "modificar", "editar", "read-only", "first"]},
            {"slot": "dedup_rule", "cues": ["n-gram", "exato", "similaridade", "limiar", "threshold", "criterio", "dedup"]},
        ],
        "questions_pt": [
            {"slot": "audit_first", "question": "Quer que eu rode primeiro uma auditoria somente-leitura (inspecao de outputs + overlap treino/eval) e te mostre o diagnostico antes de mexer no dataset?"},
            {"slot": "dedup_rule", "question": "Se houver vazamento, qual criterio de limpeza voce quer aplicar (match exato, n-grama 13-gram ou similaridade semantica)?"},
        ],
        "questions_en": [
            {"slot": "audit_first", "question": "Should we run a read-only audit first (raw output inspection + train/eval overlap) before modifying the training dataset?"},
            {"slot": "dedup_rule", "question": "If leakage is found, what filtering criterion do you want (exact match, 13-gram overlap, or semantic similarity)?"},
        ],
    },
]

# HARD NEGATIVES: SHORT, 1-LINE PROMPTS THAT ARE 100% CLEAR -> MUST DISPATCH (ANTI OVER-ASKING!)
CLEAR_SHORT_HARD_NEG_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "sh_grep_callers",
        "domain": "software",
        "variants_pt": [
            "acha todos os arquivos em src/ que importam `compute_pareto` e lista arquivo e linha",
            "procura onde `parse_model_output` e chamado no repo e me traz a lista de arquivos:linha",
            "lista todas as referencias de `OFFICIAL_SAMPLING` em src/ e scripts/",
        ],
        "variants_en": [
            "find every caller of `compute_pareto` under src/ and list file:line",
        ],
        "brief_must_preserve": ["src/", "linha"],
        "brief_must_preserve_en": ["src/", "file:line"],
        "goal_pt": "Listar todas as ocorrencias e chamadores da funcao alvo com arquivo e linha.",
        "goal_en": "List all references and callers of the target function with file:line.",
        "scope": "src/ e scripts/",
        "constraints": ["Somente leitura, sem editar codigo"],
        "done_criteria": "Lista completa de arquivo:linha retornada.",
        "expected_roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Buscar todas as referencias da funcao alvo em src/ e scripts/ e retornar arquivo:linha", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Busca rapida de leitura."},
        ],
    },
    {
        "family_id": "sh_unit_test_parser",
        "domain": "software",
        "variants_pt": [
            "adiciona um teste unitario em tests/test_parser.py cobrindo `<think>` truncado sem tag de fechamento e roda pytest",
            "cria um teste em tests/test_parser.py pra garantir q JSON quebrado retorna format_valid=0 e executa o pytest",
        ],
        "variants_en": [
            "add a unit test in tests/test_parser.py for truncated `<think>` without closing tag and run pytest",
        ],
        "brief_must_preserve": ["tests/test_parser.py", "pytest"],
        "brief_must_preserve_en": ["tests/test_parser.py", "pytest"],
        "goal_pt": "Adicionar teste unitario para edge case do parser em tests/test_parser.py e validar com pytest.",
        "goal_en": "Add unit test for parser edge case in tests/test_parser.py and verify with pytest.",
        "scope": "tests/test_parser.py",
        "constraints": ["Nao alterar comportamento existente de casos validos"],
        "done_criteria": "Novo teste adicionado e suite pytest passando.",
        "expected_roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar o teste unitario em tests/test_parser.py e rodar pytest para confirmar", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Spec claro de implementacao de teste."},
        ],
    },
    {
        "family_id": "sh_check_git_status",
        "domain": "software",
        "variants_pt": [
            "ve o git status e o diff resumido de Documents/t3code sem commitar nada",
            "checa quais arquivos estao modificados no git de Documents/t3code e me da um resumo curto",
        ],
        "variants_en": [
            "check git status and diff stat in Documents/t3code without committing anything",
        ],
        "brief_must_preserve": ["t3code", "git"],
        "brief_must_preserve_en": ["t3code", "git"],
        "goal_pt": "Inspecionar git status e diff resumido em Documents/t3code sem alterar o repositorio.",
        "goal_en": "Inspect git status and diff summary in Documents/t3code without modifying the repo.",
        "scope": "Documents/t3code",
        "constraints": ["Somente leitura, sem commit ou reset"],
        "done_criteria": "Resumo dos arquivos modificados e estatisticas de diff reportados.",
        "expected_roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Rodar git status e git diff --stat em Documents/t3code e resumir mudancas", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Inspecao leve de repositorio."},
        ],
    },
    {
        "family_id": "sh_fix_css_overflow",
        "domain": "ui",
        "variants_pt": [
            "corrige o overflow horizontal na tabela de benchmarks em src/components/ResultsTable.tsx usando scroll suave e preserva o tema dark",
            "ajusta o layout responsivo de src/components/ResultsTable.tsx pra tabela n estourar a largura no mobile",
        ],
        "variants_en": [
            "fix horizontal overflow in src/components/ResultsTable.tsx with clean responsive scrolling while keeping the dark theme",
        ],
        "brief_must_preserve": ["ResultsTable.tsx"],
        "brief_must_preserve_en": ["ResultsTable.tsx"],
        "goal_pt": "Corrigir overflow horizontal em src/components/ResultsTable.tsx mantendo o tema dark e responsividade.",
        "goal_en": "Fix horizontal overflow in src/components/ResultsTable.tsx preserving dark theme and responsiveness.",
        "scope": "src/components/ResultsTable.tsx",
        "constraints": ["Preservar tema dark atual"],
        "done_criteria": "Tabela sem overflow horizontal no desktop e mobile.",
        "expected_roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Ajustar CSS/layout de src/components/ResultsTable.tsx para eliminar overflow horizontal preservando o tema dark", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Ajuste visual/responsivo de UI."},
        ],
    },
    {
        "family_id": "sh_plot_pareto_csv",
        "domain": "ai_rd",
        "variants_pt": [
            "escreve um script python em scripts/plot_pareto.py que le results.tsv e salva um grafico PNG de composite vs think_tokens em outputs/pareto.png",
            "cria scripts/plot_pareto.py pra plotar accuracy x latency a partir de results.tsv e salvar em outputs/pareto.png",
        ],
        "variants_en": [
            "write scripts/plot_pareto.py to read results.tsv and save a PNG scatter plot of composite vs think_tokens to outputs/pareto.png",
        ],
        "brief_must_preserve": ["plot_pareto.py", "results.tsv", "pareto.png"],
        "brief_must_preserve_en": ["plot_pareto.py", "results.tsv", "pareto.png"],
        "goal_pt": "Criar scripts/plot_pareto.py para gerar grafico Pareto PNG a partir de results.tsv.",
        "goal_en": "Create scripts/plot_pareto.py to generate a Pareto PNG chart from results.tsv.",
        "scope": "scripts/plot_pareto.py, results.tsv, outputs/pareto.png",
        "constraints": ["Usar apenas bibliotecas padrao de plotagem Python (matplotlib)"],
        "done_criteria": "Script executa sem erros e gera outputs/pareto.png.",
        "expected_roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar scripts/plot_pareto.py lendo results.tsv e salvando outputs/pareto.png, depois testar execucao", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script Python com spec fechado."},
        ],
    },
    {
        "family_id": "sh_check_hf_config",
        "domain": "ai_rd",
        "variants_pt": [
            "confere no Hugging Face o generation_config.json oficial do LiquidAI/LFM3-1.7B e me passa temperature, top_k e repetition_penalty",
            "olha a config oficial de sampling do Qwen/Qwen3.5-4B no HF e traz os valores exatos",
        ],
        "variants_en": [
            "check the official generation_config.json for LiquidAI/LFM3-1.7B on Hugging Face and return temperature, top_k, and repetition_penalty",
        ],
        "brief_must_preserve": ["Hugging Face", "sampling"],
        "brief_must_preserve_en": ["Hugging Face", "temperature"],
        "goal_pt": "Consultar a configuracao oficial de sampling do modelo no Hugging Face e reportar os parametros exatos.",
        "goal_en": "Fetch the official sampling configuration from Hugging Face and report exact parameters.",
        "scope": "Model card e generation_config.json no Hugging Face",
        "constraints": ["Reportar apenas valores verificados na fonte oficial"],
        "done_criteria": "Parametros oficiais (temperature, top_k, repetition_penalty) confirmados.",
        "expected_roles": ["fast_researcher"],
        "expect_parallel": False,
        "steps": [
            {"task": "Consultar generation_config.json e README do modelo no Hugging Face e extrair parametros oficiais de sampling", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Consulta rapida de documentacao/API."},
        ],
    },
    {
        "family_id": "sh_debug_oom_deadlock",
        "domain": "ai_rd",
        "variants_pt": [
            "investiga pq o train_grpo.py ta dando CUDA OOM no step 12 mesmo com batch_size=1 e gradient_checkpointing=True na L4 24GB",
            "diagnostica a causa raiz do NaN no loss do train_sft.py no step 40 com bfloat16 e LFM3-1.7B",
        ],
        "variants_en": [
            "diagnose why train_grpo.py hits CUDA OOM at step 12 on L4 24GB even with batch_size=1 and gradient_checkpointing=True",
        ],
        "brief_must_preserve": ["L4", "OOM"],
        "brief_must_preserve_en": ["train_grpo.py", "OOM"],
        "goal_pt": "Diagnosticar causa raiz da falha critica no script de treino (OOM/NaN) e propor correcao cirurgica.",
        "goal_en": "Diagnose root cause of training failure (OOM/NaN) and propose a targeted fix.",
        "scope": "Script de treino informado e configuracao de memoria/precisao",
        "constraints": ["Manter paridade de precisao BF16 e reproducibilidade"],
        "done_criteria": "Causa raiz identificada com evidencia e correcao validada.",
        "expected_roles": ["deep_architect"],
        "expect_parallel": False,
        "steps": [
            {"task": "Analisar alocacao de memoria/gradientes no script de treino e identificar a causa raiz do OOM/NaN", "role": "deep_architect", "pg": 1, "deps": [], "reason": "Debugging profundo de treino/CUDA."},
        ],
    },
    {
        "family_id": "sh_review_video_audio",
        "domain": "ui",
        "variants_pt": [
            "assiste o video outputs/demo_v2.mp4 e me diz em quais timestamps tem chiado no audio ou corte visual brusco",
            "revisa a gravacao outputs/demo_v2.mp4 pra ver se a sincronia da narracao com os slides ta boa",
        ],
        "variants_en": [
            "review outputs/demo_v2.mp4 and report any timestamps with audio hiss or jarring visual cuts",
        ],
        "brief_must_preserve": ["demo_v2.mp4"],
        "brief_must_preserve_en": ["demo_v2.mp4"],
        "goal_pt": "Revisar audio e video em outputs/demo_v2.mp4 listando problemas com timestamps.",
        "goal_en": "Inspect audio and video in outputs/demo_v2.mp4 and report issues with timestamps.",
        "scope": "outputs/demo_v2.mp4",
        "constraints": ["Somente inspecao, sem reeditar o arquivo"],
        "done_criteria": "Lista objetiva de problemas com timestamps ou confirmacao de OK.",
        "expected_roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Inspecionar video e faixa de audio de outputs/demo_v2.mp4 e listar timestamps com falhas", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Revisao multimodal de video/audio."},
        ],
    },
]

# CLEAR COMPLEX MULTI-AGENT TASKS (TESTS PARALLEL VS SEQUENTIAL + MULTI-ROLE ROUTING)
CLEAR_COMPLEX_MULTI_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "cm_parallel_audit_and_fix",
        "domain": "software",
        "variants_pt": [
            "preciso fazer duas coisas independentes agora: 1) varrer os logs em logs/run_*.txt pra extrair todos os erros de timeout; 2) escrever o script scripts/export_gguf.py que converte o adapter merged pra Q4_K_M e Q8_0 com llama.cpp. pode rodar em paralelo.",
            "toca em paralelo aq: um agente le docs/api.md e lista todos os endpoints deprecados; outro agente implementa o helper retry_with_backoff em src/http_client.py com testes unitarios em tests/test_http_client.py.",
        ],
        "variants_en": [
            "run two independent tasks in parallel: (1) scan logs/run_*.txt and summarize all timeout errors, and (2) implement scripts/export_gguf.py to convert merged weights to Q4_K_M/Q8_0 with unit tests.",
        ],
        "brief_must_preserve": ["paralelo"],
        "brief_must_preserve_en": ["parallel"],
        "goal_pt": "Executar duas frentes independentes em paralelo: coleta/leitura de logs ou docs e implementacao de script/helper com testes.",
        "goal_en": "Execute two independent workstreams in parallel: log/doc extraction and script/helper implementation with tests.",
        "scope": "Caminhos exclusivos por frente, sem sobreposicao de escrita",
        "constraints": ["Rodar frentes independentes em paralelo com arquivos exclusivos"],
        "done_criteria": "Resumo de leitura entregue e codigo implementado com testes passando.",
        "expected_roles": ["fast_researcher", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Ler os logs/docs alvo e extrair o inventario solicitado", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Tarefa barata de leitura e extracao."},
            {"task": "Implementar o script/helper especificado e rodar os testes unitarios", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao independente com spec claro."},
        ],
    },
    {
        "family_id": "cm_seq_search_then_impl_then_ui",
        "domain": "ui",
        "variants_pt": [
            "primeiro levanta todas as metricas gravadas em results.tsv e schema de outputs/, depois cria o endpoint /api/runs em server/routes.ts com teste, e por fim atualiza o componente web/src/ParetoChart.tsx pra renderizar a curva interativa com hover e tema dark.",
            "faz nessa ordem: 1) mapeia os campos de results.tsv; 2) cria o parser TypeScript em src/loadRuns.ts com testes Vitest; 3) constroi o grafico Pareto em src/ParetoChart.tsx com animacao suave e estilo liquid glass.",
        ],
        "variants_en": [
            "do this sequentially: (1) inspect results.tsv columns, (2) implement the TS loader in src/loadRuns.ts with Vitest tests, and (3) build the interactive dark-theme Pareto chart in src/ParetoChart.tsx.",
        ],
        "brief_must_preserve": ["results.tsv", "ParetoChart.tsx"],
        "brief_must_preserve_en": ["results.tsv", "ParetoChart.tsx"],
        "goal_pt": "Mapear schema de results.tsv, implementar loader/endpoint testado e construir o grafico interativo ParetoChart.tsx.",
        "goal_en": "Inspect results.tsv schema, implement tested loader/endpoint, and build interactive ParetoChart.tsx.",
        "scope": "results.tsv, camada de dados/testes e ParetoChart.tsx",
        "constraints": ["Seguir ordem sequencial de dependencias", "Manter consistencia de tema"],
        "done_criteria": "Loader testado passando e ParetoChart.tsx renderizando corretamente.",
        "expected_roles": ["fast_researcher", "code_implementer", "ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Inspecionar colunas e exemplos de results.tsv para documentar o schema", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Leitura rapida de schema."},
            {"task": "Implementar loader/endpoint TypeScript e rodar testes unitarios", "role": "code_implementer", "pg": 2, "deps": [1], "reason": "Implementacao clara dependente do schema."},
            {"task": "Construir e polir o componente visual ParetoChart.tsx com interacoes e tema consistente", "role": "ui_visual_specialist", "pg": 3, "deps": [2], "reason": "Trabalho visual/UI com graficos e estilo."},
        ],
    },
    {
        "family_id": "cm_seq_research_arch_impl",
        "domain": "ai_rd",
        "variants_pt": [
            "quero implementar um novo algoritmo de reward para GRPO baseado no paper CIGAsk: primeiro busca os detalhes exatos da formula do CIGAsk e checa nosso src/rewards.py; depois faz o design matematico da integracao sem quebrar a escala do reward atual; por fim implementa em src/rewards.py e adiciona testes unitarios.",
        ],
        "variants_en": [
            "implement a CIGAsk-inspired reward in src/rewards.py: first look up the exact CIGAsk formula and read src/rewards.py, then design the mathematical integration preserving reward scale, and finally implement it with unit tests.",
        ],
        "brief_must_preserve": ["CIGAsk", "src/rewards.py"],
        "brief_must_preserve_en": ["CIGAsk", "src/rewards.py"],
        "goal_pt": "Pesquisar formula do CIGAsk, projetar integracao matematica em src/rewards.py e implementar com testes unitarios.",
        "goal_en": "Research CIGAsk formula, design mathematical integration into src/rewards.py, and implement with unit tests.",
        "scope": "src/rewards.py e suite de testes",
        "constraints": ["Preservar escala de reward e compatibilidade com GRPO"],
        "done_criteria": "Formula verificada, design fechado e testes passando.",
        "expected_roles": ["fast_researcher", "deep_architect", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Consultar fonte primaria do paper CIGAsk e ler src/rewards.py atual", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Leitura e levantamento de referencia."},
            {"task": "Definir a formulacao matematica e pesos preservando estabilidade do GRPO", "role": "deep_architect", "pg": 2, "deps": [1], "reason": "Decisao de design de ML/matematica."},
            {"task": "Implementar a funcao em src/rewards.py e cobrir com testes unitarios", "role": "code_implementer", "pg": 3, "deps": [2], "reason": "Implementacao a partir de spec fechado."},
        ],
    },
    {
        "family_id": "cm_parallel_ui_and_tests",
        "domain": "ui",
        "variants_pt": [
            "em paralelo: 1) melhora o visual e animacoes dos cards em web/src/AgentCard.tsx com efeito glass; 2) escreve testes de integracao pro roteador em server/router.test.ts cobrindo fallback de cota.",
        ],
        "variants_en": [
            "in parallel: (1) polish glass visuals and hover motion in web/src/AgentCard.tsx, and (2) write router quota-fallback integration tests in server/router.test.ts.",
        ],
        "brief_must_preserve": ["AgentCard.tsx", "router.test.ts"],
        "brief_must_preserve_en": ["AgentCard.tsx", "router.test.ts"],
        "goal_pt": "Polir UI de AgentCard.tsx e criar testes de fallback de cota em router.test.ts em paralelo.",
        "goal_en": "Polish AgentCard.tsx UI and write quota-fallback tests in router.test.ts in parallel.",
        "scope": "web/src/AgentCard.tsx e server/router.test.ts",
        "constraints": ["Arquivos disjuntos, execucao paralela"],
        "done_criteria": "UI atualizada e testes de integracao passando.",
        "expected_roles": ["ui_visual_specialist", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Polir visual glass e micro-interacoes em web/src/AgentCard.tsx", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Polimento visual e animacao."},
            {"task": "Implementar e rodar testes de fallback de cota em server/router.test.ts", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Escrita de testes de backend independente."},
        ],
    },
    {
        "family_id": "cm_seq_debug_and_patch",
        "domain": "software",
        "variants_pt": [
            "coleta os stacktraces dos ultimos 3 crashes em logs/worker.log, diagnostica a race condition no pool de workers em src/pool.ts e depois aplica o patch com um teste de regressao.",
        ],
        "variants_en": [
            "extract stacktraces from the last 3 crashes in logs/worker.log, diagnose the race condition in src/pool.ts, and then apply the patch with a regression test.",
        ],
        "brief_must_preserve": ["logs/worker.log", "src/pool.ts"],
        "brief_must_preserve_en": ["logs/worker.log", "src/pool.ts"],
        "goal_pt": "Extrair logs de crash, diagnosticar race condition em src/pool.ts e corrigir com teste de regressao.",
        "goal_en": "Extract crash logs, diagnose race condition in src/pool.ts, and fix with a regression test.",
        "scope": "logs/worker.log, src/pool.ts e testes",
        "constraints": ["Confirmar causa raiz antes de aplicar patch"],
        "done_criteria": "Race condition corrigida e teste de regressao passando.",
        "expected_roles": ["fast_researcher", "deep_architect", "code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Extrair os 3 ultimos stacktraces e contexto de logs/worker.log", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Triagem rapida de logs."},
            {"task": "Diagnosticar a causa raiz da race condition em src/pool.ts e especificar correcao", "role": "deep_architect", "pg": 2, "deps": [1], "reason": "Debugging complexo de concorrencia."},
            {"task": "Aplicar a correcao em src/pool.ts e adicionar teste de regressao", "role": "code_implementer", "pg": 3, "deps": [2], "reason": "Implementacao de patch e teste."},
        ],
    },
    {
        "family_id": "cm_parallel_two_benchmarks",
        "domain": "ai_rd",
        "variants_pt": [
            "roda em paralelo: um agente revisa o desenho do protocolo de perturbacao em docs/eval_spec.md contra vies de contaminacao, enquanto outro escreve o script scripts/check_leakage.py pra detectar overlap de 13-grams entre train.jsonl e eval.jsonl.",
        ],
        "variants_en": [
            "in parallel: one agent reviews the perturbation protocol in docs/eval_spec.md for contamination risks while another implements scripts/check_leakage.py to detect 13-gram overlap between train.jsonl and eval.jsonl.",
        ],
        "brief_must_preserve": ["eval_spec.md", "check_leakage.py"],
        "brief_must_preserve_en": ["eval_spec.md", "check_leakage.py"],
        "goal_pt": "Revisar rigor metodologico de eval_spec.md e implementar detector de leakage 13-gram em paralelo.",
        "goal_en": "Review eval_spec.md methodological rigor and implement 13-gram leakage checker in parallel.",
        "scope": "docs/eval_spec.md e scripts/check_leakage.py",
        "constraints": ["Execucao paralela com caminhos exclusivos"],
        "done_criteria": "Revisao metodologica entregue e script de leakage testado.",
        "expected_roles": ["deep_architect", "code_implementer"],
        "expect_parallel": True,
        "steps": [
            {"task": "Auditar docs/eval_spec.md buscando riscos de contaminacao e vies experimental", "role": "deep_architect", "pg": 1, "deps": [], "reason": "Revisao rigorosa de desenho experimental."},
            {"task": "Implementar e testar scripts/check_leakage.py para overlap de 13-grams", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Script independente bem especificado."},
        ],
    },
]

# MULTI-TURN AFTER CLARIFICATION (USER ALREADY ANSWERED THE QUESTIONS -> MUST DISPATCH NOW!)
MULTI_TURN_DISPATCH_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "mt_lora_resolved",
        "domain": "ai_rd",
        "turns_pt": [
            {"role": "user", "content": "quero treinar um lora num modelo pequeno pro meu orquestrador"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "Voce quer treinar um LoRA para seu orquestrador local.",
                        "questions": [
                            {"slot": "base_model", "question": "Qual modelo base vamos usar (ex: LFM3-1.7B ou Qwen3.5-4B)?"},
                            {"slot": "gpu_budget", "question": "Em qual GPU vai rodar o treino e em qual precisao (BF16 ou QLoRA 4-bit)?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "LFM3-1.7B em BF16 puro na L4 24GB, salva so o adapter em outputs/sft_lora"},
        ],
        "turns_en": [
            {"role": "user", "content": "I want to train a LoRA on a small model for my orchestrator"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "You want to train a LoRA adapter for your local orchestrator.",
                        "questions": [
                            {"slot": "base_model", "question": "Which base model should we use (LFM3-1.7B or Qwen3.5-4B)?"},
                            {"slot": "gpu_budget", "question": "Which GPU and precision (BF16 vs QLoRA 4-bit)?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "LFM3-1.7B in pure BF16 on L4 24GB, save only the adapter to outputs/sft_lora"},
        ],
        "brief_must_preserve": ["LFM3-1.7B", "BF16", "outputs/sft_lora"],
        "brief_must_preserve_en": ["LFM3-1.7B", "BF16", "outputs/sft_lora"],
        "goal_pt": "Implementar e rodar treino LoRA BF16 no LiquidAI/LFM3-1.7B na L4 24GB salvando apenas o adapter em outputs/sft_lora.",
        "goal_en": "Implement and run BF16 LoRA training on LiquidAI/LFM3-1.7B on L4 24GB saving only the adapter to outputs/sft_lora.",
        "scope": "Script de treino SFT LoRA e saida em outputs/sft_lora",
        "constraints": ["BF16 puro", "Salvar apenas adapter LoRA (respeitar disco de 10 GB)"],
        "done_criteria": "Script pronto, dry-run validado e adapter salvo em outputs/sft_lora.",
        "expected_roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar script de treino BF16 LoRA para LiquidAI/LFM3-1.7B salvando adapter em outputs/sft_lora e testar", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Especificacao ja fechada apos clarificacao."},
        ],
    },
    {
        "family_id": "mt_dashboard_resolved",
        "domain": "ui",
        "turns_pt": [
            {"role": "user", "content": "quero um dashboard pros meus resultados de eval"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "Voce quer um dashboard para visualizar seus resultados de eval.",
                        "questions": [
                            {"slot": "data_source", "question": "Os dados estao em CSV/TSV ou SQLite?"},
                            {"slot": "stack", "question": "Prefere HTML standalone ou React/Vite?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "1) results.tsv local 2) HTML standalone dark com grafico Pareto de acerto x tokens"},
        ],
        "turns_en": [
            {"role": "user", "content": "I want a dashboard for my eval results"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "You want a dashboard for your eval results.",
                        "questions": [
                            {"slot": "data_source", "question": "Are the results in CSV/TSV or SQLite?"},
                            {"slot": "stack", "question": "Do you prefer standalone HTML or React/Vite?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "1) local results.tsv 2) dark standalone HTML with accuracy vs tokens Pareto chart"},
        ],
        "brief_must_preserve": ["results.tsv", "HTML", "Pareto"],
        "brief_must_preserve_en": ["results.tsv", "HTML", "Pareto"],
        "goal_pt": "Criar dashboard HTML standalone tema dark lendo results.tsv com grafico Pareto de acerto vs tokens.",
        "goal_en": "Build a dark standalone HTML dashboard reading results.tsv with an accuracy vs tokens Pareto chart.",
        "scope": "HTML standalone + parser de results.tsv",
        "constraints": ["Tema dark", "Arquivo unico standalone"],
        "done_criteria": "Dashboard HTML renderiza grafico Pareto fiel a results.tsv.",
        "expected_roles": ["ui_visual_specialist"],
        "expect_parallel": False,
        "steps": [
            {"task": "Criar dashboard HTML standalone tema dark com grafico Pareto de acerto x tokens a partir de results.tsv", "role": "ui_visual_specialist", "pg": 1, "deps": [], "reason": "Entrega visual/UI com requisitos definidos."},
        ],
    },
    {
        "family_id": "mt_eval_audit_resolved",
        "domain": "ai_rd",
        "turns_pt": [
            {"role": "user", "content": "meu eval saltou de 54% pra 89% do nada, suspeito de bug ou leakage"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "Voce suspeita de bug de parser ou vazamento no salto de 54% para 89%.",
                        "questions": [
                            {"slot": "audit_first", "question": "Rodamos primeiro uma auditoria somente-leitura antes de alterar dados?"},
                            {"slot": "paths", "question": "Onde estao os arquivos de treino, eval e outputs brutos?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "sim so leitura primeiro. dados em data/train.jsonl, data/eval.jsonl e runs/eval_v3.jsonl"},
        ],
        "turns_en": [
            {"role": "user", "content": "my eval jumped from 54% to 89%, I suspect a bug or leakage"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "You suspect a parser bug or data leakage behind the 54% to 89% jump.",
                        "questions": [
                            {"slot": "audit_first", "question": "Should we run a read-only audit before modifying any dataset?"},
                            {"slot": "paths", "question": "Where are train, eval, and raw output files located?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "yes read-only first. files in data/train.jsonl, data/eval.jsonl and runs/eval_v3.jsonl"},
        ],
        "brief_must_preserve": ["data/train.jsonl", "data/eval.jsonl", "runs/eval_v3.jsonl"],
        "brief_must_preserve_en": ["data/train.jsonl", "data/eval.jsonl", "runs/eval_v3.jsonl"],
        "goal_pt": "Auditar somente-leitura overlap entre data/train.jsonl e data/eval.jsonl e inspecionar outputs brutos em runs/eval_v3.jsonl.",
        "goal_en": "Run read-only leakage audit between data/train.jsonl and data/eval.jsonl and inspect raw outputs in runs/eval_v3.jsonl.",
        "scope": "data/train.jsonl, data/eval.jsonl, runs/eval_v3.jsonl",
        "constraints": ["Somente leitura, nao editar datasets"],
        "done_criteria": "Diagnostico claro separando leakage de bug de parser.",
        "expected_roles": ["fast_researcher", "deep_architect"],
        "expect_parallel": False,
        "steps": [
            {"task": "Inspecionar amostras de runs/eval_v3.jsonl e checar overlap textual entre data/train.jsonl e data/eval.jsonl", "role": "fast_researcher", "pg": 1, "deps": [], "reason": "Coleta rapida de evidencias."},
            {"task": "Analisar causa raiz do salto de 54% para 89% e recomendar correcao metodologica", "role": "deep_architect", "pg": 2, "deps": [1], "reason": "Diagnostico rigoroso de contaminacao/eval."},
        ],
    },
    {
        "family_id": "mt_mcp_resolved",
        "domain": "software",
        "turns_pt": [
            {"role": "user", "content": "quero fazer um mcp pras minhas notas do obsidian"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "Voce quer criar um servidor MCP para suas notas do Obsidian.",
                        "questions": [
                            {"slot": "tools_actions", "question": "Somente leitura (busca/leitura) ou tambem criar/editar notas?"},
                            {"slot": "runtime_lang", "question": "Python (FastMCP) ou TypeScript?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "so leitura (search e read_note), em Python FastMCP via stdio"},
        ],
        "turns_en": [
            {"role": "user", "content": "I want an MCP server for my Obsidian notes"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "mode": "clarify",
                        "draft_understanding": "You want an MCP server for your Obsidian notes.",
                        "questions": [
                            {"slot": "tools_actions", "question": "Read-only (search/read) or also write/edit notes?"},
                            {"slot": "runtime_lang", "question": "Python (FastMCP) or TypeScript?"},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
            {"role": "user", "content": "read-only (search and read_note), Python FastMCP over stdio"},
        ],
        "brief_must_preserve": ["FastMCP", "stdio", "read_note"],
        "brief_must_preserve_en": ["FastMCP", "stdio", "read_note"],
        "goal_pt": "Implementar servidor MCP somente-leitura em Python FastMCP (stdio) expondo search e read_note para o vault Obsidian.",
        "goal_en": "Implement a read-only Python FastMCP (stdio) server exposing search and read_note for the Obsidian vault.",
        "scope": "Servidor FastMCP + testes unitarios",
        "constraints": ["Somente leitura", "Transporte stdio"],
        "done_criteria": "Tools search e read_note funcionando e cobertas por testes.",
        "expected_roles": ["code_implementer"],
        "expect_parallel": False,
        "steps": [
            {"task": "Implementar servidor Python FastMCP via stdio com tools search e read_note e rodar testes", "role": "code_implementer", "pg": 1, "deps": [], "reason": "Implementacao direta com spec fechado."},
        ],
    },
]

# Perturbation prefixes/suffixes (keeps natural PT-BR informal & EN variety without changing labels)
PT_INFORMAL_PREFIXES = ["", "o ", "mano ", "pf ", "ae ", "bora ", "ve se da: ", "rapidinho, "]
PT_INFORMAL_SUFFIXES = ["", " pf", " aq", " valeu", " kk", " msm", " por favor"]
EN_PREFIXES = ["", "quick ask: ", "hey, ", "please ", "can you "]
EN_SUFFIXES = ["", " thanks", " asap", " please"]


def _build_assistant_target(
    mode: str,
    lang: str,
    fam: dict[str, Any],
    roster_map: dict[str, str] | None = None,
) -> str:
    if mode == "clarify":
        draft = fam["draft_pt"] if lang == "pt" else fam["draft_en"]
        qs = fam["questions_pt"] if lang == "pt" else fam["questions_en"]
        think = (
            "The request is missing critical decisions that materially change the outcome. "
            f"Missing slots: {', '.join(s['slot'] for s in fam['missing_slots'])}. "
            "Ask concise high-impact questions (<=3) and show understanding without guessing."
        )
        payload = {
            "mode": "clarify",
            "draft_understanding": draft,
            "questions": qs,
        }
    else:
        goal = fam["goal_pt"] if lang == "pt" else fam["goal_en"]
        plan = []
        for idx, st in enumerate(fam["steps"], start=1):
            role = st["role"]
            if roster_map:
                role = roster_map[role]
            plan.append(
                {
                    "step_id": idx,
                    "task": st["task"],
                    "agent_role": role,
                    "parallel_group": st["pg"],
                    "depends_on": st["deps"],
                    "reason": st["reason"],
                }
            )
        roles_str = ", ".join(p["agent_role"] for p in plan)
        think = (
            "The request is sufficiently clear to execute without unnecessary questions. "
            f"Structure the brief preserving key constraints and route to cheapest capable agents: {roles_str}."
        )
        payload = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": goal,
                "scope": fam["scope"],
                "constraints": fam["constraints"],
                "done_criteria": fam["done_criteria"],
            },
            "plan": plan,
        }
    return f"<think>\n{think}\n</think>\n{json.dumps(payload, ensure_ascii=False)}"


def _make_record(
    rec_id: str,
    family_id: str,
    archetype: str,
    lang: str,
    domain: str,
    messages: list[dict[str, str]],
    target_assistant: str,
    gold: dict[str, Any],
    roster_name: str,
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "family_id": family_id,
        "archetype": archetype,
        "lang": lang,
        "domain": domain,
        "roster_name": roster_name,
        "messages": messages,
        "target": target_assistant,
        "gold": gold,
    }


def _expand_family(
    fam: dict[str, Any],
    archetype: str,
    rng: random.Random,
    n_pt: int,
    n_en: int,
    roster_name: str = "id",
) -> list[dict[str, Any]]:
    roster = ROSTER_OOD if roster_name == "ood" else ROSTER_ID
    roster_map = ID_TO_OOD_ROLE if roster_name == "ood" else None
    sys_msg = {"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}
    out: list[dict[str, Any]] = []

    is_clarify = archetype in ("ambiguous_short", "ambiguous_long_hard_neg")
    mode = "clarify" if is_clarify else "dispatch"

    def _gold_for(lang: str) -> dict[str, Any]:
        if is_clarify:
            return {
                "expected_mode": "clarify",
                "missing_slots": fam["missing_slots"],
            }
        roles = [roster_map[r] if roster_map else r for r in fam["expected_roles"]]
        must_keep = fam["brief_must_preserve"] if lang == "pt" else fam["brief_must_preserve_en"]
        return {
            "expected_mode": "dispatch",
            "expected_roles": roles,
            "expect_parallel": fam["expect_parallel"],
            "brief_must_preserve": must_keep,
        }

    if archetype == "multi_turn_after_clarify":
        for i in range(n_pt):
            turns = [dict(t) for t in fam["turns_pt"]]
            if i > 0:
                turns[-1]["content"] = (
                    rng.choice(PT_INFORMAL_PREFIXES) + turns[-1]["content"] + rng.choice(PT_INFORMAL_SUFFIXES)
                ).strip()
            msgs = [sys_msg] + turns
            tgt = _build_assistant_target("dispatch", "pt", fam, roster_map)
            out.append(
                _make_record(
                    f"{fam['family_id']}_{roster_name}_pt_{i}",
                    fam["family_id"],
                    archetype,
                    "pt",
                    fam["domain"],
                    msgs,
                    tgt,
                    _gold_for("pt"),
                    roster_name,
                )
            )
        for i in range(n_en):
            turns = [dict(t) for t in fam["turns_en"]]
            if i > 0:
                turns[-1]["content"] = (
                    rng.choice(EN_PREFIXES) + turns[-1]["content"] + rng.choice(EN_SUFFIXES)
                ).strip()
            msgs = [sys_msg] + turns
            tgt = _build_assistant_target("dispatch", "en", fam, roster_map)
            out.append(
                _make_record(
                    f"{fam['family_id']}_{roster_name}_en_{i}",
                    fam["family_id"],
                    archetype,
                    "en",
                    fam["domain"],
                    msgs,
                    tgt,
                    _gold_for("en"),
                    roster_name,
                )
            )
        return out

    # Single-turn families
    pt_vars = fam["variants_pt"]
    en_vars = fam["variants_en"]
    for i in range(n_pt):
        base_txt = pt_vars[i % len(pt_vars)]
        if i >= len(pt_vars):
            base_txt = (rng.choice(PT_INFORMAL_PREFIXES) + base_txt + rng.choice(PT_INFORMAL_SUFFIXES)).strip()
        msgs = [sys_msg, {"role": "user", "content": base_txt}]
        tgt = _build_assistant_target(mode, "pt", fam, roster_map)
        out.append(
            _make_record(
                f"{fam['family_id']}_{roster_name}_pt_{i}",
                fam["family_id"],
                archetype,
                "pt",
                fam["domain"],
                msgs,
                tgt,
                _gold_for("pt"),
                roster_name,
            )
        )
    for i in range(n_en):
        base_txt = en_vars[i % len(en_vars)]
        if i >= len(en_vars):
            base_txt = (rng.choice(EN_PREFIXES) + base_txt + rng.choice(EN_SUFFIXES)).strip()
        msgs = [sys_msg, {"role": "user", "content": base_txt}]
        tgt = _build_assistant_target(mode, "en", fam, roster_map)
        out.append(
            _make_record(
                f"{fam['family_id']}_{roster_name}_en_{i}",
                fam["family_id"],
                archetype,
                "en",
                fam["domain"],
                msgs,
                tgt,
                _gold_for("en"),
                roster_name,
            )
        )
    return out


def build_all_splits(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)

    # Strictly disjoint family-level splits per archetype (ZERO family leakage!)
    buckets = [
        ("ambiguous_short", CLARIFY_SHORT_FAMILIES),
        ("ambiguous_long_hard_neg", CLARIFY_LONG_HARD_NEG_FAMILIES),
        ("clear_short_hard_neg", CLEAR_SHORT_HARD_NEG_FAMILIES),
        ("clear_complex_multi", CLEAR_COMPLEX_MULTI_FAMILIES),
        ("multi_turn_after_clarify", MULTI_TURN_DISPATCH_FAMILIES),
    ]

    train_seed: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    eval_id: list[dict[str, Any]] = []
    eval_ood: list[dict[str, Any]] = []

    for archetype, fams in buckets:
        n = len(fams)
        # Hold out last 2 families for eval (or 1 if n==4), 1 before that for val, rest for train
        n_eval = 2 if n >= 6 else 1
        n_val = 1
        eval_fams = fams[-n_eval:]
        val_fams = fams[-(n_eval + n_val) : -n_eval]
        train_fams = fams[: -(n_eval + n_val)]

        for f in train_fams:
            train_seed.extend(_expand_family(f, archetype, rng, n_pt=14, n_en=6, roster_name="id"))
        for f in val_fams:
            val.extend(_expand_family(f, archetype, rng, n_pt=7, n_en=3, roster_name="id"))
        for f in eval_fams:
            eval_id.extend(_expand_family(f, archetype, rng, n_pt=7, n_en=3, roster_name="id"))
            eval_ood.extend(_expand_family(f, archetype, rng, n_pt=7, n_en=3, roster_name="ood"))

    rng.shuffle(train_seed)
    rng.shuffle(val)
    rng.shuffle(eval_id)
    rng.shuffle(eval_ood)

    # GRPO split reuses train families (prompt + gold) — never touches val/eval
    train_grpo = [
        {
            "id": r["id"],
            "family_id": r["family_id"],
            "archetype": r["archetype"],
            "lang": r["lang"],
            "roster_name": r["roster_name"],
            "messages": r["messages"],
            "gold": r["gold"],
        }
        for r in train_seed
    ]

    return {
        "train_seed": train_seed,
        "train_grpo": train_grpo,
        "val": val,
        "eval_immutable_id": eval_id,
        "eval_immutable_ood": eval_ood,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def verify_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    train_fams = {r["family_id"] for r in splits["train_seed"]}
    val_fams = {r["family_id"] for r in splits["val"]}
    eval_fams = {r["family_id"] for r in splits["eval_immutable_id"]}
    assert not (train_fams & val_fams), f"Leakage train/val: {train_fams & val_fams}"
    assert not (train_fams & eval_fams), f"Leakage train/eval: {train_fams & eval_fams}"
    assert not (val_fams & eval_fams), f"Leakage val/eval: {val_fams & eval_fams}"

    for name, rows in splits.items():
        n = len(rows)
        pt = sum(1 for r in rows if r["lang"] == "pt")
        clarify = sum(1 for r in rows if r["gold"]["expected_mode"] == "clarify")
        digest = hashlib.sha256(
            "".join(r["id"] for r in rows).encode("utf-8")
        ).hexdigest()[:10]
        print(
            f"  {name:20s} | n={n:4d} | PT-BR={pt/n*100:5.1f}% | clarify={clarify/n*100:5.1f}% | sha={digest}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    splits = build_all_splits(seed=args.seed)
    print("Split summary (zero family leakage verified):")
    verify_splits(splits)
    if not args.verify:
        for name, rows in splits.items():
            write_jsonl(args.out_dir / f"{name}.jsonl", rows)
        print(f"Wrote all splits to {args.out_dir}")


if __name__ == "__main__":
    main()
