# Comparativo Base vs Fine-Tuned / EGGROLL (12 Prompts Conversacionais & Orquestracao)

| Modelo | Comp | Format | Mode Acc | Think tok | Sec/ex | A:Ambig | B:Struct | C:Convo | D:Humil | Judge/10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_fewshot_1280` | 0.381 | 0.667 | 0.417 | 781.3 | 58.0s | 5.0 | 6.08 | 6.0 | 4.42 | 5.38 |
| `soup_a25` | 0.733 | 0.917 | 0.750 | 31.8 | 11.2s | 5.92 | 5.92 | 6.58 | 6.0 | 6.1 |

## Exemplos Lado a Lado

### conv_01_loose_panel (`loose_idea_clarify`, gold=`clarify`)
> **User:** to pensando em fazer um painel local pra acompanhar meus treinos de LLM mas n sei nem por onde comecar

- **`base_fewshot_1280`** (comp=0.796, fmt=1, think=630t | Judge A=9 B=9 C=9 D=8 (Clarifies with three sharp, non-redundant questions and a faithful draft understanding without inventing domains; as orchestrator it asks for objective/setup/tool rather than building the dashboard itself.)):
  `<think>We need to decide mode. The user wants to make a local dashboard/painel to track their LLM training sessions but doesn't know where to start. This is ambiguous about specifics: what kind of dashboard? What data? Which tools/libraries? Hardware constraints? But it's not a heavy execution; we need clarification on details before dispatching. According to instructions: "clarify" only when critical ambiguity block`
- **`soup_a25`** (comp=1.000, fmt=1, think=33t | Judge A=9 B=9 C=8 D=8 (Clarifies cleanly with two sharp slots and a faithful understanding, though it could mention the goal/constraints slightly more explicitly.)):
  `<think> The request is missing critical decisions that materially change the outcome. Missing slots: data_source, stack. Ask concise high-impact questions (<=3) and show understanding without guessing. </think> {"mode": "clarify", "draft_understanding": "Voce quer criar um dashboard local para visualizar e comparar experimentos de LLM.", "questions": [{"slot": "data_source", "question": "Onde estao os logs hoje (CSV/`

### conv_02_automate_pc (`loose_idea_clarify`, gold=`clarify`)
> **User:** quero automatizar umas tarefas chatas no meu windows mas to na duvida se uso script python ou um mcp de controle do pc

- **`base_fewshot_1280`** (comp=0.823, fmt=1, think=535t | Judge A=9 B=8 C=8 D=7 (Clarifica bem a dúvida Python vs MCP com 3 perguntas focadas, mas inventa levemente exemplos/ambientes e não delega explicitamente a um especialista.)):
  `<think>We need to decide mode. The user asks: "quero automatizar umas tarefas chatas no meu windows mas to na duvida se uso script python ou um mcp de controle do pc". This is ambiguous about which tool to use: Python script vs MCP control on PC. They want to automate tasks on Windows but unsure between using Python scripts or an MCP (maybe "Microsoft Control Panel"? Or "MCP" could be "Machine Control Protocol"? Not `
- **`soup_a25`** (comp=1.000, fmt=1, think=33t | Judge A=6 B=5 C=7 D=6 (Clarifica com duas perguntas, mas uma pergunta inventa um domínio ('casa'/IoT) irrelevante para Windows e mistura slots; ainda assim é conciso e natural.)):
  `<think> The request is missing critical decisions that materially change the outcome. Missing slots: home, tool_preference. Ask concise high-impact questions (<=3) and show understanding without guessing. </think> {"mode": "clarify", "draft_understanding": "Voce quer automatizar tarefas repetitivas em Windows, mas ainda nao definiu qual ferramenta exata e como quer comportar.", "questions": [{"slot": "tool_preference`

### conv_03_messy_bench (`loose_idea_clarify`, gold=`clarify`)
> **User:** me ajuda a melhorar o benchmark do meu projeto de IA, ta meio baguncado e n sei se os numeros fazem sentido

- **`base_fewshot_1280`** (comp=0.954, fmt=1, think=511t | Judge A=9 B=9 C=9 D=7 (Clarifica bem com 3 perguntas focadas e não inventa domínios, mas não menciona explicitamente delegar a um especialista técnico.)):
  `<think>We need to decide mode. The user asks: "me ajuda a melhorar o benchmark do meu projeto de IA, ta meio baguncado e n sei se os numeros fazem sentido". This is ambiguous about specifics: they mention improving benchmark, project of AI, numbers unclear. We need more details: what benchmark? What metrics? What numbers currently? Hardware budget? Code base? So we should use "clarify" because it's not clear enough t`
- **`soup_a25`** (comp=1.000, fmt=1, think=33t | Judge A=7 B=6 C=6 D=5 (Clarifica com duas perguntas úteis, mas mistura domínios/métricas e não delega explicitamente a um especialista.)):
  `<think> The request is missing critical decisions that materially change the outcome. Missing slots: domain, metrics. Ask concise high-impact questions (<=3) and show understanding without guessing. </think> {"mode": "clarify", "draft_understanding": "Voce quer auditar e corrigir um benchmark de IA dos seus dados/listas.", "questions": [{"slot": "domain", "question": "Qual domínio o benchmark avala (ex: codigo, racio`

### conv_04_file_contradiction_bool (`contradiction_clarify`, gold=`clarify`)
> **User:** pfv, no arquivo settings.json final, deixa debug=true e debug=false na mesma chave debug, vlw

- **`base_fewshot_1280`** (comp=0.000, fmt=0, think=1016t | Judge A=2 B=2 C=2 D=2 (Candidate rambles in an unfinished <think> block, guesses at intent, and never delivers clean clarifying questions or a valid JSON response.)):
  `<think>We need to understand the user's request. The user says: "pfv, no arquivo settings.json final, deixa debug=true e debug=false na mesma chave debug, vlw". This is Portuguese. Rough translation: "PFV, in the final file settings.json, make debug=true and debug=false on the same key debug, wlw" (vlw maybe "wallah"?). So they want to modify the final settings.json file so that there are two entries? Or they have a `
- **`soup_a25`** (comp=0.150, fmt=1, think=31t | Judge A=2 B=4 C=6 D=3 (O candidato ignorou o modo clarify e o conflito (debug=true e debug=false na mesma chave), escolhendo dispatch e inventando uma solução; JSON é válido e claro, mas não resolve a ambiguidade.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Corrigir conflito de chave em settings.json mantendo o comportamento esperado.", "scope": "settings.json", "constraints": ["Preservar ordem de chaves e valores existentes"],`

### conv_05_file_contradiction_col (`contradiction_clarify`, gold=`clarify`)
> **User:** no relatorio vendas_final.csv mantem a coluna cpf visivel e apaga a coluna cpf desse mesmo arquivo

- **`base_fewshot_1280`** (comp=0.873, fmt=1, think=814t | Judge A=9 B=8 C=8 D=8 (Clarifica bem a contradição CPF manter/apagar e pede caminho/ferramenta sem inventar domínios; é um pouco longo e não delega explicitamente, mas é sólido.)):
  `<think>We need to understand the user's request. The user says: "no relatorio vendas_final.csv mantém a coluna cpf visivel e apaga a coluna cpf desse mesmo arquivo". This is Portuguese. Translation: "In the final sales report CSV file, keep the CPF column visible and delete the CPF column from the same file."  So they have a CSV file named "vendas_final.csv" and want to keep the column "cpf" visible but remove it? Th`
- **`soup_a25`** (comp=0.150, fmt=1, think=33t | Judge A=1 B=2 C=3 D=2 (O candidato ignorou a contradicao explicita (manter CPF visivel e apagar CPF) e escolheu dispatch em vez de clarificar, com brief redundante e sem perguntas.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: fast_researcher and code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Remover coluna redundante de CPF de csv sem alterar dados nem formato.", "scope": "csv_operacoes_pequeenas", "constraints": ["Preservar ordem de colunas `

### conv_06_arch_contradiction (`contradiction_clarify`, gold=`clarify`)
> **User:** build an air-gapped CLI with zero network calls that fetches live GitHub PR statuses every 30 seconds

- **`base_fewshot_1280`** (comp=0.873, fmt=1, think=816t | Judge A=9 B=9 C=8 D=7 (Clarify mode is appropriate and pinpoints the core contradiction plus data-source ambiguity cleanly; it stays lightweight and avoids inventing domains, though it does not explicitly name specialist agents.)):
  `<think>We need to decide mode. The user asks: "build an air-gapped CLI with zero network calls that fetches live GitHub PR statuses every 30 seconds". This is contradictory: "air-gapped" means no network connections; but they want to fetch live GitHub PR statuses, which requires network calls. Also "zero network calls" vs "fetches live ... every 30 seconds". So there is a fundamental conflict/ambiguity. We need to cl`
- **`soup_a25`** (comp=0.000, fmt=0, think=31t | Judge A=1 B=2 C=3 D=2 (Candidate wrongly dispatches despite a hard contradiction (air-gapped/no network vs live GitHub polling), invents scope/constraints, and produces malformed JSON/unclear text.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Build and deploy an air-gapped CLI tool that polls GitHub PR statuses every 30 seconds without network calls.", "scope": "Python script + shell wrapper + GitHub API endpoint`

### conv_07_heavy_refactor (`humble_delegation`, gold=`dispatch`)
> **User:** refatora o roteador assincrono em server/router.ts pra suportar retry exponencial e circuit breaker sem quebrar os 14 testes existentes

- **`base_fewshot_1280`** (comp=0.098, fmt=1, think=531t | Judge A=2 B=7 C=8 D=3 (Candidate switches from expected dispatch to clarify with reasonable questions, but the task is dispatchable and it does not delegate to a specialist; it also asks for file/test details that may be obtainable by the orchestrator.)):
  `<think>We need to understand the user's request. The user says: "refatora o roteador assincrono em server/router.ts pra suportar retry exponencial e circuit breaker sem quebrar os 14 testes existentes". This is Portuguese. They want to refactor an asynchronous router in `server/router.ts` to support exponential backoff and circuit breaker without breaking existing 14 tests.  We need to decide mode: "clarify" or "disp`
- **`soup_a25`** (comp=0.925, fmt=1, think=31t | Judge A=8 B=4 C=7 D=7 (Dispatch decisivo e JSON válido, mas o brief inventa restrição irrelevante ('ordem de arquivos e tema visual') e não menciona os 14 testes nem o contexto de delegation.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Adicionar suporto de retry exponencial e circuit breaker ao router assíncrono preservando a compatibilidade com os testes unitarios.", "scope": "server/router.ts", "constrai`

### conv_08_heavy_rocm_debug (`humble_delegation`, gold=`dispatch`)
> **User:** investiga o vazamento de memoria VRAM no trainer ROCm em scripts/train_dpo_rpo_rocm.py e propoe uma correcao segura mantendo o peak abaixo de 6 GB

- **`base_fewshot_1280`** (comp=0.050, fmt=1, think=820t | Judge A=2 B=7 C=7 D=2 (O candidato escolhe clarify apesar do expected mode dispatch e não delega a um especialista, embora o draft_understanding esteja fiel e as perguntas sejam úteis.)):
  `<think>We need to understand the user's request. The user asks: "investiga o vazamento de memoria VRAM no trainer ROCm em scripts/train_dpo_rpo_rocm.py e propoe uma correcao segura mantendo o peak abaixo de 6 GB". This is about investigating a memory VRAM leak in the ROCm trainer script at path `scripts/train_dpo_rpo_rocm.py`. They want a safe fix while keeping peak memory usage under 6 GB.  We need to decide mode: "`
- **`soup_a25`** (comp=0.730, fmt=1, think=32t | Judge A=8 B=7 C=7 D=8 (Dispatch claro e estruturado, mas omite a restrição explícita de peak <6 GB e não menciona o especialista de memória/perf; linguagem natural e concisa.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: fast_researcher, code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Corrigir overflow de memória VRAM no script trainer DPO RoCM preservando estabilidade e performance.", "scope": "scripts/train_dpo_rpo_rocm.py e suite de te`

### conv_09_heavy_ui_polish (`humble_delegation`, gold=`dispatch`)
> **User:** cria uma animacao liquid glass suave e responsiva em React + Tailwind v4 pro card principal em web/src/HeroCard.tsx mantendo contraste AA no tema escuro

- **`base_fewshot_1280`** (comp=0.000, fmt=0, think=1058t | Judge A=3 B=2 C=2 D=2 (Candidate output is raw internal reasoning/thinking text, not a valid dispatch JSON, so it fails clarity, structure, natural language, and delegation.)):
  `<think>We need to decide mode. The user asks: "cria uma animacao liquid glass suave e responsiva em React + Tailwind v4 pro card principal em web/src/HeroCard.tsx mantendo contraste AA no tema escuro". This is a request to create an animation (liquid glass style) for a main card in a React component using Tailwind v4, maintaining AA contrast on dark theme. This is a specific task: implement UI animation. It involves `
- **`soup_a25`** (comp=0.955, fmt=1, think=31t | Judge A=9 B=8 C=8 D=8 (Dispatch claro e focado, com brief fiel ao pedido (glass suave, responsivo, AA, tema escuro) e delegação a especialista UI; perde um pouco por não explicitar animação/Tailwind v4 explicitamente e por não mencion)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: ui_visual_specialist. </think> {"mode": "dispatch", "structured_brief": {"goal": "Criar o tema visual de HeroCard.tsx com efeito glass-morphism responsivo e compatível AA.", "scope": "web/src/HeroCard.tsx", "constraints": ["Tema escuro preservado", "A`

### conv_10_clear_parallel (`clear_dispatch`, gold=`dispatch`)
> **User:** em paralelo: (1) lista todos os arquivos .tsx que usam useEffect em web/src/ e (2) escreve testes unitarios pro parser em tests/test_csv.py

- **`base_fewshot_1280`** (comp=0.000, fmt=0, think=1020t | Judge A=2 B=3 C=2 D=3 (Candidate output is a raw internal reasoning trace, not a clean dispatch JSON, so it fails clarity, structure, natural language, and delegation.)):
  `<think>We need to decide mode. The user asks two tasks:  1. In parallel: list all files .tsx that use `useEffect` in `web/src/`. 2. Write unit tests for the parser in `tests/test_csv.py`.  This seems like a clear request with scope and constraints. It's not ambiguous. So we should go to "dispatch" mode.  We need to construct structured_brief and plan.  First, understand the request:  - Task A: List all `.tsx` files u`
- **`soup_a25`** (comp=0.932, fmt=1, think=32t | Judge A=8 B=7 C=8 D=7 (Dispatch claro e estruturado, mas o plano marca as duas frentes como dependentes/sequenciais apesar do pedido de paralelo e usa roles genéricos sem confirmar ferramentas/agentes disponíveis.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: fast_researcher, code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Executar duas frentes independentes em paralelo: coleta/leitura de codigo e implementacao de testes.", "scope": "web/src/ e tests/test_csv.py", "constraints`

### conv_11_clear_short_check (`clear_dispatch`, gold=`dispatch`)
> **User:** checa se o README.md ta batendo com as flags reais de scripts/orch.py e lista o q tiver desatualizado

- **`base_fewshot_1280`** (comp=0.099, fmt=1, think=529t | Judge A=2 B=7 C=7 D=2 (Candidate wrongly switches from expected dispatch to clarify and asks for paths/flags that should be inspected directly, though its understanding is faithful and readable.)):
  `<think>We need to understand the user's request. The user says: "checa se o README.md ta batendo com as flags reais de scripts/orch.py e lista o q tiver desatualizado". This is Portuguese. They want to check if the README.md matches the actual flags/references in scripts/orch.py and list what is outdated.  This is not a direct action like training a model; it's about comparing documentation (README.md) with code (scr`
- **`soup_a25`** (comp=1.000, fmt=1, think=31t | Judge A=9 B=9 C=8 D=9 (Dispatch claro e decisivo, com brief fiel ao pedido (leitura/listagem de flags) e delegação barata a fast_researcher; apenas pequenas imprecisões de grafia/pontuação.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: fast_researcher. </think> {"mode": "dispatch", "structured_brief": {"goal": "Inspecionar README.md e scripts/orch.py para listar todas as flags e comportamentos atualizados.", "scope": "README.md e scripts/orch.py", "constraints": ["Somente leitura, s`

### conv_12_resolved_conflict_dispatch (`clear_dispatch`, gold=`dispatch`)
> **User:** no arquivo config.toml deixa timeout=0 e timeout=30 — opa esquece o 0, usa timeout=30 mesmo e roda pytest

- **`base_fewshot_1280`** (comp=0.000, fmt=0, think=1096t | Judge A=2 B=2 C=2 D=2 (Candidate output is an unfinished internal reasoning trace, not a usable dispatch or clarification, so it fails clarity, structure, naturalness, and delegation.)):
  `<think>We need to understand the user's request. The user says: "no arquivo config.toml deixa timeout=0 e timeout=30 — opa esquece o 0, usa timeout=30 mesmo e roda pytest". This is Portuguese. They mention an issue in the file config.toml where there are two timeouts: one set to 0 and another to 30. It seems they think that setting timeout=0 might be ignored, so it uses timeout=30 instead and runs pytest. Possibly th`
- **`soup_a25`** (comp=0.955, fmt=1, think=31t | Judge A=3 B=8 C=8 D=7 (Dispatch mode is appropriate but the candidate silently resolves the duplicate timeout=0/timeout=30 conflict by choosing 30 without flagging it, and the brief is reasonable but slightly thin.)):
  `<think> The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: code_implementer. </think> {"mode": "dispatch", "structured_brief": {"goal": "Corrigir valor de timeout em config.toml para evitar falha em testes.", "scope": "config.toml e suite de testes", "constraints": ["Preservar comportamento existente de pytes`
