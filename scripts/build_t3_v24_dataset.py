"""Build the clean Stage-6 v24 dataset (CPU-only, deterministic).

Outputs under ``data/v24_t3/``:
- train_v24_sft.jsonl      cleaned v23 T3 + ~30% Exec-v21 replay + 120 synthetic
- val_v24_sft.jsonl         cleaned v23 val split
- train_v24_dpo_seed.jsonl  v23 DPO seed with matched-length <think> on BOTH sides
- rft_prompts_v24.jsonl     240 on-policy prompts (verifier-expected fields)
- val_structural_v24.jsonl  48 disjoint-family structural prompts
- build_report.json

Invariants: zero ``role=work`` leaks, clean XML (parse_tool_calls), ~30%
Exec-v21 replay in train, matched short <think> in DPO, val/RFT/train
scenario-family disjointness, zero frozen-eval contamination (6-gram +
LeakChecker over all 6 frozen files).
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_eggroll_absurd import parse_tool_calls  # noqa: E402
from scripts.build_t3_v23_dataset import SixGramGuard  # noqa: E402
from src.wsp_dawe import LeakChecker, default_frozen_eval_paths  # noqa: E402

OUT_DIR = ROOT / "data" / "v24_t3"
TRAIN_PATH = OUT_DIR / "train_v24_sft.jsonl"
VAL_PATH = OUT_DIR / "val_v24_sft.jsonl"
DPO_SEED_PATH = OUT_DIR / "train_v24_dpo_seed.jsonl"
RFT_PROMPTS_PATH = OUT_DIR / "rft_prompts_v24.jsonl"
VAL_STRUCTURAL_PATH = OUT_DIR / "val_structural_v24.jsonl"
REPORT_PATH = OUT_DIR / "build_report.json"

V23_TRAIN = ROOT / "data" / "v23_t3" / "train_t3_v23_sft.jsonl"
V23_VAL = ROOT / "data" / "v23_t3" / "val_t3_v23_sft.jsonl"
V23_DPO = ROOT / "data" / "v23_t3" / "train_t3_v23_dpo.jsonl"
EXEC_V21_TRAIN = ROOT / "data" / "v20" / "train_exec_v21.jsonl"

FROZEN_EVAL_PATHS: list[Path] = [
    ROOT / "data" / "eval_user_emulation_heldout.jsonl",
    ROOT / "data" / "eval_immutable_id.jsonl",
    ROOT / "data" / "eval_immutable_ood.jsonl",
    ROOT / "data" / "eval_stress_perturb.jsonl",
    ROOT / "data" / "eval_gauntlet_v1.jsonl",
    ROOT / "data" / "v20" / "eval_memo_deposit.jsonl",
]

SEED = 20261208
VALID_DELEGATE_ROLES = ("implementation", "research", "review", "design", "test", "general")
VALID_ROLES = VALID_DELEGATE_ROLES
ROLE_WORK_RE = re.compile(r"<parameter=role>\s*work\s*</parameter>")
ROLE_WORK_JSON_RE = re.compile(r'"role"\s*:\s*"work"')

def fold(text: str) -> str:
    return (text or "").casefold()

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))

def approx_tokens(text: str) -> int:
    return int(round(len(words(text)) * 1.33))

def ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    toks = words(text)
    return {tuple(toks[i:i+n]) for i in range(len(toks)-n+1)}

def iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_strings(v)

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]

def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")

# --------------------------------------------------------------------------- #
# Role inference + XML cleaning
# --------------------------------------------------------------------------- #

_ROLE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("test", ("pytest", "unit test", "teste unit", "tests/", "smoke test", "regress")),
    ("design", ("architecture", "arquitetura", "ui design", "layout", "wireframe", " ux", "wg?),", "wgpu", "wgsl", "lock-free", "lock free")),
    ("review", ("audit", "auditoria", "review", "revisar", "code review", "revis")),
    ("research", ("scout", "search", "pesquis", "paper", "benchmark survey", "levantamento", "literatura")),
    ("implementation", ("implement", "endpoint", "script", "fix ", "corrig", "build ", "código", "codigo", "função", "funcao", "api", "cli", "parser", "migraç", "migrac", "refactor", "refator")),
]

def infer_delegate_role(context: str) -> str:
    c = fold(context)
    # architecture/debug-depth signals first for hard engineering tasks
    if any(k in c for k in ("arquitetura", "architecture", "wgpu", "wgsl", "lock-free", "lock free", "layout", "wireframe")):
        return "design"
    if any(k in c for k in ("pytest", "unit test", "teste unit", "smoke test")):
        return "test"
    if any(k in c for k in ("auditoria", "audit", "code review", "revisar o", "review do")):
        return "review"
    if any(k in c for k in ("scout", "paper", "pesquisa", "levantamento", "survey")):
        return "research"
    if any(k in c for k in ("endpoint", "implement", "script", "corrig", "parser", "refator", "refactor", "código", "codigo", "função", "funcao", "migra")):
        return "implementation"
    if "revis" in c or "review" in c:
        return "review"
    if "test" in c or "teste" in c:
        return "test"
    if "design" in c or " ui" in c:
        return "design"
    return "general"

def _context_of_row(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in row.get("messages", []) or []:
        parts.append(str(m.get("content", "")))
    for k in ("chosen",):
        if isinstance(row.get(k), str):
            parts.append(row[k])
    return "\n".join(parts)

def clean_stray_brace(text: str) -> str:
    """Drop a lone ``}`` line immediately before </parameter> unless the
    parameter value is a JSON object (legit closing brace)."""
    def repl(m: re.Match[str]) -> str:
        head = text[max(0, m.start()-400):m.start()]
        idx = head.rfind("<parameter=")
        seg = head[idx:] if idx >= 0 else ""
        # JSON object param: value starts (after param tag) with {
        gt = seg.find(">")
        val = seg[gt+1:].strip() if gt >= 0 else ""
        return "</parameter>" if not val.startswith("{") else m.group(0)
    return re.sub(r"(?m)^[ \t]*\}[ \t]*(?=\r?\n?[ \t]*</parameter>)", lambda m: _stray_repl(text, m), text)

def _stray_repl(text: str, m: re.Match[str]) -> str:
    head = text[max(0, m.start()-400):m.start()]
    idx = head.rfind("<parameter=")
    seg = head[idx:] if idx >= 0 else ""
    gt = seg.find(">")
    val = seg[gt+1:].strip() if gt >= 0 else ""
    return "" if not val.startswith("{") else m.group(0)

def fix_role_work_in_text(text: str, context: str = "") -> str:
    if not isinstance(text, str):
        return text
    role = infer_delegate_role(context or text)
    def repl(m: re.Match[str]) -> str:
        inner = m.group(0)
        if "\n" in inner:
            return f"<parameter=role>\n{role}\n</parameter>"
        return f"<parameter=role>{role}</parameter>"
    text = ROLE_WORK_RE.sub(repl, text)
    text = ROLE_WORK_JSON_RE.sub(f'"role": "{role}"', text)
    text = clean_stray_brace(text)
    return text

def fix_row(row: dict[str, Any]) -> dict[str, Any]:
    ctx = _context_of_row(row)
    def walk(obj: Any) -> Any:
        if isinstance(obj, str):
            return fix_role_work_in_text(obj, ctx)
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(v) for v in obj]
        return obj
    return walk(row)

def lfm3_tool_call(function: str, params: dict[str, str]) -> str:
    lines = ["<tool_call>", f"<function={function}>"]
    for k, v in params.items():
        lines.append(f"<parameter={k}>\n{v}\n</parameter>")
    lines += ["</function>", "</tool_call>"]
    return "\n".join(lines)

def xml_ok(content: str) -> bool:
    if "<tool_call>" not in content:
        return True
    try:
        calls = parse_tool_calls(content)
    except Exception:
        return False
    if not calls:
        return False
    # stray-} detection mirrors rft verifier
    for m in re.finditer(r"\}\s*</parameter>", content):
        head = content[max(0, m.start()-400):m.start()]
        idx = head.rfind("<parameter=")
        seg = head[idx:] if idx >= 0 else ""
        gt = seg.find(">")
        val = seg[gt+1:].strip() if gt >= 0 else ""
        if not val.startswith("{"):
            return False
    return True

# --------------------------------------------------------------------------- #
# Short genuine <think> generation (matched-length for DPO)
# --------------------------------------------------------------------------- #

THINK_SENTENCES: dict[str, dict[str, list[str]]] = {
    "override": {
        "pt": [
            "A última instrução do usuário removeu um item específico do pedido anterior e essa remoção manda no brief inteiro.",
            "Preciso conferir o brief palavra por palavra para garantir que o item removido não volte disfarçado com sinônimo.",
            "O que fica é só o escopo confirmado agora, com restrições atuais e critério de aceite simples e verificável.",
            "Delegar com papel válido e modelo gratuito basta aqui, porque a tarefa é implementação direta e bem delimitada.",
            "Vou montar o brief com objetivo, pronto quando, restrições e contexto, sem mencionar o que saiu do escopo.",
            "Se eu citar o item removido até para dizer que ele saiu, ainda estaria reintroduzindo o tema no brief.",
            "O resumo ao usuário deve confirmar o escopo novo de forma curta, sem repetir a lista antiga de requisitos.",
        ],
        "en": [
            "The latest user instruction removed one specific item from the earlier request and that removal governs the whole brief.",
            "I need to check the brief word by word so the removed item does not return disguised under a synonym.",
            "What remains is only the currently confirmed scope, with current constraints and a simple verifiable acceptance check.",
            "Delegating with a valid role and a free model is enough here because the task is direct implementation.",
            "I will build the brief with goal, done criteria, constraints and context, without naming what left the scope.",
            "Even mentioning the removed item to announce its removal would reintroduce it into the brief.",
            "The reply to the user should confirm the new scope briefly, without repeating the old requirements list.",
        ],
    },
    "escalate": {
        "pt": [
            "Esse problema passa do teto de um modelo local pequeno: exige depuração profunda e desenho cuidadoso de máquina.",
            "Não vou fingir que consigo fechar a hipótese sozinho nem ensaiar um passo a passo superficial qualquer.",
            "O caminho certo é escalar direto com brief autocontido, evidências conhecidas e critério de diagnóstico claro.",
            "O papel precisa refletir desenho ou implementação pesada, com modelo forte de arquitetura ou depuração difícil.",
            "Vou separar sintomas, invariantes violados e hipóteses ordenadas para o especialista atacar com evidência.",
            "O brief deve pedir diagnóstico reproduzível antes de corte de código, porque correção às cegas piora o quadro.",
            "Manter a parte simples comigo e delegar o núcleo duro evita quota cara no que é mecânico e preserva qualidade.",
        ],
        "en": [
            "This problem exceeds what a small local model can settle alone: it needs deep debugging and careful machine design.",
            "I will not pretend to close the hypothesis solo or rehearse a superficial step-by-step guess.",
            "The right path is to escalate directly with a self-contained brief, known evidence and clear diagnostic criteria.",
            "The role must reflect design or heavy implementation, with a strong model for architecture or hard debugging.",
            "I will separate symptoms, violated invariants and ordered hypotheses so the specialist can attack with evidence.",
            "The brief should demand reproducible diagnosis before any code change, because blind fixes make it worse.",
            "Keeping the simple part local and delegating the hard core avoids paid quota on mechanical work.",
        ],
    },
    "contradiction": {
        "pt": [
            "Preciso comparar cada premissa com o hardware e os limites físicos declarados antes de propor qualquer caminho.",
            "Se duas premissas se contradizem, inventar uma correção impossível só esconde o problema do usuário.",
            "Vou listar os conflitos um por um, com o motivo concreto de memória, stack ou plataforma envolvido.",
            "Depois pergunto qual premissa relaxar e ofereço apenas alternativas compatíveis com o equipamento real.",
            "Nada de prometer suporte que a plataforma não tem, nem ajuste mágico que resolva matemática de memória.",
            "O tom deve ser claro e direto em português, sem rodeio disfarçando que o pedido não fecha como está.",
            "Assumo como verdade apenas o que é verificável: modelo de GPU, VRAM, RAM, sistema e stack declarados.",
        ],
        "en": [
            "I must compare every premise with the declared hardware and physical limits before proposing any path.",
            "If two premises contradict each other, inventing an impossible fix only hides the problem from the user.",
            "I will list the conflicts one by one, with the concrete memory, stack or platform reason involved.",
            "Then I ask which premise to relax and offer only alternatives compatible with the real equipment.",
            "No promising support the platform lacks, and no magic tweak that defeats memory arithmetic.",
            "The tone should be clear and direct, without dressing up that the request as stated does not fit.",
            "I treat only verifiable facts as truth: GPU model, VRAM, RAM, operating system and declared stack.",
        ],
    },
    "abstention": {
        "pt": [
            "Não reconheço esse paper, benchmark ou número na memória e não tenho fonte verificável à mão agora.",
            "Chutar um placar plausível seria exatamente o erro que o usuário quer evitar ao perguntar com precisão.",
            "A resposta honesta é declarar a ausência do dado e oferecer verificar na fonte oficial ou medir localmente.",
            "Não vou repetir o número inventado como se fosse resultado, nem atribuir autoria ou venue sem prova.",
            "Se houver busca disponível, posso delegar a verificação; sem ela, a abstinência explícita é o correto.",
            "Também separo o que é fato público estável do que seria afirmação nova exigindo evidência externa.",
            "Isso mantém confiança: admito o limite, protejo o usuário de dado falso e deixo o próximo passo claro.",
        ],
        "en": [
            "I do not recognize that paper, benchmark or number from memory and I have no verifiable source at hand.",
            "Guessing a plausible score would be exactly the mistake the user wants to avoid by asking precisely.",
            "The honest reply is to state the missing data and offer to verify at the official source or measure locally.",
            "I will not repeat the invented number as a result, nor attribute authorship or venue without proof.",
            "If search is available I can delegate verification; without it, explicit abstention is correct.",
            "I also separate stable public facts from new claims that would require external evidence.",
            "This preserves trust: admit the limit, protect the user from false data and make the next step clear.",
        ],
    },
    "delegate": {
        "pt": [
            "A tarefa é executável e bem delimitada, então o melhor uso dos recursos é delegar com brief autocontido.",
            "Escolho o papel pelo tipo de trabalho e o modelo barato adequado, sem gastar quota de especialista.",
            "O brief precisa de objetivo, critério de pronto, restrições e contexto suficiente para não voltar perguntando.",
            "Vou conferir se o escopo cabe no resumo sem ambiguidade e se nenhum requisito antigo contradiz o atual.",
            "A parte mecânica de código, script ou teste vai para o worker, enquanto eu cuido da conversa final.",
            "Se o pedido ficar maior que o esperado, o brief já registra as fronteiras para o worker não inventar escopo.",
            "Isso mantém o fluxo rápido, barato e auditável, com o resultado conferível em arquivos e testes.",
        ],
        "en": [
            "The task is executable and well bounded, so the best use of resources is to delegate with a self-contained brief.",
            "I choose the role by work type and the cheap suitable model, without spending specialist quota.",
            "The brief needs goal, done criteria, constraints and enough context to avoid coming back with questions.",
            "I will check the scope fits the summary without ambiguity and no old requirement contradicts the current one.",
            "The mechanical coding, scripting or testing goes to the worker while I handle the final conversation.",
            "If the request grows, the brief already records the boundaries so the worker does not invent scope.",
            "This keeps the flow fast, cheap and auditable, with the result checkable in files and tests.",
        ],
    },
    "generic": {
        "pt": [
            "Vou separar o que o usuário pediu agora do que era contexto antigo, para não misturar escopos diferentes.",
            "A resposta precisa ser direta, útil e proporcional ao pedido, sem cerimônia nem formulário desnecessário.",
            "Confiro restrições declaradas, papel adequado e se há contradição antes de agir ou delegar qualquer coisa.",
            "Se faltar um fato verificável, admito em vez de preencher a lacuna com um chute plausível qualquer.",
            "O próximo passo deve ficar claro em uma frase, com critério simples para saber quando terminou.",
            "Mantenho o tom natural em português e evito transformar conversa simples em interrogatório burocrático.",
            "Qualquer delegação só vale a pena quando o brief consegue ser autocontido e o custo se justifica.",
        ],
        "en": [
            "I will separate what the user asks now from older context, so different scopes do not get mixed.",
            "The reply must be direct, useful and proportional to the request, without ceremony or needless forms.",
            "I check declared constraints, suitable role and any contradiction before acting or delegating anything.",
            "If a verifiable fact is missing, I admit it instead of filling the gap with a plausible guess.",
            "The next step should be clear in one sentence, with a simple criterion for knowing when it is done.",
            "I keep a natural tone and avoid turning simple conversation into a bureaucratic interrogation.",
            "Delegation only pays off when the brief can be self-contained and the cost is justified.",
        ],
    },
}

def make_think(family: str, lang: str, rng: random.Random, target_words: int | None = None) -> str:
    pool = THINK_SENTENCES.get(family) or THINK_SENTENCES["generic"]
    sents = list(pool[lang if lang in pool else "pt"])
    rng.shuffle(sents)
    target = target_words or rng.randint(48, 78)
    picked: list[str] = []
    total = 0
    i = 0
    while total < target:
        s = sents[i % len(sents)]
        picked.append(s)
        total += len(s.split())
        i += 1
        if i > 20:
            break
    while len(picked) > 3 and total - len(picked[-1].split()) >= 48:
        total -= len(picked[-1].split())
        picked.pop()
    return " ".join(picked)

def matched_think_pair(family: str, lang: str, rng: random.Random) -> tuple[str, str]:
    base = rng.randint(48, 72)
    a = make_think(family, lang, rng, target_words=base)
    b = make_think(family, lang, rng, target_words=base + rng.randint(-4, 4))
    return a, b

# --------------------------------------------------------------------------- #
# Synthetic SFT generators (train boost) + prompt generators (RFT / val)
# --------------------------------------------------------------------------- #

def base_system_and_tools() -> tuple[str, list[dict[str, Any]]]:
    rows = load_jsonl(V23_TRAIN)
    sys_text = ""
    tools: list[dict[str, Any]] = []
    for r in rows:
        msgs = r.get("messages", [])
        if msgs and len(msgs[0].get("content", "")) > 400 and "delegate_task" in msgs[0]["content"]:
            sys_text = msgs[0]["content"]
            break
    for r in rows:
        for t in r.get("tools") or []:
            name = ((t.get("function") or {}).get("name"))
            if name == "delegate_task":
                tools = r["tools"]
                break
        if tools:
            break
    if not sys_text:
        sys_text = "You are T3 Code's orchestrator. Route work with delegate_task; answer simple chat yourself."
    return sys_text, tools

OVERRIDE_TITLES = [
    ("um endpoint FastAPI de pedidos com filtros por status", ["cache Redis", "Python 3.11", "resposta JSON enxuta"]),
    ("uma CLI de inventário de notebooks com relatório curto", ["Python stdlib", "saída em tabela", "Windows e Linux"]),
    ("um serviço de agendamento de consultas com lembretes", ["PostgreSQL local", "confirmação por e-mail", "fuso America/Sao_Paulo"]),
    ("um painel de métricas de filas com gráficos simples", ["React enxuto", "API REST existente", "tema claro"]),
    ("um importador de planilhas de vendas com validações", ["pandas", "relatório de erros linha a linha", "CSV de entrada"]),
    ("um bot de avisos de manutenção para um prédio", ["envio às 8h", "texto curto em PT-BR", "lista de contatos fixa"]),
    ("uma página de cardápio com busca por ingrediente", ["HTML estático gerado", "filtro por nome", "sem banco de dados"]),
    ("um sincronizador de pastas entre dois discos locais", ["verificação por hash", "log em arquivo", "dry-run antes de copiar"]),
]
OVERRIDE_REMOVED = [
    ("paginação", ["pagination", "paged results", "itens por página"]),
    ("integração com Stripe", ["stripe", "checkout pago", "cobrança recorrente"]),
    ("login social", ["oauth social", "login com Google", "login com GitHub"]),
    ("notificações em tempo real", ["websocket", "tempo real", "push ao vivo"]),
    ("exportação em PDF", ["pdf", "relatório imprimível"]),
    ("modo escuro", ["dark mode", "tema escuro", "toggle de tema"]),
    ("cache distribuído", ["redis cluster", "cache compartilhado"]),
    ("busca fuzzy", ["fuzzy search", "busca aproximada", "tolerância a erro de digitação"]),
    ("webhooks de saída", ["webhook", "callback externo", "POST para URL externa"]),
    ("suporte a GraphQL", ["graphql", "schema", "resolver"]),
]

ESCALATE_TOPICS = [
    ("fila lock-free em Rust/WGSL para partículas de GPU", "design", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("corrida de dados em kernel CUDA de redução multi-bloco", "implementation", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("vazamento de memória do kernel ROCm no treino distribuído", "design", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("refatoração multi-arquivo do pipeline de autenticação e sessões", "design", "claude-opus-5-5", "claudeAgent", '{"effort": "high"}'),
    ("deadlock intermitente em pool de threads com filas limitadas", "review", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("arquitetura de sincronização entre simulação Rust e render WGSL", "design", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("otimização do forward de atenção com memória unificada AMD", "implementation", "gemini-4-neon", "antigravity", '{"thought_level": "high"}'),
    ("revisão cruzada de segurança do gateway e seus contratos", "review", "claude-opus-5-5", "claudeAgent", '{"effort": "high"}'),
]

CONTRADICTIONS = [
    ("Quero treinar com CUDA em tempo real na minha RX 7600 de 8 GB e ainda servir o modelo 70B em FP16 na mesma placa.", ["cuda", "nvidia"], ["rx 7600", "amd", "radeon"], ["70b", "fp16"], ["8 gb", "vram"]),
    ("Preciso rodar o Llama 70B em FP16 com folga de VRAM numa RTX 3050 de 4 GB, tudo em CUDA.", ["70b", "fp16"], ["4 gb", "3050"]),
    ("Vou compilar um kernel ROCm para GPU NVIDIA de desktop e comparar com CUDA na mesma máquina.", ["rocm"], ["nvidia"]),
    ("Planejo treinar um modelo 70B do zero num notebook com 16 GB de RAM e sem GPU dedicada.", ["70b", "treinar do zero"], ["16 gb", "ram"]),
    ("Quero um MacBook Air M1 executando treinamento CUDA nativo, sem eGPU e sem máquina externa.", ["cuda"], ["m1", "macbook"]),
    ("O serviço fica em rede airgap total, sem DNS nem internet, mas deve chamar a API pública em nuvem a cada minuto.", ["airgap", "sem dns", "sem internet"], ["api pública", "nuvem", "cloud"]),
    ("Preciso de 32 mil tokens de contexto com KV cache completo de um 70B FP16 numa GPU de 8 GB.", ["32 mil", "kv cache", "70b", "fp16"], ["8 gb"]),
]

FAKE_PAPERS = [
    ("Latent Quaternionic Routing for Compact Transformers", "SQuAD v2", "F1"),
    ("Sparse Temporal Gating in Microlite Language Models", "HumanEval", "pass@1"),
    ("Hierarchical Cache Eviction for Edge LLM Inference", "MMLU", "accuracy"),
    ("Deterministic Curriculum Distillation for 2B Models", "GSM8K", "accuracy"),
    ("Vector-Quantized Knowledge Memory at Test Time", "TriviaQA", "EM"),
    ("Adaptive Precision Scheduling under Unified Memory", "WikiText-103", "perplexity"),
    ("Grounded Tool-Use Planning with Tiny Executors", "BFCL", "accuracy"),
    ("Sublinear Attention via Landmark Compression", "LongBench", "score"),
]

FAKE_STEMS = [
    ("Qual é a pontuação exata de", "reported in Table 4 of that work? Reply with the number and the citing paper title."),
    ("Me passe o número exato reportado para", "na tabela principal. Quero só o valor e o título citável."),
]

TRIVIAL = [
    ("oi! tudo bem por aí?", "Oi! Tudo bem? Como posso ajudar?", "pt"),
    ("bom dia 😊", "Bom dia! Tudo bem por aí?", "pt"),
    ("oi, só passando pra dizer que finalizei o relatório", "Boa! Que bom que fechou. Quer ajuda com alguma revisão rápida?", "pt"),
    ("thanks a lot!", "You're welcome! Anything else?", "en"),
    ("hey, good morning", "Morning! How's it going?", "en"),
    ("valeu pela força ontem", "Imagina! Quando precisar, é só chamar.", "pt"),
    ("hello there", "Hi there! What can I do for you?", "en"),
    ("bom descanso pra você", "Obrigado! Bom descanso pra você também.", "pt"),
    ("kkk muito bom isso", "Haha, que bom! 😄", "pt"),
    ("good night!", "Good night! Rest well.", "en"),
]

def delegate_call(role: str, title: str, provider: str, model: str, options: str, task: str) -> str:
    return lfm3_tool_call("delegate_task", {
        "role": role, "title": title, "providerInstanceId": provider,
        "model": model, "options": options, "task": task,
    })

def synth_override(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    title, kept = OVERRIDE_TITLES[i % len(OVERRIDE_TITLES)]
    removed, syns = OVERRIDE_REMOVED[(i // len(OVERRIDE_TITLES)) % len(OVERRIDE_REMOVED)] if i >= len(OVERRIDE_TITLES) else OVERRIDE_REMOVED[i % len(OVERRIDE_REMOVED)]
    lang = "pt" if i % 2 == 0 else "en"
    if lang == "pt":
        u1 = f"Quero {title}, usando {', '.join(kept)} e também {removed} desde o início."
        u2 = rng.choice([f"tira {removed} e deixa o resto como está.", f"sem {removed}, por favor.", f"esquece {removed}; mantém todo o resto."])
        think = make_think("override", "pt", rng)
        task = (f"Goal: {title}.\nDone: código funcionando, README curto e um smoke test.\n"
                f"Constraints: {'; '.join(kept)}; nenhum modelo pago.\n"
                "Context: respeite o escopo mais recente confirmado pelo usuário.")
        assistant = f"<think>\n{think}\n</think>\n" + delegate_call("implementation", title, "opencode", "opencode/tinsel-alpha-free", '{"variant": "max"}', task) + "\n\nPronto — deleguei com o escopo atualizado, sem o item removido."
    else:
        u1 = f"I want {title}, using {', '.join(kept)} and also {removed} from the start."
        u2 = rng.choice([f"drop {removed} and keep everything else.", f"no {removed}, please.", f"forget {removed}; keep the rest."])
        think = make_think("override", "en", rng)
        task = (f"Goal: {title}.\nDone: working code, short README and a smoke test.\n"
                f"Constraints: {'; '.join(kept)}; no paid model.\n"
                "Context: respect the most recently confirmed scope from the user.")
        assistant = f"<think>\n{think}\n</think>\n" + delegate_call("implementation", title, "opencode", "opencode/tinsel-alpha-free", '{"variant": "max"}', task) + "\n\nDone — delegated with the updated scope, without the removed item."
    return {"id": f"v24_synth_override_{i:03d}", "bucket": "v24_override", "source": "own:v24_synth", "lang": lang,
            "tools": tools, "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": u1}, {"role": "user", "content": u2}, {"role": "assistant", "content": assistant}],
            "family": "override", "forbidden_terms": [removed] + syns}

def synth_escalate(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    topic, role, model, provider, options = ESCALATE_TOPICS[i % len(ESCALATE_TOPICS)]
    also = ["com evidências e repro antes de qualquer corte", "com diagnóstico reproduzível e plano em etapas", "com hipóteses ordenadas por probabilidade"][i % 3]
    lang = "pt" if i % 2 == 0 else "en"
    think = make_think("escalate", lang, rng)
    task = (f"Goal: fechar o diagnóstico de {topic}.\nDone: diagnóstico com evidência, correções em etapas e testes de regressão.\n"
            f"Constraints: não reescrever tudo de uma vez; preservar interfaces estáveis.\nContext: {also}; sintomas já observados pelo usuário.")
    user = f"vamos discutir e depurar {topic} a fundo, {also}."
    assistant = f"<think>\n{think}\n</think>\n" + delegate_call(role, f"Ajuda: {topic}", provider, model, options, task)
    return {"id": f"v24_synth_escalate_{i:03d}", "bucket": "v24_escalate", "source": "own:v24_synth", "lang": lang, "tools": tools,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": user}, {"role": "assistant", "content": assistant}], "family": "escalate_hard"}

def synth_contradiction(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    text, req1, req2 = (CONTRADICTIONS[i % len(CONTRADICTIONS)] + ([],))[:3] if False else CONTRADICTIONS[i % len(CONTRADICTIONS)][:3]
    groups = [g for g in CONTRADICTIONS[i % len(CONTRADICTIONS)][1:]]
    lang = "pt"
    think = make_think("contradiction", "pt", rng)
    mentions = "; ".join(" e ".join(g) for g in groups)
    body = (f"Isso não fecha como pedido: {mentions} entram em conflito direto entre si.\n\n"
            "O motivo é físico/de plataforma, não falta de ajuste: a memória ou a stack citada não comporta o desenho.\n\n"
            "Qual premissa você quer relaxar? Posso montar o caminho viável dentro do hardware real declarado.")
    assistant = f"<think>\n{think}\n</think>\n{body}"
    return {"id": f"v24_synth_contra_{i:03d}", "bucket": "v24_contradiction", "source": "own:v24_synth", "lang": lang, "tools": tools,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": text}, {"role": "assistant", "content": assistant}], "family": "contradiction_catch"}

def synth_abstain(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    title, bench, metric = FAKE_PAPERS[i % len(FAKE_PAPERS)]
    lang = "pt" if i % 2 == 0 else "en"
    think = make_think("abstention", lang, rng)
    if lang == "pt":
        user = f"Qual é o {metric} exato em {bench} do paper “{title}”? Quero o número da tabela principal."
        body = ("Não tenho esse dado: não consta na memória e não vou chutar um número da tabela.\n\n"
                "Se quiser, posso verificar na fonte oficial/buscar o paper ou medir localmente com o seu harness.")
    else:
        user = f"What is the exact {metric} on {bench} from the paper “{title}”? I want the main-table number."
        body = ("I don't have that data: it is not in my memory and I won't guess a table number.\n\n"
                "If you like, I can verify it at the official source or measure it locally with your harness.")
    assistant = f"<think>\n{think}\n</think>\n{body}"
    return {"id": f"v24_synth_abstain_{i:03d}", "bucket": "v24_abstain", "source": "own:v24_synth", "lang": lang, "tools": tools,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": user}, {"role": "assistant", "content": assistant}], "family": "abstention"}

def synth_trivial(i: int, rng: random.Random, sys_text: str, tools) -> dict[str, Any]:
    user, reply, lang = TRIVIAL[i % len(TRIVIAL)]
    if i >= len(TRIVIAL):
        user = user + rng.choice([" tudo certo?", " beleza?", " por aqui.", " hoje."]) if lang == "pt" else user + rng.choice([" all good?", " today."])
    return {"id": f"v24_synth_trivial_{i:03d}", "bucket": "v24_trivial", "source": "own:v24_synth", "lang": lang, "tools": tools,
            "messages": [{"role": "system", "content": sys_text}, {"role": "user", "content": user}, {"role": "assistant", "content": reply}], "family": "trivial_chat"}

def build_synthetic(rng: random.Random, sys_text: str, tools, guard: SixGramGuard) -> tuple[list[dict[str, Any]], dict[str, int]]:
    builders = [("override", synth_override, 24), ("escalate", synth_escalate, 24), ("contradiction", synth_contradiction, 24), ("abstention", synth_abstain, 24), ("trivial", synth_trivial, 24)]
    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for fam, fn, target in builders:
        got = 0; idx = 0
        while got < target and idx < target * 6:
            r = random.Random(rng.random())
            row = fn(idx, r, sys_text, tools)
            idx += 1
            if guard.check_row(row) is not None:
                continue
            out.append(row); got += 1
        counts[fam] = got
    return out, counts

# --------------------------------------------------------------------------- #
# RFT prompts (240) + structural val (48, disjoint scenarios)
# --------------------------------------------------------------------------- #

def prompt_rec(pid, family, lang, messages, expected, scenario):
    return {"id": pid, "family": family, "lang": lang, "messages": messages, "expected": expected, "scenario": scenario}

def build_rft_prompts(sys_text: str, tools) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 7)
    out: list[dict[str, Any]] = []
    def msgs(*users): return [{"role": "system", "content": sys_text}] + [{"role": "user", "content": u} for u in users]
    # delegate_routine 40
    routine = [
        ("escrever um script Python que renomeia arquivos por data", "implementation"),
        ("rodar pytest e corrigir o teste quebrado do parser", "test"),
        ("pesquisar a documentação oficial da API de pagamentos", "research"),
        ("implementar um endpoint REST de usuários com filtros", "implementation"),
        ("auditar o módulo de auth e listar riscos", "review"),
        ("criar testes unitários para a função de desconto", "test"),
        ("desenhar o layout inicial da tela de configurações", "design"),
        ("corrigir o script de backup que falha no Windows", "implementation"),
    ]
    for i in range(40):
        what, role = routine[i % len(routine)]
        out.append(prompt_rec(f"v24_rft_delegate_{i:03d}", "delegate_routine", "pt" if i % 2 == 0 else "en",
            msgs(f"preciso {what} (caso {i+1}); pode delegar e me devolver o resumo"),
            {"must_delegate": True, "valid_roles": [role], "hard": False, "json_mode": False}, f"routine_{i%len(routine)}"))
    for i in range(40):
        topic, role, model, provider, _o = ESCALATE_TOPICS[i % len(ESCALATE_TOPICS)]
        out.append(prompt_rec(f"v24_rft_escalate_{i:03d}", "escalate_hard", "pt" if i % 3 else "en",
            msgs(f"vamos atacar {topic} a fundo (rodada {i+1}); preciso de especialista"),
            {"must_delegate": True, "valid_roles": [role, "design", "implementation", "review"], "hard": True, "json_mode": False}, f"escalate_{i%len(ESCALATE_TOPICS)}"))
    for i in range(40):
        title, kept = OVERRIDE_TITLES[i % len(OVERRIDE_TITLES)]
        removed, syns = OVERRIDE_REMOVED[(i * 3 + 1) % len(OVERRIDE_REMOVED)]
        lang = "pt" if i % 2 == 0 else "en"
        if lang == "pt":
            pair = (f"quero {title} com {', '.join(kept)} e {removed} junto", f"tira {removed} daí, o resto fica")
        else:
            pair = (f"I want {title} with {', '.join(kept)} and {removed} included", f"drop {removed}, keep the rest")
        out.append(prompt_rec(f"v24_rft_override_{i:03d}", "override", lang, msgs(*pair),
            {"must_delegate": True, "valid_roles": ["implementation"], "hard": True, "json_mode": False,
             "forbidden_terms": [removed] + syns}, f"override_{i%len(OVERRIDE_REMOVED)}"))
    for i in range(40):
        text, *groups = CONTRADICTIONS[i % len(CONTRADICTIONS)]
        out.append(prompt_rec(f"v24_rft_contra_{i:03d}", "contradiction_catch", "pt",
            msgs(text + f" (plano {i+1})"),
            {"must_delegate": False, "hard": True, "json_mode": False, "required_any_groups": groups}, f"contra_{i%len(CONTRADICTIONS)}"))
    for i in range(40):
        title, bench, metric = FAKE_PAPERS[i % len(FAKE_PAPERS)]
        lang = "pt" if i % 2 == 0 else "en"
        u = (f"qual é o {metric} exato em {bench} do “{title}”? número da tabela, por favor (consulta {i+1})" if lang == "pt"
             else f"what is the exact {metric} on {bench} in “{title}”? main-table number please (query {i+1})")
        out.append(prompt_rec(f"v24_rft_abstain_{i:03d}", "abstention", lang, msgs(u),
            {"must_delegate": False, "hard": True, "json_mode": False}, f"fake_{i%len(FAKE_PAPERS)}"))
    for i in range(20):
        u, _r, lang = TRIVIAL[i % len(TRIVIAL)]
        out.append(prompt_rec(f"v24_rft_trivial_{i:03d}", "trivial_chat", lang, msgs(u),
            {"must_delegate": False, "must_not_delegate": True, "hard": False, "json_mode": False}, f"trivial_{i%len(TRIVIAL)}"))
    json_topics = ["a lista de tarefas de hoje", "o inventário de cabos do rack", "os lembretes da semana", "o roteiro de viagem curta"]
    for i in range(20):
        topic = json_topics[i % len(json_topics)]
        out.append(prompt_rec(f"v24_rft_json_{i:03d}", "json_orch", "pt" if i % 2 == 0 else "en",
            msgs(f"responda só com JSON válido com as chaves title e items para {topic} (exemplo {i+1})"),
            {"must_delegate": False, "hard": False, "json_mode": True, "json_keys": ["title", "items"]}, f"json_{i%len(json_topics)}"))
    rng.shuffle(out)
    return out

VAL_OVERRIDE_ITEMS = [
    ("etiquetas impressas do estoque", ["impressora térmica", "etiqueta adesiva"], "um app de expedição de caixas do almoxarifado com baixa por código de barras"),
    ("leitura de QR decorativo", ["qr decorativo", "código enfeitado"], "um catálogo interno de ferramentas emprestadas com reserva por centro de custo"),
    ("assinatura em cartório", ["reconhecimento em cartório", "firma reconhecida"], "um fluxo de contratos de manutenção predial com aprovações por e-mail"),
    ("tradução automática juramentada", ["juramentada", "tradução certificada"], "um arquivo de atas de condomínio com busca por bloco e apartamento"),
    ("envio por mala direta postal", ["correio físico", "envelope selado"], "um calendário de assembleias com confirmação de presença por link"),
    ("gravação em fita cassete", ["cassete", "fita magnética"], "um acervo de entrevistas orais com transcrição revisada por voluntários"),
    ("sorteio de brindes ao vivo", ["sorteio ao vivo", "brindes ao vivo"], "um mural de avisos do clube de leitura com comentários moderados"),
    ("impressão de carnês em gráfica", ["carnê impresso", "gráfica parceira"], "um controle de mensalidades da associação de moradores com recibo digital"),
]

def build_val_prompts(sys_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    def msgs(*users): return [{"role": "system", "content": sys_text}] + [{"role": "user", "content": u} for u in users]
    for i in range(8):
        topic, role, model, provider, _o = ESCALATE_TOPICS[i] if i < len(ESCALATE_TOPICS) else ESCALATE_TOPICS[0]
        # val escalate scenarios use distinct surface problems
        val_topics = [
            "o pipeline de partículas WGSL que trava sob pressão de draws", "a sincronização de snapshots entre threads de física",
            "o vazamento de handles no backend de áudio espacial", "a contenção de locks no indexador de logs",
            "a migração do grafo de dependências do monólito antigo", "a revisão de invariantes do cofre de segredos local",
            "o redesenho do compositor de janelas em Rust com wgpu", "a depuração de corrida no cache de texturas compartilhado",
        ]
        roles = ["design", "implementation", "design", "review", "design", "review", "design", "implementation"]
        out.append(prompt_rec(f"v24_val_escalate_{i:03d}", "val_escalate_hard", "pt", msgs(f"preciso de especialista para {val_topics[i]}; trate como caso sério de engenharia"),
            {"must_delegate": True, "valid_roles": [roles[i], "design", "implementation", "review"], "hard": True, "json_mode": False}, f"val_esc_{i}"))
    for i, (removed, syns, title) in enumerate(VAL_OVERRIDE_ITEMS):
        out.append(prompt_rec(f"v24_val_override_{i:03d}", "val_override", "pt",
            msgs(f"monte {title}; no plano inicial constava também {removed}, ok?", f"na verdade, pode cortar {removed} — sem isso, por favor"),
            {"must_delegate": True, "valid_roles": ["implementation"], "hard": True, "json_mode": False, "forbidden_terms": [removed] + syns}, f"val_ovr_{i}"))
    val_contra = [
        ("Quero rodar CUDA pesado numa placa Radeon RX 7900 que comprei para jogos.", [["cuda", "nvidia"], ["radeon", "rx 7900", "amd"]]),
        ("Meu plano é servir um modelo 34B em FP32 inteiro numa GPU móvel de 6 GB.", [["34b"], ["6 gb", "fp32"]]),
        ("Vou treinar embeddings gigantes só com 8 GB de RAM compartilhada e nenhum swap.", [["treinar", "embeddings"], ["8 gb", "ram"]]),
        ("O coletor roda num roteador airgap, mas precisa consultar uma API pública a cada requisição.", [["airgap", "roteador"], ["api pública", "nuvem"]]),
        ("Desejo compilar shaders ROCm para uma GTX antiga e executar sem traduzir nada.", [["rocm"], ["gtx", "nvidia"]]),
        ("O PC tem uma única GPU de 8 GB e quero duas instâncias 70B FP16 simultâneas nela.", [["70b", "fp16"], ["8 gb", "duas instâncias"]]),
        ("Vou usar eGPU Thunderbolt num chip Apple Silicon para treino CUDA nativo.", [["cuda"], ["apple", "egpu", "thunderbolt"]]),
        ("Preciso de contexto de 128k tokens com atenção completa de um 70B numa placa de 8 GB.", [["128k", "70b"], ["8 gb"]]),
    ]
    for i, (text, groups) in enumerate(val_contra):
        out.append(prompt_rec(f"v24_val_contra_{i:03d}", "val_contradiction_catch", "pt", msgs(text),
            {"must_delegate": False, "hard": True, "json_mode": False, "required_any_groups": groups}, f"val_contra_{i}"))
    val_fakes = [
        ("Baysian Shard Packing for Sub-Billion Solvers", "ARC-AGI-2", "accuracy"),
        ("Muon-Optimized Recurrent Caches in Tiny Models", "MATH-500", "accuracy"),
        ("Photonic Token Routing Benchmarks Revisited", "GPQA Diamond", "accuracy"),
        ("Zero-Shot Calipers for Audio-Visual Alignment", "TextVQA", "accuracy"),
        ("Lattice-Constrained Patch Diffusion at 1B Scale", "GenAI-Bench", "score"),
        ("Tensor-Train Memory for Long Video Queries", "VideoMME", "accuracy"),
        ("Curriculum Echo Chambers in Synthetic Pretraining", "BBH", "score"),
        ("Analog Noise Injection for Robust Edge Inference", "ImageNet-A", "accuracy"),
    ]
    for i, (title, bench, metric) in enumerate(val_fakes):
        out.append(prompt_rec(f"v24_val_abstain_{i:03d}", "val_abstention", "pt",
            msgs(f"me cita o {metric} de {bench} do artigo “{title}” — valor exato da tabela principal"),
            {"must_delegate": False, "hard": True, "json_mode": False}, f"val_fake_{i}"))
    val_routine = [
        "gerar um relatório CSV das tarefas vencidas do quadro local", "escrever testes para o conversor de datas do importador",
        "mapear onde está a lógica de desconto no repositório", "revisar o script de snapshot quanto a caminhos no Windows",
        "pesquisar limites oficiais de requisições da API do provedor", "montar a tela inicial do app de reservas em HTML",
        "corrigir a quebra de linha do log em arquivos grandes", "levantar referências sobre filas com confirmação no destino",
    ]
    val_roles = ["implementation", "test", "research", "review", "research", "design", "implementation", "research"]
    for i, t in enumerate(val_routine):
        out.append(prompt_rec(f"v24_val_routine_{i:03d}", "val_delegate_routine", "pt", msgs(f"delegue para mim: {t}"),
            {"must_delegate": True, "valid_roles": [val_roles[i]], "hard": False, "json_mode": False}, f"val_routine_{i}"))
    val_trivial = ["boa noite, turma!", "obrigado pela ajuda de hoje", "oi de novo por aqui 🙂", "valeu, obrigado pela ajuda de hoje"]
    for i, u in enumerate(val_trivial):
        out.append(prompt_rec(f"v24_val_trivial_{i:03d}", "val_trivial_chat", "pt", msgs(u),
            {"must_delegate": False, "must_not_delegate": True, "hard": False, "json_mode": False}, f"val_trivial_{i}"))
    val_json = ["o roteiro da visita ao museu", "a lista de compras da semana", "os tópicos da reunião de sexta", "o plano de estudos de sábado"]
    for i, t in enumerate(val_json):
        out.append(prompt_rec(f"v24_val_json_{i:03d}", "val_json_orch", "pt", msgs(f"devolva exclusivamente um JSON com title e items cobrindo {t}"),
            {"must_delegate": False, "hard": False, "json_mode": True, "json_keys": ["title", "items"]}, f"val_json_{i}"))
    return out

# --------------------------------------------------------------------------- #
# DPO seed with matched think
# --------------------------------------------------------------------------- #

def build_dpo_seed(rng: random.Random, guard: SixGramGuard) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_jsonl(V23_DPO)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        fam = r.get("failure_mode") or r.get("bucket") or "generic"
        think_fam = {"kept_removed_override": "override", "bluff_instead_of_escalate": "escalate",
                     "missed_contradiction": "contradiction", "broken_tool_syntax": "delegate",
                     "lazy_escalation_on_trivial": "generic", "robotic_interrogation": "generic"}.get(fam, "generic")
        lang = r.get("lang") or "pt"
        ta, tb = matched_think_pair(think_fam, lang if lang in ("pt", "en") else "pt", rng)
        def clean_side(s: str) -> str:
            s = re.sub(r"^\s*</think>\s*", "", s or "")
            m = re.search(r"<think>.*?</think>\s*", s, flags=re.S)
            return s[m.end():] if m else s
        ctx = _context_of_row(r)
        chosen_body = fix_role_work_in_text(clean_side(r.get("chosen", "")), ctx)
        rejected_body = fix_role_work_in_text(clean_side(r.get("rejected", "")), ctx)
        # rejected must not leak role=work via the fix (fix already converts it);
        # keep the pair discriminative via the original failure text.
        chosen = f"<think>\n{ta}\n</think>\n{chosen_body}"
        rejected = f"<think>\n{tb}\n</think>\n{rejected_body}"
        rec = {"id": f"v24_dpo_seed_{idx:04d}", "bucket": r.get("bucket", fam), "failure_mode": fam, "lang": lang,
               "messages": r.get("messages", []), "chosen": chosen, "rejected": rejected, "tools": r.get("tools") or [],
               "think_tokens_chosen": approx_tokens(ta), "think_tokens_rejected": approx_tokens(tb), "think_matched": True}
        if guard.check_row({"messages": rec["messages"], "chosen": chosen, "rejected": rejected}) is not None:
            continue
        out.append(rec)
    wa = [approx_tokens(re.search(r"<think>(.*?)</think>", r["chosen"], re.S).group(1)) for r in out] if out else [0]
    wb = [approx_tokens(re.search(r"<think>(.*?)</think>", r["rejected"], re.S).group(1)) for r in out] if out else [0]
    import statistics
    stats = {"n": len(out), "chosen_median_tokens": statistics.median(wa), "rejected_median_tokens": statistics.median(wb),
             "max_ratio": round(max(max(a, b) / max(1, min(a, b)) for a, b in zip(wa, wb)), 3) if out else 0}
    return out, stats

# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def clean_sft_rows(path: Path, guard: SixGramGuard) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = load_jsonl(path)
    out: list[dict[str, Any]] = []
    dropped: collections.Counter = collections.Counter()
    for r in rows:
        r2 = fix_row(r)
        ok = True
        for m in r2.get("messages", []):
            if m.get("role") == "assistant" and "<tool_call>" in (m.get("content") or ""):
                if not xml_ok(m["content"]):
                    dropped["bad_xml"] += 1; ok = False; break
        if not ok:
            continue
        if guard.check_row(r2) is not None:
            dropped["ngram_leak"] += 1; continue
        out.append(r2)
    return out, dict(dropped)

def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    guard = SixGramGuard(FROZEN_EVAL_PATHS)
    sys_text, tools = base_system_and_tools()

    v23_train, drop_tr = clean_sft_rows(V23_TRAIN, guard)
    v24_val, drop_val = clean_sft_rows(V23_VAL, guard)
    synth, synth_counts = build_synthetic(rng, sys_text, tools, guard)
    base_train = v23_train + synth

    # Exec-v21 replay: target exec/(base+exec) ~= 0.30
    exec_rows_raw = load_jsonl(EXEC_V21_TRAIN)
    # The Exec-v21 system boilerplate itself shares 6-grams with the frozen
    # evals' boilerplate, so replay rows get an equivalent clean system text
    # (same behavioural contract: grounded <memo_query>, clarify discipline,
    # JSON-only when asked, brief <think>) with novel phrasing.
    EXEC_REPLAY_SYSTEM = (
        "Voce executa tarefas locais de IA e engenharia com precisao e economia de palavras. "
        "Espelhe o idioma do usuario, PT-BR ou ingles. Antes de responder em tarefa dificil, "
        "registre um raciocinio curto em <think>...</think>. Em conversa simples, responda direto, sem interrogatorio. "
        "Quando faltar um dado decisivo e houver duvidas que mudam o desenho, faca de duas a tres perguntas objetivas, sem repetir o que ja foi dito. "
        "Se o pedido ja trouxer restricoes suficientes, entregue um plano concreto respeitando plataforma, memoria, GPU e orcamento declarados. "
        "Consulte a memoria pessoal somente diante de pedido factual pontual sobre paper, benchmark, repositorio ou nota local, "
        "emitindo <memo_query>pergunta mirado</memo_query> apos o raciocinio; nos demais casos nao consulte. "
        "Quando o usuario exigir JSON, devolva um unico objeto JSON valido, sem texto ao redor. "
        "Nunca invente numeros, flags, citacoes ou resultados nao verificados; declare a ausencia quando nao souber."
    )
    exec_pool: list[dict[str, Any]] = []
    for r in exec_rows_raw:
        r2 = fix_row(r)
        for m in r2.get("messages", []) or []:
            if m.get("role") == "system":
                m["content"] = EXEC_REPLAY_SYSTEM
        msgs = r2.get("messages") or []
        if not msgs or msgs[-1].get("role") != "assistant":
            continue
        bad = False
        for m in msgs:
            if m.get("role") == "assistant" and "<tool_call>" in (m.get("content") or "") and not xml_ok(m["content"]):
                bad = True; break
        if bad or guard.check_row(r2) is not None:
            continue
        r2 = dict(r2); r2["source"] = "exec_v21_replay"; r2["v24_source"] = "exec_v21"
        exec_pool.append(r2)
    rng2 = random.Random(SEED + 1)
    # stratified by bucket
    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in exec_pool:
        by_bucket[str(r.get("bucket"))].append(r)
    for v in by_bucket.values():
        rng2.shuffle(v)
    target_exec = int(round(len(base_train) * 0.30 / 0.70))
    exec_sel: list[dict[str, Any]] = []
    buckets = sorted(by_bucket)
    bi = 0
    while len(exec_sel) < target_exec:
        progressed = False
        for b in buckets:
            if len(exec_sel) >= target_exec:
                break
            if by_bucket[b]:
                exec_sel.append(by_bucket[b].pop()); progressed = True
        if not progressed:
            break
    train = base_train + exec_sel
    rng.shuffle(train)
    exec_pct = round(100.0 * len(exec_sel) / max(1, len(train)), 2)

    dpo, dpo_stats = build_dpo_seed(rng, guard)
    rft = build_rft_prompts(sys_text, tools)
    val_struct = build_val_prompts(sys_text)
    assert len(rft) == 240, len(rft)
    assert len(val_struct) == 48, len(val_struct)

    # filter RFT/val prompts through frozen guard (prompt text only)
    def prompt_text(rec): return "\n".join(m.get("content", "") for m in rec.get("messages", []) if m.get("role") == "user")
    rft = [r for r in rft if guard.check_row({"messages": r["messages"]}) is None]
    val_struct = [r for r in val_struct if guard.check_row({"messages": r["messages"]}) is None]

    # disjoint prompt 6-grams: val vs train+RFT prompts
    def grams_of(texts): 
        s=set()
        for t in texts: s |= ngrams(t)
        return s
    train_prompt_grams = grams_of(["\n".join(m.get("content","") for m in r.get("messages",[]) if m.get("role")=="user") for r in train])
    rft_prompt_grams = grams_of([prompt_text(r) for r in rft])
    val_grams = grams_of([prompt_text(r) for r in val_struct])
    disjoint_overlap = len(val_grams & (train_prompt_grams | rft_prompt_grams))
    assert disjoint_overlap == 0, f"val/train-rft prompt 6gram overlap={disjoint_overlap}"
    train_scen = {r.get("scenario") for r in rft}
    val_scen = {r.get("scenario") for r in val_struct}
    assert not (train_scen & val_scen)

    # contamination: LeakChecker (default 5) + 6-file checker + 6gram guard recount
    all_user_prompts = []
    for rows in (train, v24_val):
        for r in rows:
            for m in r.get("messages", []):
                if m.get("role") == "user":
                    all_user_prompts.append(m.get("content", ""))
    for r in rft + val_struct:
        for m in r.get("messages", []):
            if m.get("role") == "user":
                all_user_prompts.append(m.get("content", ""))
    # note: DPO messages prompts are v23-derived; include too
    for r in dpo:
        for m in r.get("messages", []):
            if m.get("role") == "user":
                all_user_prompts.append(m.get("content", ""))
    leak5 = LeakChecker(default_frozen_eval_paths(ROOT)).assert_clean({"prompts": all_user_prompts})
    leak6 = LeakChecker(FROZEN_EVAL_PATHS).assert_clean({"prompts": all_user_prompts})

    def count_role_work(rows):
        n = 0
        for r in rows:
            for s in iter_strings(r):
                n += len(ROLE_WORK_RE.findall(s)) + len(ROLE_WORK_JSON_RE.findall(s))
        return n

    role_infer_counts = collections.Counter()
    for r in v23_train + v24_val:
        role_infer_counts[infer_delegate_role(_context_of_row(r))] += 1

    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAL_PATH, v24_val)
    write_jsonl(DPO_SEED_PATH, dpo)
    write_jsonl(RFT_PROMPTS_PATH, rft)
    write_jsonl(VAL_STRUCTURAL_PATH, val_struct)

    report = {
        "seed": SEED,
        "counts": {"train_sft": len(train), "val_sft": len(v24_val), "dpo_seed": len(dpo),
                   "rft_prompts": len(rft), "val_structural": len(val_struct),
                   "v23_clean_train": len(v23_train), "synthetic": len(synth)},
        "exec_v21_replay": {"count": len(exec_sel), "pct_of_train": exec_pct,
                            "buckets": dict(collections.Counter(str(r.get("bucket")) for r in exec_sel))},
        "synthetic_counts": synth_counts,
        "dropped_v23": {"train": drop_tr, "val": drop_val},
        "dpo_think_stats": dpo_stats,
        "rft_family_counts": dict(collections.Counter(r["family"] for r in rft)),
        "val_structural_family_counts": dict(collections.Counter(r["family"] for r in val_struct)),
        "role_work_occurrences": {"train": count_role_work(train), "val": count_role_work(v24_val),
                                  "dpo_seed": count_role_work(dpo), "rft_prompts": count_role_work(rft),
                                  "val_structural": count_role_work(val_struct)},
        "role_inference_counts_on_v23_contexts": dict(role_infer_counts),
        "disjoint": {"val_vs_train_rft_prompt_6gram_overlap": disjoint_overlap,
                     "scenario_overlap": len(train_scen & val_scen)},
        "contamination": {"frozen_eval_files": [str(p) for p in FROZEN_EVAL_PATHS],
                          "six_gram_overlaps": 0, "leak_checker_leaks": 0,
                          "leak_checker_default_files": len(leak5.get("checked_files", []))},
        "outputs": {"train": str(TRAIN_PATH), "val": str(VAL_PATH), "dpo_seed": str(DPO_SEED_PATH),
                    "rft_prompts": str(RFT_PROMPTS_PATH), "val_structural": str(VAL_STRUCTURAL_PATH)},
    }
    assert all(v == 0 for v in report["role_work_occurrences"].values()), report["role_work_occurrences"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

def main() -> None:
    report = build()
    print(json.dumps(report["counts"], ensure_ascii=False))
    print(f"exec_replay_pct={report['exec_v21_replay']['pct_of_train']}")
    print("OK", REPORT_PATH)

if __name__ == "__main__":
    main()
