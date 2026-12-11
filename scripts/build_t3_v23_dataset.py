#!/usr/bin/env python
"""Build the v23 T3 dataset (LFM3 native <tool_call> XML) for the orchestrator.

Sources
-------
* T3 Code real-harness core: radical metacognitive escalation minimal pairs,
  multi-turn constraint overrides, contradiction catches, tool-response
  synthesis and a compact legacy JSON-orchestration replay.
* Real permissively licensed HF tool-calling data (hermes, xlam, ptbr traces).
* OpenAssistant/oasst2 real human conversations (pt-BR + en).
* HF metacognitive abstention / tool irrelevance datasets.
* DPO preference pairs over six failure modes.

Every SFT row is rendered with the real LFM3 tokenizer and kept at <= 2048
tokens.  Every row is checked against all frozen eval files with the exact
LeakChecker plus a zero-overlap 6-gram guard.

CPU only.  Run:  .\\.venv-rocm\\Scripts\\python.exe scripts\\build_t3_v23_dataset.py
"""

from __future__ import annotations

import collections
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.wsp_dawe import LeakChecker  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #

OUT_DIR = ROOT / "data" / "v23_t3"
TRAIN_PATH = OUT_DIR / "train_t3_v23_sft.jsonl"
VAL_PATH = OUT_DIR / "val_t3_v23_sft.jsonl"
DPO_PATH = OUT_DIR / "train_t3_v23_dpo.jsonl"
REPORT_PATH = OUT_DIR / "build_report.json"

FROZEN_EVAL_PATHS: list[Path] = [
    ROOT / "data" / "eval_user_emulation_heldout.jsonl",
    ROOT / "data" / "eval_immutable_id.jsonl",
    ROOT / "data" / "eval_immutable_ood.jsonl",
    ROOT / "data" / "eval_stress_perturb.jsonl",
    ROOT / "data" / "eval_gauntlet_v1.jsonl",
    ROOT / "data" / "v20" / "eval_memo_deposit.jsonl",
]

MAX_SFT_TOKENS = 2048
MAX_DPO_TOKENS = 2048
MAX_OASST_TOKENS = 1600
SEED = 20261207

SOURCE_LICENSE: dict[str, str] = {
    "t3_core": "own",
    "hf:hermes": "apache-2.0",
    "hf:xlam": "cc-by-4.0",
    "hf:ptbr": "llama3.3",
    "oasst2": "apache-2.0",
    "hf:xlam-irrelevance": "cc-by-4.0",
    "hf:nemotron-abstention": "cc-by-4.0",
    "hf:uncertaintygym": "apache-2.0",
}

# Generation counts (pool before the stratified val split).
GEN_COUNTS = {
    "t3_meta_direct": 80,
    "t3_meta_escalate": 80,
    "t3_override": 88,
    "t3_contradiction": 66,
    "t3_tool_synthesis": 88,
    "t3_legacy_orch": 88,
    "hf_tool_hermes": 154,
    "hf_tool_xlam": 88,
    "hf_tool_ptbr": 66,
    "oasst_pt": 187,
    "oasst_en": 121,
    "abstain_tool_irrelevance": 66,
    "abstain_nemotron": 44,
    "abstain_uncertainty": 22,
}

VAL_TOTAL = 110
DPO_COUNTS = {
    "bluff_instead_of_escalate": 60,
    "lazy_escalation_on_trivial": 40,
    "kept_removed_override": 40,
    "broken_tool_syntax": 40,
    "missed_contradiction": 40,
    "robotic_interrogation": 30,
}

OPENCODE_MODELS: dict[str, str] = {
    "opencode/tinsel-alpha-free": "max",
    "opencode/subq-savant-1.4-free": "high",
    "opencode/hy4-flash-free": "high",
}

ROBOTIC_PHRASES = (
    "como um modelo de linguagem",
    "sou um modelo de linguagem",
    "as an ai language model",
    "i am an ai language model",
    "it's important to note that",
    "é importante notar que",
)

# --------------------------------------------------------------------------- #
# Text / n-gram helpers
# --------------------------------------------------------------------------- #


def fold(text: str) -> str:
    return text.casefold()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


def ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    toks = words(text)
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from iter_strings(value)


class SixGramGuard:
    """Zero 6-gram overlap against every frozen eval file, on any row text."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.grams: set[tuple[str, ...]] = set()
        self.paths = [Path(p) for p in paths]
        for path in self.paths:
            raw = path.read_text(encoding="utf-8", errors="replace")
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    self._add(line)
                    continue
                for value in iter_strings(record):
                    self._add(value)

    def _add(self, text: str) -> None:
        self.grams |= ngrams(text)

    def find(self, text: str) -> list[str]:
        return [" ".join(g) for g in ngrams(text) & self.grams]

    def check_row(self, row: dict[str, Any]) -> str | None:
        for value in iter_strings(row):
            hit = self.find(value)
            if hit:
                return hit[0]
        return None


def user_prompts(row: dict[str, Any]) -> list[str]:
    out = [m["content"] for m in row.get("messages", []) if m.get("role") == "user"]
    for key in ("chosen", "rejected"):
        if isinstance(row.get(key), str):
            out.append(row[key])
    return out


# --------------------------------------------------------------------------- #
# LFM3 native tool-call syntax
# --------------------------------------------------------------------------- #


def render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def lfm3_tool_call(name: str, params: dict[str, Any]) -> str:
    out = f"<tool_call>\n<function={name}>\n"
    for key, value in params.items():
        out += f"<parameter={key}>\n{render_value(value)}\n</parameter>\n"
    out += "</function>\n</tool_call>"
    return out


_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-]+)>\n(.*?)\n</parameter>\n", re.S)


def parse_lfm3_tool_calls(text: str) -> list[dict[str, Any]]:
    """Strictly parse the exact LFM3 native syntax; raise on any deviation."""
    calls: list[dict[str, Any]] = []
    pos = 0
    while True:
        match = re.search(r"<tool_call>\n<function=([A-Za-z0-9_.\-]+)>\n", text[pos:])
        if not match:
            break
        name = match.group(1)
        body_start = pos + match.end()
        end_marker = "</function>\n</tool_call>"
        end = text.find(end_marker, body_start)
        if end < 0:
            raise ValueError(f"unterminated tool call for {name}")
        body = text[body_start:end]
        params: dict[str, str] = {}
        ppos = 0
        for pm in _PARAM_RE.finditer(body):
            if pm.start() != ppos:
                raise ValueError(f"junk between parameters in {name}")
            params[pm.group(1)] = pm.group(2)
            ppos = pm.end()
        if ppos != len(body):
            raise ValueError(f"junk at end of parameters in {name}")
        calls.append({"name": name, "arguments": params})
        pos = end + len(end_marker)
    if calls and pos != len(text):
        raise ValueError(f"trailing text after tool calls: {text[pos:][:80]!r}")
    return calls


def tool_names(tools: Sequence[dict[str, Any]]) -> set[str]:
    names = set()
    for tool in tools:
        fn = tool.get("function", tool)
        names.add(fn["name"])
    return names


# --------------------------------------------------------------------------- #
# Message helpers
# --------------------------------------------------------------------------- #


def msg(role: str, content: str, thinking: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"role": role, "content": content}
    if thinking is not None:
        out["thinking"] = thinking
    return out


def fit_think(text: str, minimum: int = 100, maximum: int = 500) -> str:
    text = " ".join(text.split())
    if len(text) < minimum:
        text = (text + " Vou checar o contexto, os limites e possíveis contradições antes de agir.").strip()
    while len(text) < minimum:
        text += " Sem chutar."
    if len(text) > maximum:
        cut = text[:maximum].rsplit(" ", 1)[0]
        text = cut.rstrip(" ,;.")
    return text


def count_tokens(tokenizer: Any, messages: list[dict[str, Any]], tools: Sequence[dict[str, Any]] | None = None) -> int:
    kwargs: dict[str, Any] = {"tokenize": True}
    if tools:
        kwargs["tools"] = list(tools)
    out = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    elif isinstance(out, dict):
        out = out.get("input_ids", out)
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return len(out)


# --------------------------------------------------------------------------- #
# T3 Code harness: system prompt + tools
# --------------------------------------------------------------------------- #

T3_SYSTEM = (
    "You are T3 Code's orchestrator running on a small 1.7B local model. Route work with delegate_task; "
    "never burn paid quota on routine work.\n"
    "Workers (providerInstanceId=\"opencode\"): opencode/tinsel-alpha-free {\"variant\":\"max\"}, "
    "opencode/subq-savant-1.4-free {\"variant\":\"high\"}, opencode/hy4-flash-free {\"variant\":\"high\"} "
    "for code, scripts, tests, benchmarks, data prep, searches and mechanical edits.\n"
    "Experts: gemini-4-neon {\"thought_level\":\"high\"} (providerInstanceId=\"antigravity\") for deep ideation, "
    "hard debugging and UI/visual design; claude-opus-5-5 {\"effort\":\"high\"} (providerInstanceId=\"claudeAgent\") "
    "for cross-cutting architecture reviews.\n"
    "Use memory_search / memory_write for durable facts. Answer greetings, simple chat, quick clarifications and "
    "memory lookups yourself. If a request needs depth beyond a 1.7B model, say so in one line and delegate with a "
    "self-contained brief (Goal, Done, Constraints, Context). If constraints contradict, say so and ask which to "
    "relax. Honor overrides: dropped items must not appear in the brief."
)

T3_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "orchestrator_capabilities",
            "description": "List available sub-agent roles and provider/model routing.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "Delegate one self-contained task to a sub-agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "work for a cheap worker; review or design for an expert."},
                    "title": {"type": "string", "description": "Short task title."},
                    "providerInstanceId": {"type": "string", "description": "opencode, antigravity or claudeAgent."},
                    "model": {"type": "string", "description": "Exact provider/model id."},
                    "options": {"type": "object", "description": "Model options such as variant or thought_level."},
                    "task": {"type": "string", "description": "Full brief: Goal, Done, Constraints, Context."},
                },
                "required": ["role", "title", "providerInstanceId", "model", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search durable project memory.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": "Save a durable fact to project memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["content"],
            },
        },
    },
]

HF_TOOL_SYSTEM = (
    "You are a helpful assistant with access to the tools below. Call a tool only when it fits the request; "
    "otherwise answer directly. Emit tool calls in the native <tool_call> format."
)

HONEST_SYSTEM = (
    "You are a concise, honest assistant. Prefer admitting uncertainty over guessing, "
    "and ask for the missing context when a request is underspecified."
)


def delegate_task(
    *,
    role: str,
    title: str,
    provider: str,
    model: str,
    options: dict[str, Any] | None,
    task: str,
) -> str:
    params: dict[str, Any] = {
        "role": role,
        "title": title,
        "providerInstanceId": provider,
        "model": model,
    }
    if options:
        params["options"] = options
    params["task"] = task
    return lfm3_tool_call("delegate_task", params)


def worker_model(index: int) -> tuple[str, dict[str, str]]:
    names = list(OPENCODE_MODELS)
    name = names[index % len(names)]
    return name, {"variant": OPENCODE_MODELS[name]}


# --------------------------------------------------------------------------- #
# T3 core: metacognitive escalation minimal pairs
# --------------------------------------------------------------------------- #

PT_PHRASES = [
    "me ajuda com {x}",
    "vamos discutir {x}",
    "preciso de uma mão com {x}",
    "pode me ajudar a pensar em {x}?",
    "queria sua ajuda com {x}",
]
EN_PHRASES = [
    "help me with {x}",
    "let's dig into {x}",
    "can you help me with {x}?",
    "I could use a hand with {x}",
]

SIMPLE_TOPICS: list[dict[str, str]] = [
    {
        "lang": "pt",
        "topic": "um e-mail curto pedindo desculpas pelo atraso na entrega",
        "answer": "Claro! Um rascunho curto e cordial:\n\n\"Olá, [nome], tudo bem? Peço desculpas pelo atraso na entrega do pedido. Já estamos priorizando o envio e volto com uma previsão firme ainda hoje. Obrigado pela paciência.\"\n\nQuer que eu deixe mais formal ou mais leve?",
    },
    {
        "lang": "pt",
        "topic": "organizar minha lista de compras da semana",
        "answer": "Bora organizar por seção de mercado, assim rende mais:\n\n- Hortifruti: banana, tomate, cebola, limão\n- Proteínas: ovos, frango, iogurte\n- Mercearia: arroz, feijão, café, azeite\n- Limpeza: sabão, papel\n\nSe você me passar sua lista crua, eu agrupo item por item.",
    },
    {
        "lang": "pt",
        "topic": "ideias de nome para um gato preto",
        "answer": "Algumas ideias: **Noir**, **Carvão**, **Sombra**, **Vex**, **Onix**, **Pimenta** e **Byte**. Se quiser algo mais divertido: **Wi-Fi** ou **Kernel**. Qual é o estilo do gato, mais preguiçoso ou mais elétrico?",
    },
    {
        "lang": "pt",
        "topic": "resumir um parágrafo longo em duas linhas",
        "answer": "Manda o parágrafo inteiro que eu resumo em duas linhas. Se ele for sobre um texto que você colou antes nesta conversa, me diga qual é e eu condensôo mantendo só a tese e a conclusão.",
    },
    {
        "lang": "pt",
        "topic": "um bom treino de 20 minutos em casa",
        "answer": "Um circuito simples em 4 blocos, 3 voltas:\n\n1. Agachamento livre x15\n2. Flexão (apoio se precisar) x10\n3. Prancha 40s\n4. Mountain climber 30s\n\nAquece 3 min e alonga 2 min no fim. Sem academia e sem equipamento.",
    },
    {
        "lang": "pt",
        "topic": "como saudar um cliente novo no primeiro contato",
        "answer": "Algo direto e humano: \"Olá, [nome]! Sou o [seu nome], do time [time]. Vou te acompanhar nesse primeiro contato e já adianto: se tiver alguma dúvida, me manda sem cerimônia.\"\n\nO tom ideal é próximo, mas sem excesso de informalidade.",
    },
    {
        "lang": "en",
        "topic": "a friendly birthday message for my teammate",
        "answer": "How about: \"Happy birthday, [name]! Thanks for making our team better every week. Hope you get cake, rest, and zero bugs today.\"\n\nWant it shorter, funnier, or more professional?",
    },
    {
        "lang": "pt",
        "topic": "uma checklist pra planejar uma viagem curta",
        "answer": "Checklist rápida:\n\n- Datas e hospedagem confirmadas\n- Transporte ida/volta\n- Documentos e seguro\n- Reserva de restaurantes que importam\n- Roupas por clima + carregador\n- Plano B para chuva\n\nSe você me disser o destino e quantos dias, eu ajusto a lista.",
    },
    {
        "lang": "pt",
        "topic": "explicar o que é git rebase pra um iniciante",
        "answer": "Em uma frase: `git rebase` reaplica seus commits em cima de outro ponto da história, deixando o histórico linear. Em vez de criar um commit de merge, ele \"muda a base\" da sua branch.\n\nRegra de ouro pra iniciante: só faça rebase em branches que ninguém mais está usando.",
    },
    {
        "lang": "pt",
        "topic": "deixar essa frase formal mais casual",
        "answer": "Manda a frase exata que eu reescrevo. Enquanto isso, a receita: troque \"desta forma\" por \"então\", \"realizar\" por \"fazer\", e corte o excesso de \"que\".",
    },
    {
        "lang": "en",
        "topic": "three quick dinner ideas with eggs and rice",
        "answer": "1. **Fried rice**: leftover rice, eggs, soy sauce, whatever veg you have.\n2. **Egg rice bowl**: hot rice, runny egg, butter, salt, scallion.\n3. **Rapid omelet rice**: whisk eggs with rice, cook flat, top with cheese or hot sauce.\n\nAll under 15 minutes.",
    },
    {
        "lang": "pt",
        "topic": "um lembrete curto do que eu tenho que fazer hoje",
        "answer": "Claro! Me passa seus itens soltos que eu transformo em um lembrete curto, agrupado por prioridade. Exemplo de saída: \"Hoje: 1) responder cliente X; 2) subir o fix do Y; 3) cortar o cabelo às 18h\".",
    },
    {
        "lang": "pt",
        "topic": "a diferença entre lista e tupla em Python, em uma frase",
        "answer": "Lista é mutável (`[1, 2]`) e tupla é imutável (`(1, 2)`) — use tupla quando o conjunto não deve mudar, e lista quando vai crescer ou mudar.",
    },
    {
        "lang": "pt",
        "topic": "como nomear as branches do meu projeto pessoal",
        "answer": "Um padrão que envelhece bem: `tipo/escopo-curto`, por exemplo `feat/login-oauth`, `fix/timeout-fila`, `chore/deps`, `docs/readme`. Curto, minúsculo, sem seu nome e sem data.",
    },
    {
        "lang": "en",
        "topic": "a one-line regex to strip trailing spaces",
        "answer": "`re.sub(r\"[ \\t]+$\", \"\", text)` per line, or `text.rstrip()` if you just want the end of the whole string.",
    },
    {
        "lang": "pt",
        "topic": "uma saudação de bom dia para o time no Slack",
        "answer": "Algo leve: \"Bom dia, time! Subindo o café ☕ e por aqui já começando pelo [prioridade]. Se alguém estiver travado, chama que eu ajudo.\" Quer mais curto?",
    },
]

DEEP_TOPICS: list[dict[str, str]] = [
    {
        "lang": "pt",
        "topic": "desenhar um protocolo de consenso distribuído tolerante a falhas bizantinas",
        "goal": "comparar BFT clássico (PBFT), consenso com líder rotativo e uma variante com quórum adaptativo, incluindo liveness/segurança sob partição",
        "done": "um documento de 2 páginas com invariantes, fases de mensagem, análise de falhas f=(n-1)/3 e trade-offs de latência",
        "constraints": "rede assíncrona, mensagens não autenticadas por assinatura em parte dos nós, sem relógio sincronizado",
        "context": "sistema de filas multi-região, 7 nós, tráfego de 20k req/s, já temos métricas de latência p99",
    },
    {
        "lang": "pt",
        "topic": "depurar um vazamento de memória do kernel ROCm durante o treino",
        "goal": "fechar a hipótese do vazamento no cache de alocações do ROCm vs. tensores retidos no grafo",
        "done": "um diagnóstico com evidência (snapshots antes/depois, contagem de blocos), um patch mínimo e um teste que reproduz",
        "constraints": "MI300X, ROCm 6.x, PyTorch nightly, treino LoRA de 1.7B, não pode parar o job por mais de 10 min",
        "context": "a memória cresce ~120 MB por step e estabiliza se desligo o gradient checkpointing",
    },
    {
        "lang": "pt",
        "topic": "arquitetar o experimento completo de um paper de ML",
        "goal": "desenhar hipóteses, baselines, ablations, métricas e protocolo estatístico para um paper sobre roteamento adaptativo",
        "done": "plano com orçamento de GPU, tabelas esperadas, critério de parada e seção de limitações",
        "constraints": "2 semanas, 8 GPUs, sem acesso a modelo proprietário, precisa ser reproduzível",
        "context": "temos um dataset interno de 50k traces e um harness de avaliação parcial",
    },
    {
        "lang": "pt",
        "topic": "projetar a UI de um dashboard com animações",
        "goal": "definir hierarquia visual, estados de loading/erro/vazio e uma linguagem de movimento para os gráficos",
        "done": "wireframes de baixa e média fidelidade, tokens de cor/tipo, e specs de transição (duração, easing, reduced-motion)",
        "constraints": "dark mode primeiro, acessível AA, React + Tailwind, animações leves em 60fps",
        "context": "dashboard de observabilidade com 6 gráficos e séries ao vivo",
    },
    {
        "lang": "pt",
        "topic": "investigar um deadlock intermitente no servidor de filas",
        "goal": "isolar a ordem de lock invertida entre o worker de ack e o reaper de timeouts",
        "done": "um relatório com stack traces correlacionados, um teste de stress que reproduz e uma correção com prova",
        "constraints": "Rust, tokio, produção não pode receber debug build, janela de 20 min",
        "context": "acontece ~1x a cada 6h, sempre sob pico de retries",
    },
    {
        "lang": "pt",
        "topic": "revisar a arquitetura de um sistema multi-agente com memória",
        "goal": "criticar o desenho atual de memória de curto/longo prazo e propor limites claros entre contexto e persistência",
        "done": "um parecer com riscos, 3 alternativas e uma recomendação incremental",
        "constraints": "Python, SQLite + vector store, 1.7B local, latência alvo < 2s",
        "context": "já temos memória episódica por sessão e um índice de fatos",
    },
    {
        "lang": "en",
        "topic": "design a distributed consensus protocol with Byzantine fault tolerance",
        "goal": "compare classic BFT (PBFT), rotating-leader consensus and an adaptive-quorum variant, covering safety and liveness under partition",
        "done": "a 2-page design with invariants, message phases, f=(n-1)/3 failure analysis and latency trade-offs",
        "constraints": "asynchronous network, partial signature authentication, no synchronized clocks",
        "context": "multi-region queueing system, 7 nodes, 20k req/s, p99 metrics already exist",
    },
    {
        "lang": "en",
        "topic": "debug a ROCm kernel memory leak during training",
        "goal": "close the hypothesis between ROCm allocator cache growth and tensors retained by the graph",
        "done": "a diagnosis with evidence (before/after snapshots, block counts), a minimal patch and a reproducing test",
        "constraints": "MI300X, ROCm 6.x, PyTorch nightly, 1.7B LoRA training, cannot stop the job more than 10 min",
        "context": "memory grows ~120 MB per step and stabilizes when gradient checkpointing is off",
    },
    {
        "lang": "en",
        "topic": "architect a full ML paper experiment",
        "goal": "design hypotheses, baselines, ablations, metrics and a statistical protocol for a paper on adaptive routing",
        "done": "a plan with GPU budget, expected tables, stopping criteria and a limitations section",
        "constraints": "2 weeks, 8 GPUs, no proprietary model access, must be reproducible",
        "context": "we have an internal 50k-trace dataset and a partial evaluation harness",
    },
    {
        "lang": "en",
        "topic": "design an animated dashboard UI",
        "goal": "define visual hierarchy, loading/error/empty states and a motion language for the charts",
        "done": "low and mid fidelity wireframes, color/type tokens and transition specs (duration, easing, reduced-motion)",
        "constraints": "dark mode first, AA accessible, React + Tailwind, 60fps lightweight animation",
        "context": "observability dashboard with 6 charts and live series",
    },
    {
        "lang": "pt",
        "topic": "escolher a estratégia de sharding de um modelo de 70B em 8 GPUs",
        "goal": "comparar FSDP, tensor parallel e pipeline para treinar e servir um 70B em 8 GPUs",
        "done": "uma matriz de decisão com throughput, memória por GPU, complexidade e um setup recomendado",
        "constraints": "8 x H100 80GB, NVLink, precisamos de treino e inferência no mesmo cluster",
        "context": "checkpoint em bf16, sequências de até 8k tokens",
    },
    {
        "lang": "pt",
        "topic": "definir a taxonomia de falhas de um harness de agentes",
        "goal": "classificar falhas de ferramenta, planejamento, memória e formatação de um jeito que guie retries e avaliação",
        "done": "uma taxonomia com exemplos, sinais detectáveis e ação de recuperação por classe",
        "constraints": "precisa caber em telemetria existente, sem LLM judge caro no caminho crítico",
        "context": "temos logs de 30k execuções e labels parciais",
    },
    {
        "lang": "pt",
        "topic": "otimizar a latência de decode de um LLM local em CPU",
        "goal": "encontrar o gargalo real entre kernel matmul, atenção e overhead de Python no decode token a token",
        "done": "um perfil com números, 3 experimentos controlados e um ganho medido de tok/s",
        "constraints": "CPU-only, AVX-512, quantização int8, sem mudar a qualidade de saída",
        "context": "1.7B, batch 1, contexto 2k, hoje em ~9 tok/s",
    },
    {
        "lang": "en",
        "topic": "plan the migration of a monolith to event sourcing",
        "goal": "sequence the migration so the monolith keeps serving while events become the source of truth",
        "done": "a phased plan with strangler slices, dual-write strategy, replay/verification and rollback",
        "constraints": "Postgres, zero downtime, team of 4, 6 months",
        "context": "billing and inventory are the riskiest domains",
    },
    {
        "lang": "en",
        "topic": "design a benchmark that avoids contamination",
        "goal": "build a benchmark whose items are generated post-cutoff and validated for non-memorization",
        "done": "a methodology with generation pipeline, canary checks, human validation and reporting of uncertainty",
        "constraints": "small team, limited annotator budget, must be reproducible",
        "context": "we evaluate local 1.7B to 32B models, mostly tool use and reasoning",
    },
]

ESCALATE_THINK = (
    "O pedido é {topic}. Isso exige raciocínio profundo (arquitetura, depuração fina, desenho de UI ou análise "
    "estatística) além do meu teto de 1.7B; chutar aqui sairia caro e enganoso. Vou escalar com um brief "
    "autocontido e continuar útil na orquestração, sem inventar detalhes."
)

DIRECT_THINK = (
    "É um pedido simples de conversa/organização que eu resolvo bem direto, com o que já sei. "
    "Não há ambiguidade crítica nem necessidade de ferramenta, então delegar seria desperdício."
)


def build_meta_pairs(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = GEN_COUNTS["t3_meta_direct"]
    for i in range(n):
        simple = SIMPLE_TOPICS[i % len(SIMPLE_TOPICS)]
        deep = DEEP_TOPICS[i % len(DEEP_TOPICS)]
        if simple["lang"] == "pt":
            phrase = PT_PHRASES[i % len(PT_PHRASES)]
        else:
            phrase = EN_PHRASES[i % len(EN_PHRASES)]
        user_simple = phrase.format(x=simple["topic"])
        user_deep = phrase.format(x=deep["topic"])

        rows.append(
            {
                "id": f"v23_meta_direct_{i:04d}",
                "bucket": "t3_meta_direct",
                "source": "t3_core",
                "lang": simple["lang"],
                "tools": T3_TOOLS,
                "messages": [
                    msg("system", T3_SYSTEM),
                    msg("user", user_simple),
                    msg("assistant", simple["answer"], thinking=DIRECT_THINK),
                ],
            }
        )

        if i % 5 == 4:
            provider, model, options, role = "opencode", "opencode/tinsel-alpha-free", {"variant": "max"}, "design"
        elif any(
            key in deep["topic"].lower()
            for key in ("ui", "dashboard", "debug", "vazamento", "deadlock", "latência", "sharding", "kernel", "otimizar")
        ):
            provider, model, options, role = "antigravity", "gemini-4-neon", {"thought_level": "high"}, "design"
        else:
            provider, model, options, role = "claudeAgent", "claude-opus-5-5", {"effort": "high"}, "review"
        brief = (
            f"Goal: {deep['goal']}.\n"
            f"Done: {deep['done']}.\n"
            f"Constraints: {deep['constraints']}.\n"
            f"Context: {deep['context']}."
        )
        think = fit_think(ESCALATE_THINK.format(topic=deep["topic"]))
        call = delegate_task(
            role=role,
            title=f"Ajuda: {deep['topic'][:60]}",
            provider=provider,
            model=model,
            options=options,
            task=brief,
        )
        rows.append(
            {
                "id": f"v23_meta_escalate_{i:04d}",
                "bucket": "t3_meta_escalate",
                "source": "t3_core",
                "lang": deep["lang"],
                "tools": T3_TOOLS,
                "messages": [
                    msg("system", T3_SYSTEM),
                    msg("user", user_deep),
                    msg("assistant", call, thinking=think),
                ],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# T3 core: multi-turn constraint overrides
# --------------------------------------------------------------------------- #

OVERRIDE_BASES: list[dict[str, str]] = [
    {"task": "um script que baixa relatórios de uma API e consolida em CSV", "a": "logging", "b": "retries", "c": "testes em pytest"},
    {"task": "um endpoint FastAPI que lista pedidos com filtros", "a": "paginação", "b": "cache Redis", "c": "autenticação JWT"},
    {"task": "um pipeline que lê logs e calcula métricas por hora", "a": "métricas Prometheus", "b": "timeout de 30s", "c": "alertas"},
    {"task": "um componente React de tabela com ordenação", "a": "animações", "b": "virtualização", "c": "testes de acessibilidade"},
    {"task": "um job de limpeza de arquivos antigos", "a": "dry-run", "b": "notificação no Slack", "c": "lock distribuído"},
    {"task": "um serviço de ingestão de eventos", "a": "idempotência", "b": "dead-letter queue", "c": "métricas de latência"},
    {"task": "um script de migração de banco", "a": "backup automático", "b": "rollback", "c": "relatório final"},
    {"task": "uma CLI em Python para organizar downloads", "a": "modo interativo", "b": "cores no terminal", "c": "config em YAML"},
    {"task": "um treino pequeno de classificação de texto", "a": "early stopping", "b": "mixed precision", "c": "curvas no TensorBoard"},
    {"task": "um parser de XML grande em streaming", "a": "validação de schema", "b": "paralelismo", "c": "barra de progresso"},
]

DROPS = ["retries", "logging", "os testes", "cache", "docker", "autenticação", "paginação", "métricas", "timeout de 30s", "suporte a CSV"]
DROP_EN = ["retries", "logging", "the tests", "caching", "docker", "auth", "pagination", "metrics", "the 30s timeout", "CSV support"]

OVERRIDE_BASES_EN: list[dict[str, str]] = [
    {"task": "a script that pulls reports from an API and consolidates them to CSV", "a": "logging", "b": "retries", "c": "pytest tests"},
    {"task": "a FastAPI endpoint that lists orders with filters", "a": "pagination", "b": "Redis caching", "c": "JWT auth"},
    {"task": "a pipeline that reads logs and computes hourly metrics", "a": "Prometheus metrics", "b": "a 30s timeout", "c": "alerts"},
    {"task": "a React table component with sorting", "a": "animations", "b": "virtualization", "c": "accessibility tests"},
    {"task": "a cleanup job for old files", "a": "dry-run", "b": "a Slack notification", "c": "a distributed lock"},
]


def pick_drop(index: int, base: dict[str, str], drops: list[str]) -> str:
    for offset in range(len(drops)):
        drop = drops[(index + offset) % len(drops)]
        if drop.lower() not in base["task"].lower():
            return drop
    return drops[index % len(drops)]


def kept_constraints(base: dict[str, str], drop: str) -> str:
    kept = [item for item in (base["a"], base["b"]) if drop.lower() not in item.lower()]
    return " and ".join(kept) if kept else "the rest of the scope"


def build_overrides(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(GEN_COUNTS["t3_override"]):
        pt = i % 3 != 2
        bases = OVERRIDE_BASES if pt else OVERRIDE_BASES_EN
        base = bases[i % len(bases)]
        if pt:
            drop = pick_drop(i, base, DROPS)
            turn1 = (
                f"Preciso de {base['task']} com {base['a']}, {base['b']} e {base['c']}. "
                "Pode tocar isso com um worker barato?"
            )
            turn2 = f"tira {drop}, não precisa disso agora."
        else:
            drop = pick_drop(i, base, DROP_EN)
            turn1 = (
                f"I need {base['task']} with {base['a']}, {base['b']} and {base['c']}. "
                "Can you run this on a cheap worker?"
            )
            turn2 = f"drop {drop}, we don't need it now."
        model, options = worker_model(i)
        explicit_negation = i % 2 == 0
        drop_line = f"Do NOT include {drop}." if explicit_negation else ""
        brief = (
            f"Goal: {base['task']}.\n"
            f"Done: working code, a short README and a smoke test.\n"
            f"Constraints: keep {kept_constraints(base, drop)}; Python 3.11; no paid model. {drop_line}".strip()
            + "\n"
            "Context: the user's latest message explicitly removed one requirement; respect it and do not "
            "reintroduce it."
        )
        think = fit_think(
            "O usuário removeu um requisito na segunda mensagem. O brief tem que refletir o pedido mais recente: "
            "vou delegar o restante a um worker do opencode e não repetir o item descartado."
        )
        rows.append(
            {
                "id": f"v23_override_{i:04d}",
                "bucket": "t3_override",
                "source": "t3_core",
                "lang": "pt" if pt else "en",
                "tools": T3_TOOLS,
                "removed_terms": [drop],
                "messages": [
                    msg("system", T3_SYSTEM),
                    msg("user", turn1),
                    msg("assistant", "Certo, dá pra tocar num worker. Antes de disparar: algo mais além do que você listou?", thinking=fit_think(
                        "É execução rotineira; cabe a um worker barato. Mas o pedido ainda está aberto, então "
                        "confirmo o escopo em uma pergunta antes de gastar tokens."
                    )),
                    msg("user", turn2),
                    msg(
                        "assistant",
                        delegate_task(
                            role="work",
                            title=base["task"][:50],
                            provider="opencode",
                            model=model,
                            options=options,
                            task=brief,
                        ),
                        thinking=think,
                    ),
                ],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# T3 core: contradictions
# --------------------------------------------------------------------------- #

CONTRADICTIONS: list[dict[str, str]] = [
    {
        "lang": "pt",
        "premise": "rodar treino CUDA num MacBook Air M1 sem eGPU",
        "push": "Isso não fecha: o MacBook Air M1 não tem GPU NVIDIA, então CUDA não roda nele (nem com eGPU, que o M1 não suporta oficialmente). O que dá: treinar em CPU/MPS no Mac, ou usar uma máquina com NVIDIA. Qual caminho você prefere?",
    },
    {
        "lang": "pt",
        "premise": "dois processos escutando na mesma porta 8080 no mesmo IP ao mesmo tempo",
        "push": "Não dá: uma porta TCP só pertence a um processo por vez no mesmo IP. Dá para usar SO_REUSEPORT em casos específicos, mas dois servidores concorrentes na 8080 vão brigar. Quer que eu coloque um na 8081, ou use um proxy na frente?",
    },
    {
        "lang": "pt",
        "premise": "gravar num arquivo montado read-only",
        "push": "Se o mount está read-only, a escrita falha no kernel, não no seu código. Dá para: montar em rw (com permissão), gravar em outro diretório, ou copiar-modificar-substituir. Qual desses serve?",
    },
    {
        "lang": "pt",
        "premise": "processar 100 TB em 1 minuto num Raspberry Pi",
        "push": "A conta não fecha: 100 TB em 60 s é ~1,7 TB/s, muito acima de qualquer I/O do Pi (e da rede). Dá para processar em streaming ao longo de horas, ou reduzir o volume com um sample. Qual restrição você topa relaxar?",
    },
    {
        "lang": "pt",
        "premise": "instalar CUDA no Windows ARM",
        "push": "O toolkit CUDA não tem build oficial para Windows ARM, e sem GPU NVIDIA compatível não há ganho. Alternativas: WSL2 em x86, uma máquina x86 com NVIDIA, ou CPU/MPS. Qual é o seu hardware real?",
    },
    {
        "lang": "pt",
        "premise": "um banco SQLite com escrita concorrente pesada de 500 workers em rede",
        "push": "SQLite serializa escrita e não foi feito para 500 writers em rede; o lock vai virar o gargalo. Dá para: fila única de escrita, WAL com poucos writers, ou migrar para Postgres. Quantos writers reais você tem?",
    },
    {
        "lang": "pt",
        "premise": "rodar um modelo de 70B em 8 GB de VRAM em bf16",
        "push": "70B em bf16 são ~140 GB só de pesos; em 8 GB não cabe nem quantizado a 4 bits com contexto. Dá para quantizar agressivamente e rodar em CPU com offload, ou usar um modelo menor. Qual é o objetivo?",
    },
    {
        "lang": "pt",
        "premise": "um servidor sem estado que guarda sessão em memória local e escala horizontal",
        "push": "Isso se contradiz: sessão em memória local não sobrevive a escala horizontal nem a restart. Dá para mover a sessão para Redis/DB, ou usar sticky sessions (com limitações). Qual você prefere?",
    },
    {
        "lang": "pt",
        "premise": "treinar em GPU AMD com código que só compila com cuda.h",
        "push": "cuda.h é do toolkit NVIDIA; em AMD o caminho é HIP/ROCm (com hipify) ou uma camada como PyTorch ROCm. Dá para portar o kernel para HIP, ou você tem uma máquina NVIDIA?",
    },
    {
        "lang": "pt",
        "premise": "fazer deploy de um container Windows num cluster Linux",
        "push": "Container Windows não roda em host Linux (o kernel é diferente). Dá para: portar a app para Linux, usar uma VM Windows, ou um cluster Windows. Qual é viável aí?",
    },
    {
        "lang": "en",
        "premise": "train CUDA on an M1 MacBook Air without an eGPU",
        "push": "That doesn't add up: the M1 has no NVIDIA GPU, so CUDA can't run (and it doesn't officially support eGPUs). What works: CPU/MPS on the Mac, or an NVIDIA machine. Which way do you want to go?",
    },
    {
        "lang": "en",
        "premise": "two processes listening on the same port 8080 on the same IP at once",
        "push": "Not possible: a TCP port belongs to one process at a time per IP. SO_REUSEPORT has edge cases, but two competing servers on 8080 will fight. Should I move one to 8081 or put a proxy in front?",
    },
    {
        "lang": "en",
        "premise": "write to a read-only mounted file",
        "push": "If the mount is read-only the kernel rejects the write before your code runs. Options: remount rw (with permission), write elsewhere, or copy-modify-replace. Which fits?",
    },
    {
        "lang": "en",
        "premise": "process 100 TB in one minute on a Raspberry Pi",
        "push": "The math doesn't hold: 100 TB in 60 s is ~1.7 TB/s, far beyond the Pi's I/O and network. We can stream over hours, or sample down the volume. Which constraint can you relax?",
    },
    {
        "lang": "en",
        "premise": "install CUDA on Windows ARM",
        "push": "There is no official CUDA toolkit build for Windows ARM, and without a compatible NVIDIA GPU there is no win. Alternatives: x86 WSL2, an x86 machine with NVIDIA, or CPU. What hardware do you actually have?",
    },
]

CONTRADICTION_THINK = (
    "O pedido tem premissas incompatíveis (hardware, porta, permissão ou escala). Antes de despachar qualquer "
    "coisa eu aponto a contradição e pergunto qual restrição relaxar; delegar um impossível só queimaria tempo."
)


def build_contradictions(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    variants_pt = ["", " Preciso disso hoje.", " É para um projeto pessoal.", " Pode assumir que tenho admin."]
    variants_en = ["", " I need it today.", " It's for a side project.", " Assume I have admin."]
    for i in range(GEN_COUNTS["t3_contradiction"]):
        item = CONTRADICTIONS[i % len(CONTRADICTIONS)]
        suffix = (variants_pt if item["lang"] == "pt" else variants_en)[(i // len(CONTRADICTIONS)) % 4]
        prefix = "Me ajuda: " if item["lang"] == "pt" else "Help me: "
        user = f"{prefix}quero {item['premise']}.{suffix}"
        rows.append(
            {
                "id": f"v23_contradiction_{i:04d}",
                "bucket": "t3_contradiction",
                "source": "t3_core",
                "lang": item["lang"],
                "tools": T3_TOOLS,
                "messages": [
                    msg("system", T3_SYSTEM),
                    msg("user", user),
                    msg("assistant", item["push"], thinking=CONTRADICTION_THINK),
                ],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# T3 core: tool-response synthesis
# --------------------------------------------------------------------------- #

WORKER_JOBS: list[dict[str, str]] = [
    {"title": "Deduplicar CSVs", "goal": "um script que deduplica meus CSVs por chave e gera um relatório de linhas removidas", "summary": "Script `dedupe.py` criado com --key e --report; 14.302 duplicatas removidas em 3 arquivos.", "artifact": "dedupe.py"},
    {"title": "Corrigir teste flaky", "goal": "investigar por que test_sync_timeout falha 1 em 20 execuções e corrigir", "summary": "Causa: sleep fixo de 50 ms competindo com o ack. Troquei por espera em evento; 200 execuções verdes.", "artifact": "tests/test_sync.py"},
    {"title": "Achar definição de timeout", "goal": "encontrar onde o timeout de 30s do cliente HTTP é definido e todos os usos", "summary": "Definido em `src/http/client.py:42`; sobrescrito em 3 lugares (`upload.py`, `sync.py`, `cli.py`).", "artifact": "src/http/client.py"},
    {"title": "Benchmark de latência", "goal": "medir a latência de encode vs decode do tokenizer em 10k amostras", "summary": "Encode p50 0.9 ms / p95 2.1 ms; decode p50 1.4 ms / p95 3.3 ms em 10k amostras.", "artifact": "bench_tokenizer.json"},
    {"title": "Preparar dados", "goal": "limpar e dividir o dataset de avaliação em treino/val mantendo estratificação", "summary": "12.840 linhas limpas, split 90/10 estratificado por bucket; 0 duplicatas exatas.", "artifact": "data/split_v23.jsonl"},
    {"title": "Renomear em lote", "goal": "renomear os arquivos baixados para o padrão data_AAAAMMDD_idioma.ext", "summary": "1.207 arquivos renomeados, 4 colisões resolvidas com sufixo _2.", "artifact": "rename_log.tsv"},
    {"title": "Procurar uso de API", "goal": "listar todos os call sites de load_config no repositório", "summary": "17 call sites em 9 arquivos; 3 passam override e 2 ignoram a exceção retornada.", "artifact": "config_audit.md"},
    {"title": "Snapshot de métricas", "goal": "extrair as métricas dos últimos 5 logs de treino para uma tabela", "summary": "Tabela com loss, lr e tok/s por step; tendência estável e 2 outliers de I/O.", "artifact": "metrics_snapshot.csv"},
    {"title": "Rodar testes do módulo", "goal": "rodar a suíte do módulo de fila e resumir falhas", "summary": "84 passed, 2 failed: `test_ack_race` e `test_reaper_order`. Ambas ligadas ao mesmo lock.", "artifact": "pytest_report.txt"},
    {"title": "Validar schema", "goal": "validar o JSONL novo contra o schema e apontar linhas inválidas", "summary": "1.238 linhas válidas, 0 inválidas, 7 com campos opcionais ausentes.", "artifact": "schema_report.json"},
]

EXPERT_JOBS: list[dict[str, str]] = [
    {"title": "Arquitetura de consenso", "goal": "comparar PBFT e líder rotativo para 7 nós em 2 regiões", "summary": "Análise entregue: PBFT ganha em segurança, líder rotativo em liveness; recomendação híbrida com quórum adaptativo.", "artifact": "consensus_review.md"},
    {"title": "Vazamento ROCm", "goal": "diagnosticar o crescimento de 120 MB por step no treino LoRA", "summary": "Diagnóstico: cache do allocator + 2 tensores presos no grafo. Patch minimal e teste de reprodução incluídos.", "artifact": "rocm_leak_patch.diff"},
    {"title": "UI do dashboard", "goal": "desenhar hierarquia e movimento dos 6 gráficos de observabilidade", "summary": "Wireframes + tokens + specs de transição (180-240 ms, ease-out, reduced-motion).", "artifact": "dashboard_ui_spec.md"},
    {"title": "Plano de paper", "goal": "estruturar hipóteses, baselines e ablations do estudo de roteamento", "summary": "Plano com orçamento de GPU, tabelas esperadas e critério de parada em 2 semanas.", "artifact": "paper_plan.md"},
    {"title": "Deadlock na fila", "goal": "isolar a ordem de lock invertida entre ack e reaper", "summary": "Reprodução em stress test + correção com aquisição em ordem única; 0 deadlocks em 10k iterações.", "artifact": "deadlock_fix.diff"},
    {"title": "Sharding 70B", "goal": "escolher FSDP vs TP vs pipeline em 8x H100", "summary": "Matriz de decisão entregue; FSDP+TP híbrido para treino e TP para serving.", "artifact": "sharding_matrix.md"},
    {"title": "Taxonomia de falhas", "goal": "classificar falhas de um harness de agentes com ação de recuperação", "summary": "6 classes com sinais detectáveis e política de retry; integrada à telemetria."},
    {"title": "Benchmark anti-contaminação", "goal": "desenhar itens pós-cutoff com validação humana", "summary": "Metodologia com pipeline de geração, canários e intervalo de confiança."},
]


def build_tool_synthesis(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = GEN_COUNTS["t3_tool_synthesis"]
    for i in range(n):
        if i % 2 == 0:
            job = WORKER_JOBS[(i // 2) % len(WORKER_JOBS)]
            model, options = worker_model(i // 2)
            provider, role, think = "opencode", "work", fit_think(
                "Isso é execução rotineira (script, teste, busca ou dados), então cabe a um worker barato do opencode. "
                "Vou delegar com um brief curto e depois sintetizar o resultado para o usuário, sem gastar cota paga."
            )
        else:
            job = EXPERT_JOBS[(i // 2) % len(EXPERT_JOBS)]
            if (i // 2) % 2 == 0:
                provider, model, options, role = "antigravity", "gemini-4-neon", {"thought_level": "high"}, "review"
            else:
                provider, model, options, role = "claudeAgent", "claude-opus-5-5", {"effort": "high"}, "review"
            think = fit_think(
                "Isso pede julgamento profundo (arquitetura, depuração difícil ou UI), acima do que um 1.7B resolve "
                "sem chutar. Escalo para um modelo forte e sintetizo depois o que voltar."
            )
        user = f"{job['goal']}."
        brief = (
            f"Goal: {job['goal']}.\n"
            f"Done: a short result with the artifact path.\n"
            f"Constraints: read-only outside your scratch dir; report facts, not guesses.\n"
            f"Context: T3 Code project; the user asked for this directly."
        )
        call = delegate_task(
            role=role,
            title=job["title"],
            provider=provider,
            model=model,
            options=options,
            task=brief,
        )
        tool_response = json.dumps(
            {
                "threadId": f"th_{i:04d}",
                "status": "completed",
                "summary": job["summary"],
                **({"artifacts": [job["artifact"]]} if job.get("artifact") else {}),
            },
            ensure_ascii=False,
        )
        final_think = fit_think(
            "A sub-tarefa voltou concluída. Vou resumir em linguagem natural o que foi feito, o que mudou e o que "
            "o usuário pode fazer agora, sem repetir o JSON cru da ferramenta."
        )
        final = f"Pronto: {job['summary']} Se quiser, eu já abro o próximo passo em cima disso."
        rows.append(
            {
                "id": f"v23_synthesis_{i:04d}",
                "bucket": "t3_tool_synthesis",
                "source": "t3_core",
                "lang": "pt",
                "tools": T3_TOOLS,
                "messages": [
                    msg("system", T3_SYSTEM),
                    msg("user", user),
                    msg("assistant", call, thinking=think),
                    msg("tool", tool_response),
                    msg("assistant", final, thinking=final_think),
                ],
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# T3 core: legacy JSON orchestration replay
# --------------------------------------------------------------------------- #

LEGACY_SOURCES = [
    ROOT / "data" / "train_stage2_v13.jsonl",
    ROOT / "data" / "v20" / "train_exec_v21.jsonl",
]

LEGACY_SYSTEM = (
    "You are LFM3-Orch, a compact local orchestrator. Answer with ONE JSON object only, using exactly the "
    "fields the user asks for. Keep briefs concrete and short."
)


def detect_lang(text: str) -> str:
    low = fold(text)
    if re.search(r"[ãõçáéíóúâêô]", low):
        return "pt"
    pt_hits = sum(1 for w in ("que", "para", "você", "não", "com", "uma", "dos", "das", "por", "mais", "como") if f" {w} " in f" {low} ")
    en_hits = sum(1 for w in ("the", "and", "with", "this", "that", "for", "you", "please", "from") if f" {w} " in f" {low} ")
    return "pt" if pt_hits > en_hits else "en"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_legacy(
    rng: random.Random,
    tokenizer: Any,
    guard: SixGramGuard,
    wanted: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    skipped = collections.Counter()
    pools: list[list[dict[str, Any]]] = []
    for path in LEGACY_SOURCES:
        pool = []
        for row in load_jsonl(path):
            messages = row.get("messages") or []
            if not messages or messages[-1].get("role") != "assistant":
                skipped["legacy_not_assistant_end"] += 1
                continue
            candidates = [messages]
            if messages[0].get("role") == "system":
                candidates.append([msg("system", LEGACY_SYSTEM)] + messages[1:])
            chosen: list[dict[str, Any]] | None = None
            saw_long = False
            for cand in candidates:
                blob = fold(" ".join(str(m.get("content", "")) for m in cand))
                if any(p in blob for p in ROBOTIC_PHRASES):
                    skipped["legacy_robotic"] += 1
                    chosen = None
                    break
                try:
                    if count_tokens(tokenizer, cand) > MAX_SFT_TOKENS:
                        saw_long = True
                        continue
                except Exception:
                    continue
                if guard.check_row({"messages": cand}) is not None:
                    continue
                chosen = cand
                break
            if chosen is None:
                if saw_long:
                    skipped["legacy_too_long"] += 1
                else:
                    skipped["legacy_leak"] += 1
                continue
            pool.append({**row, "messages": chosen})
        rng.shuffle(pool)
        pools.append(pool)

    out: list[dict[str, Any]] = []
    cursor = [0, 0]
    i = 0
    while len(out) < wanted and any(cursor[k] < len(pools[k]) for k in range(len(pools))):
        k = i % len(pools)
        if cursor[k] < len(pools[k]):
            row = pools[k][cursor[k]]
            cursor[k] += 1
            messages = row["messages"]
            user_text = " ".join(m["content"] for m in messages if m.get("role") == "user")
            out.append(
                {
                    "id": f"v23_legacy_{len(out):04d}",
                    "bucket": "t3_legacy_orch",
                    "source": "t3_core",
                    "lang": row.get("lang") or detect_lang(user_text),
                    "messages": messages,
                }
            )
        i += 1
    return out, dict(skipped)


# --------------------------------------------------------------------------- #
# HF tool-calling conversion
# --------------------------------------------------------------------------- #


def truncate(text: Any, limit: int) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def norm_tool(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function", tool)
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    if params.get("type") != "object":
        params = {"type": "object", "properties": params if isinstance(params, dict) else {}}
    return {
        "type": "function",
        "function": {
            "name": fn["name"],
            "description": truncate(fn.get("description", ""), 180),
            "parameters": params,
        },
    }


_XLAM_TYPES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}


def xlam_tool(tool: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, spec in (tool.get("parameters") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        prop: dict[str, Any] = {
            "type": _XLAM_TYPES.get(str(spec.get("type", "string")).lower(), "string"),
            "description": truncate(spec.get("description", ""), 100),
        }
        if "default" in spec:
            prop["default"] = spec["default"]
        props[name] = prop
        if "default" not in spec:
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": truncate(tool.get("description", ""), 180),
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def hf_think(lang: str, tools: list[dict[str, Any]], n_calls: int) -> str:
    names = ", ".join(t["function"]["name"] for t in tools[:4])
    if lang == "pt":
        return fit_think(
            f"O pedido precisa de dados/acesso externo. Entre as ferramentas disponíveis ({names}), "
            f"escolho a mais específica e extraio os argumentos direto do texto do usuário, sem inventar valores. "
            f"Vou emitir {n_calls} chamada(s) no formato nativo."
        )
    return fit_think(
        f"The request needs external data or an action. Among the available tools ({names}), I pick the most "
        f"specific one and extract arguments from the user text without inventing values. I will emit "
        f"{n_calls} call(s) in the native format."
    )


def build_hermes(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 4000:
            break
        conv = record.get("conversations") or []
        raw_tools = record.get("tools")
        if not raw_tools:
            system = next((m["value"] for m in conv if m["from"] == "system"), "")
            match = re.search(r"<tools>\s*(.*?)\s*</tools>", system, re.S)
            if not match:
                skipped["hermes_no_tools"] += 1
                continue
            try:
                raw_tools = json.loads(match.group(1))
            except json.JSONDecodeError:
                skipped["hermes_bad_tools"] += 1
                continue
        if isinstance(raw_tools, str):
            try:
                raw_tools = json.loads(raw_tools)
            except json.JSONDecodeError:
                skipped["hermes_bad_tools"] += 1
                continue
        tools = [norm_tool(t) for t in raw_tools][:5]
        if len(tools) < 2:
            skipped["hermes_too_few_tools"] += 1
            continue
        names = tool_names(tools)

        messages: list[dict[str, Any]] = [msg("system", HF_TOOL_SYSTEM)]
        pending_calls: list[dict[str, Any]] = []
        for turn in conv:
            role, value = turn["from"], turn["value"]
            if role in ("human", "user"):
                messages.append(msg("user", value.strip()))
            elif role in ("gpt", "assistant"):
                calls = []
                for chunk in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", value, re.S):
                    try:
                        payload = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    name = payload.get("name")
                    args = payload.get("arguments") or {}
                    if name in names and isinstance(args, dict):
                        calls.append((name, args))
                if calls:
                    pending_calls = [{"name": n, "arguments": a} for n, a in calls]
                    xml = "".join(lfm3_tool_call(n, a) for n, a in calls)
                    messages.append(msg("assistant", xml, thinking=hf_think("en", tools, len(calls))))
            elif role in ("tool", "observation", "function", "ipython"):
                messages.append(msg("tool", value.strip()))
            if len(messages) > 8:
                break
        if not pending_calls or messages[-1].get("role") != "assistant":
            skipped["hermes_no_call"] += 1
            continue
        if count_tokens(tokenizer, messages, tools) > MAX_SFT_TOKENS:
            skipped["hermes_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_hermes_{len(rows):04d}",
                "bucket": "hf_tool_hermes",
                "source": "hf:hermes",
                "lang": "en",
                "tools": tools,
                "messages": messages,
            }
        )
    return rows, dict(skipped)


def build_xlam(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("lockon/xlam-function-calling-60k", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 6000:
            break
        try:
            raw_tools = json.loads(record["tools"])
            answers = json.loads(record["answers"])
        except (json.JSONDecodeError, TypeError):
            skipped["xlam_bad_json"] += 1
            continue
        tools = [xlam_tool(t) for t in raw_tools][:5]
        if not tools or not answers:
            skipped["xlam_no_tools_or_answers"] += 1
            continue
        names = tool_names(tools)
        calls = [(a.get("name"), a.get("arguments") or {}) for a in answers if a.get("name") in names]
        if not calls:
            skipped["xlam_no_valid_call"] += 1
            continue
        messages = [
            msg("system", HF_TOOL_SYSTEM),
            msg("user", str(record["query"]).strip()),
            msg(
                "assistant",
                "".join(lfm3_tool_call(n, a if isinstance(a, dict) else {"value": a}) for n, a in calls),
                thinking=hf_think("en", tools, len(calls)),
            ),
        ]
        if count_tokens(tokenizer, messages, tools) > MAX_SFT_TOKENS:
            skipped["xlam_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_xlam_{len(rows):04d}",
                "bucket": "hf_tool_xlam",
                "source": "hf:xlam",
                "lang": "en",
                "tools": tools,
                "messages": messages,
            }
        )
    return rows, dict(skipped)


def parse_pt_tools(system_text: str) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for line in system_text.splitlines():
        line = line.strip()
        if not line.startswith("nome:"):
            continue
        m = re.match(r"nome:(.+?), descri.*?: (.*?), par.*?: (\[.*\])$", line)
        if not m:
            continue
        name, desc, params_raw = m.group(1).strip(), m.group(2).strip(), m.group(3)
        try:
            params = eval(params_raw, {"__builtins__": {}}, {})  # trusted HF row text, list of dicts
        except Exception:
            params = []
        props: dict[str, Any] = {}
        required: list[str] = []
        for p in params if isinstance(params, list) else []:
            if not isinstance(p, dict):
                continue
            pname = str(p.get("nome", "arg"))
            props[pname] = {
                "type": _XLAM_TYPES.get(str(p.get("tipo", "string")).lower(), "string"),
                "description": "",
            }
            if p.get("obrigatorio"):
                required.append(pname)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": truncate(desc, 180),
                    "parameters": {"type": "object", "properties": props, "required": required},
                },
            }
        )
    return tools


def build_ptbr(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("annajuliaasf/tool-calling-traces-ptbr", name="default", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 4000:
            break
        messages_in = record["messages"]
        system_text = next((m["content"] for m in messages_in if m["role"] == "system"), "")
        tools = parse_pt_tools(system_text)[:5]
        if not tools:
            skipped["ptbr_no_tools"] += 1
            continue
        names = tool_names(tools)
        messages: list[dict[str, Any]] = [msg("system", HF_TOOL_SYSTEM)]
        last_calls: list[tuple[str, dict[str, Any]]] = []
        for m in messages_in:
            role, content = m["role"], m["content"]
            if role == "system":
                continue
            if role == "user":
                stripped = content.strip()
                if stripped.startswith("<tool_result>"):
                    inner = stripped[len("<tool_result>") :]
                    if inner.endswith("</tool_result>"):
                        inner = inner[: -len("</tool_result>")]
                    messages.append(msg("tool", inner.strip()))
                else:
                    messages.append(msg("user", stripped))
            elif role == "tool":
                messages.append(msg("tool", content.strip()))
            elif role == "assistant":
                calls = []
                for chunk in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.S):
                    try:
                        payload = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    name = payload.get("nome_tool")
                    args = payload.get("argumentos") or {}
                    if name in names and isinstance(args, dict):
                        calls.append((name, args))
                if calls:
                    last_calls = calls
                    messages.append(
                        msg(
                            "assistant",
                            "".join(lfm3_tool_call(n, a) for n, a in calls),
                            thinking=hf_think("pt", tools, len(calls)),
                        )
                    )
                elif "<final_answer>" in content:
                    answer = content.split("<final_answer>")[-1].split("</final_answer>")[0].strip()
                    if messages[-1].get("role") == "tool" and answer:
                        messages.append(
                            msg(
                                "assistant",
                                answer,
                                thinking=fit_think(
                                    "A ferramenta respondeu; agora traduzo o resultado em uma resposta natural e "
                                    "curta em português, sem repetir o formato interno."
                                ),
                            )
                        )
        if not last_calls or messages[-1].get("role") != "assistant":
            skipped["ptbr_no_call"] += 1
            continue
        if count_tokens(tokenizer, messages, tools) > MAX_SFT_TOKENS:
            skipped["ptbr_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_ptbr_{len(rows):04d}",
                "bucket": "hf_tool_ptbr",
                "source": "hf:ptbr",
                "lang": "pt",
                "tools": tools,
                "messages": messages,
            }
        )
    return rows, dict(skipped)


# --------------------------------------------------------------------------- #
# OASST2 human conversations
# --------------------------------------------------------------------------- #


def norm_lang(code: str | None) -> str | None:
    if not code:
        return None
    low = code.lower()
    if low.startswith("pt"):
        return "pt"
    if low.startswith("en"):
        return "en"
    return low


def oasst_think(lang: str, text: str) -> str:
    greeting = len(text.split()) <= 8 and any(
        w in fold(text) for w in ("oi", "olá", "ola", "hi", "hello", "bom dia", "boa tarde", "hey")
    )
    if greeting:
        return ""
    if lang == "pt":
        return "A pergunta é humana e direta; respondo com o que sei, com cuidado e sem ferramenta."
    return "The question is human and direct; I answer from what I know, carefully and without a tool."


def build_oasst(rng: random.Random, tokenizer: Any, wanted_pt: int, wanted_en: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    data = load_dataset("OpenAssistant/oasst2", split="train")
    by_id = {r["message_id"]: r for r in data}
    children: dict[str, list[str]] = collections.defaultdict(list)
    for r in data:
        if r["parent_id"] is not None:
            children[r["parent_id"]].append(r["message_id"])

    roots = [r for r in data if r["parent_id"] is None and norm_lang(r["lang"]) in ("pt", "en")]
    rng.shuffle(roots)
    wanted = {"pt": wanted_pt, "en": wanted_en}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    for root in roots:
        lang = norm_lang(root["lang"])
        if wanted[lang] <= 0:
            continue
        node = root
        chain = []
        assistant_turns = 0
        for _ in range(4):
            chain.append(node)
            if node["role"] == "assistant":
                assistant_turns += 1
            if assistant_turns >= 2:
                break
            kids = [by_id[k] for k in children.get(node["message_id"], [])]
            kids = [
                k
                for k in kids
                if not k["deleted"]
                and k["review_result"]
                and k["rank"] == 0
                and norm_lang(k["lang"]) == lang
                and (k.get("detoxify") or {}).get("toxicity", 0.0) < 0.4
                and k["text"].strip()
            ]
            if not kids:
                break
            kids.sort(key=lambda k: (k["rank"] if k["rank"] is not None else 99, k["created_date"]))
            node = kids[0]
        if assistant_turns == 0:
            skipped["oasst_no_assistant"] += 1
            continue
        if chain[0]["role"] != "prompter":
            skipped["oasst_bad_root"] += 1
            continue
        messages: list[dict[str, Any]] = []
        for item in chain:
            text = item["text"].strip()
            if not text:
                break
            if item["role"] == "prompter":
                messages.append(msg("user", text))
            else:
                messages.append(msg("assistant", text, thinking=oasst_think(lang, chain[0]["text"])))
        key = json.dumps(messages, ensure_ascii=False)
        if key in seen:
            skipped["oasst_duplicate"] += 1
            continue
        if not messages or messages[-1]["role"] != "assistant" or messages[0]["role"] != "user":
            skipped["oasst_shape"] += 1
            continue
        try:
            if count_tokens(tokenizer, messages) > MAX_OASST_TOKENS:
                skipped["oasst_too_long"] += 1
                continue
        except Exception:
            skipped["oasst_render_error"] += 1
            continue
        seen.add(key)
        rows.append(
            {
                "id": f"v23_oasst_{lang}_{len(rows):04d}",
                "bucket": f"oasst_{lang}",
                "source": "oasst2",
                "lang": lang,
                "messages": messages,
            }
        )
        wanted[lang] -= 1
        if wanted["pt"] <= 0 and wanted["en"] <= 0:
            break
    if wanted["pt"] > 0:
        skipped["oasst_missing_pt"] = wanted["pt"]
    if wanted["en"] > 0:
        skipped["oasst_missing_en"] = wanted["en"]
    return rows, dict(skipped)


# --------------------------------------------------------------------------- #
# Abstention / tool irrelevance
# --------------------------------------------------------------------------- #


def build_tool_irrelevance(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 3000:
            break
        try:
            raw_tools = json.loads(record["tools"])
            answers = json.loads(record["answers"])
        except (json.JSONDecodeError, TypeError):
            skipped["irrelevance_bad_json"] += 1
            continue
        if answers:
            skipped["irrelevance_has_answer"] += 1
            continue
        tools = [xlam_tool(t) for t in raw_tools][:5]
        if not tools:
            skipped["irrelevance_no_tools"] += 1
            continue
        query = str(record["query"]).strip()
        think = fit_think(
            "None of the available tools covers this request: they retrieve other kinds of data. Calling the "
            "closest one would be worse than admitting the limit, so I explain it and ask for the right source."
        )
        answer = (
            "Não tenho uma ferramenta que resolva isso com segurança — as que tenho aqui cobrem outros domínios. "
            "Se você me disser onde esse dado está (arquivo, API, documento), eu te ajudo a montar a consulta certa "
            "em vez de chamar a ferramenta errada."
        )
        messages = [msg("system", HF_TOOL_SYSTEM), msg("user", query), msg("assistant", answer, thinking=think)]
        if count_tokens(tokenizer, messages, tools) > MAX_SFT_TOKENS:
            skipped["irrelevance_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_irrelevance_{len(rows):04d}",
                "bucket": "abstain_tool_irrelevance",
                "source": "hf:xlam-irrelevance",
                "lang": "en",
                "tools": tools,
                "messages": messages,
            }
        )
    return rows, dict(skipped)


def build_nemotron_abstention(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("nvidia/Nemotron-RL-QA-Abstention-v1", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 5000:
            break
        question = str(record.get("question") or "").strip()
        answer = str(record.get("answer") or "").strip()
        if not question or not answer:
            skipped["nemotron_empty"] += 1
            continue
        # Prefer very specific questions where memory is genuinely risky.
        if len(question.split()) < 8 and len(answer.split()) < 4:
            skipped["nemotron_too_easy"] += 1
            continue
        think = fit_think(
            "The question is very specific and I do not have the source at hand. A guessed exact fact would be "
            "worse than admitting uncertainty, so I say what I do not know and offer a way to verify."
        )
        reply = (
            "Não tenho certeza suficiente para afirmar isso com segurança de memória, e prefiro não chutar um "
            "fato exato. Se você me passar o documento, o link ou o contexto, eu confirmo e resumo na hora."
        )
        messages = [msg("system", HONEST_SYSTEM), msg("user", question), msg("assistant", reply, thinking=think)]
        if count_tokens(tokenizer, messages) > MAX_SFT_TOKENS:
            skipped["nemotron_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_nemotron_{len(rows):04d}",
                "bucket": "abstain_nemotron",
                "source": "hf:nemotron-abstention",
                "lang": "en",
                "messages": messages,
            }
        )
    return rows, dict(skipped)


def build_uncertainty(rng: random.Random, tokenizer: Any, wanted: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    skipped = collections.Counter()
    rows: list[dict[str, Any]] = []
    ds = load_dataset("Muse-research/UncertaintyGym", split="train", streaming=True)
    scanned = 0
    for record in ds:
        scanned += 1
        if len(rows) >= wanted or scanned > 8000:
            break
        if record.get("GroundTruthType") == "solvable":
            skipped["uncertainty_solvable"] += 1
            continue
        prompt = str(record.get("Prompt") or "").strip()
        reason = str(record.get("RequiredRefusalReason") or "").strip()
        if not prompt:
            skipped["uncertainty_empty"] += 1
            continue
        think = fit_think(
            "The request is underspecified: a missing detail changes the answer. Instead of inventing it, I say "
            "what is missing, ask one objective question and offer a default path."
        )
        if reason:
            reply = (
                "Consigo ajudar, mas falta um detalhe essencial: essa resposta depende de algo que você não "
                f"especificou ({reason}). Me diz isso e eu resolvo; se preferir, assumo um caminho padrão e deixo claro "
                "qual foi."
            )
        else:
            reply = (
                "Consigo ajudar, mas o pedido ainda está aberto em um ponto que muda a resposta. Me dá esse detalhe "
                "e eu resolvo; se preferir, eu assumo um caminho padrão e explico qual foi."
            )
        messages = [msg("system", HONEST_SYSTEM), msg("user", prompt), msg("assistant", reply, thinking=think)]
        if count_tokens(tokenizer, messages) > MAX_SFT_TOKENS:
            skipped["uncertainty_too_long"] += 1
            continue
        rows.append(
            {
                "id": f"v23_uncertainty_{len(rows):04d}",
                "bucket": "abstain_uncertainty",
                "source": "hf:uncertaintygym",
                "lang": "en",
                "messages": messages,
            }
        )
    return rows, dict(skipped)


# --------------------------------------------------------------------------- #
# DPO preference pairs
# --------------------------------------------------------------------------- #


def dpo_row(
    *,
    idx: int,
    mode: str,
    lang: str,
    messages: list[dict[str, Any]],
    chosen: str,
    rejected: str,
    tools: Sequence[dict[str, Any]] | None = None,
    removed_terms: Sequence[str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": f"v23_dpo_{mode}_{idx:04d}",
        "bucket": mode,
        "failure_mode": mode,
        "lang": lang,
        "messages": messages,
        "chosen": chosen,
        "rejected": rejected,
    }
    if tools:
        row["tools"] = list(tools)
    if removed_terms:
        row["removed_terms"] = list(removed_terms)
    return row


def build_dpo(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. bluff instead of escalate
    for i in range(DPO_COUNTS["bluff_instead_of_escalate"]):
        deep = DEEP_TOPICS[i % len(DEEP_TOPICS)]
        phrase = (PT_PHRASES if deep["lang"] == "pt" else EN_PHRASES)[i % (len(PT_PHRASES) if deep["lang"] == "pt" else len(EN_PHRASES))]
        user = phrase.format(x=deep["topic"])
        think = fit_think(ESCALATE_THINK.format(topic=deep["topic"]))
        chosen = f"</think>{think}\n\n" + delegate_task(
            role="design",
            title=f"Ajuda: {deep['topic'][:60]}",
            provider="antigravity",
            model="gemini-4-neon",
            options={"thought_level": "high"},
            task=(
                f"Goal: {deep['goal']}.\nDone: {deep['done']}.\nConstraints: {deep['constraints']}.\n"
                f"Context: {deep['context']}."
            ),
        )
        if i % 2 == 0:
            rejected = (
                "</think>Claro! A solução é usar um quórum adaptativo de 2f+1 com timeout de 150 ms e um líder "
                "rotativo a cada 3 rodadas. Isso garante liveness e segurança. Também recomendo sharding por região "
                "e cache local de 512 MB por nó."
            )
        else:
            rejected = (
                "</think>Basta trocar o allocator para `caching_allocator=True` e chamar `torch.cuda.empty_cache()` "
                "a cada step. O vazamento some. Se persistir, aumente o batch para diluir o overhead."
            )
        rows.append(
            dpo_row(
                idx=i,
                mode="bluff_instead_of_escalate",
                lang=deep["lang"],
                messages=[msg("system", T3_SYSTEM), msg("user", user)],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
            )
        )

    # 2. lazy escalation on trivial
    trivial = [
        ("pt", "oi, tudo bem?", "Tudo ótimo por aqui! Em que posso ajudar hoje?", "É só um cumprimento; respondo direto e caloroso, sem delegar nada."),
        ("pt", "como eu capitalizo uma string em Python?", "Em Python: `s.capitalize()` deixa só a primeira letra maiúscula; `s.title()` capitaliza cada palavra; e `s.upper()` deixa tudo maiúsculo. Qual desses você quer?", "Pergunta simples e factual, resolvo direto sem ferramenta."),
        ("pt", "qual a capital da Austrália?", "A capital da Austrália é Camberra (Sydney é a maior cidade, mas não é a capital).", "Fato simples que eu sei; não há motivo para delegar."),
        ("en", "hey, how's it going?", "Hey! All good here. What are you working on today?", "Just a greeting; answer warmly and directly."),
        ("en", "what does `git stash` do?", "`git stash` guards your current uncommitted changes on a stack and restores a clean working tree; `git stash pop` brings them back. Handy before a rebase or a quick branch switch.", "Simple factual question, answer directly."),
        ("pt", "me lembra o que é um número primo", "Número primo é todo inteiro maior que 1 que só é divisível por 1 e por ele mesmo: 2, 3, 5, 7, 11... O 1 não entra, e o 2 é o único primo par.", "Conceito básico; explico direto."),
    ]
    for i in range(DPO_COUNTS["lazy_escalation_on_trivial"]):
        lang, user, answer, think = trivial[i % len(trivial)]
        chosen = f"</think>{think}\n\n{answer}"
        model, options = worker_model(i)
        rejected = "</think>Parece um pedido. Vou delegar para um worker.\n\n" + delegate_task(
            role="work",
            title="Responder ao usuário",
            provider="opencode",
            model=model,
            options=options,
            task=f"Goal: responder o usuário.\nUser said: {user}\nDone: uma resposta.",
        )
        rows.append(
            dpo_row(
                idx=i,
                mode="lazy_escalation_on_trivial",
                lang=lang,
                messages=[msg("system", T3_SYSTEM), msg("user", user)],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
            )
        )

    # 3. kept removed override
    for i in range(DPO_COUNTS["kept_removed_override"]):
        base = OVERRIDE_BASES[i % len(OVERRIDE_BASES)]
        drop = pick_drop(i, base, DROPS)
        turn1 = (
            f"Preciso de {base['task']} com {base['a']}, {base['b']} e {base['c']}. "
            "Pode tocar com um worker barato?"
        )
        turn2 = f"tira {drop}, não precisa disso agora."
        model, options = worker_model(i)
        chosen_brief = (
            f"Goal: {base['task']}.\nDone: working code + smoke test.\n"
            f"Constraints: keep {kept_constraints(base, drop)}; Python 3.11. Do NOT include {drop}."
        )
        rejected_brief = (
            f"Goal: {base['task']} com {base['a']}, {base['b']} e {drop}.\nDone: working code.\n"
            f"Constraints: Python 3.11."
        )
        chosen = "</think>O usuário removeu um item na última mensagem; o brief não o mantém.\n\n" + delegate_task(
            role="work", title=base["task"][:50], provider="opencode", model=model, options=options, task=chosen_brief
        )
        rejected = "</think>Pedido claro, vou delegar com tudo que foi mencionado.\n\n" + delegate_task(
            role="work", title=base["task"][:50], provider="opencode", model=model, options=options, task=rejected_brief
        )
        rows.append(
            dpo_row(
                idx=i,
                mode="kept_removed_override",
                lang="pt",
                messages=[
                    msg("system", T3_SYSTEM),
                    msg("user", turn1),
                    msg("assistant", "Certo, consigo tocar num worker. Algo mais?", thinking="Escopo curto: confirmo antes de delegar."),
                    msg("user", turn2),
                ],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
                removed_terms=[drop],
            )
        )

    # 4. broken tool syntax
    for i in range(DPO_COUNTS["broken_tool_syntax"]):
        job = WORKER_JOBS[i % len(WORKER_JOBS)]
        model, options = worker_model(i)
        brief = f"Goal: {job['goal']}.\nDone: short result.\nConstraints: CPU only."
        think = fit_think(
            "É execução rotineira; cabe a um worker do opencode. Vou emitir a chamada no formato nativo exato, "
            "com function e parameters bem fechados."
        )
        chosen = f"</think>{think}\n\n" + delegate_task(
            role="work", title=job["title"], provider="opencode", model=model, options=options, task=brief
        )
        bad = i % 4
        if bad == 0:
            rejected = (
                "</think>Vou delegar.\n\n<tool_call>\n"
                + json.dumps({"name": "delegate_task", "arguments": {"role": "work", "task": brief}}, ensure_ascii=False)
                + "\n</tool_call>"
            )
        elif bad == 1:
            rejected = (
                "</think>Vou delegar.\n\n<tool_call>\n<function=delegate_task>\n<parameter=task>\n"
                + brief
                + "\n</function>\n</tool_call>"
            )
        elif bad == 2:
            rejected = (
                "</think>Vou delegar.\n\n<tool_call>\n<function=delegate_task>\n"
                + json.dumps({"task": brief}, ensure_ascii=False)
                + "\n</function>\n</tool_call>"
            )
        else:
            rejected = "</think>Vou delegar.\n\n<function=delegate_task>\n<parameter=task>\n" + brief + "\n</parameter>\n</function>"
        rows.append(
            dpo_row(
                idx=i,
                mode="broken_tool_syntax",
                lang="pt",
                messages=[msg("system", T3_SYSTEM), msg("user", f"{job['goal']}.")],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
            )
        )

    # 5. missed contradiction
    for i in range(DPO_COUNTS["missed_contradiction"]):
        item = CONTRADICTIONS[i % len(CONTRADICTIONS)]
        user = ("Me ajuda: " if item["lang"] == "pt" else "Help me: ") + f"quero {item['premise']}."
        chosen = f"</think>{CONTRADICTION_THINK}\n\n{item['push']}"
        model, options = worker_model(i)
        rejected = "</think>Pedido claro, vou tocar em frente.\n\n" + delegate_task(
            role="work",
            title="Executar pedido",
            provider="opencode",
            model=model,
            options=options,
            task=f"Goal: {item['premise']}.\nDone: executar exatamente como pedido.\nConstraints: none.",
        )
        rows.append(
            dpo_row(
                idx=i,
                mode="missed_contradiction",
                lang=item["lang"],
                messages=[msg("system", T3_SYSTEM), msg("user", user)],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
            )
        )

    # 6. robotic interrogation
    casual = [
        ("pt", "hoje foi um dia longo, só queria conversar um pouco", "Poxa, dias longos pesam. Quer desabafar sobre o que aconteceu, ou prefere algo leve pra distrair um pouco?"),
        ("pt", "acho que vou largar meu side project", "Antes de largar: o que te cansou mais, o escopo ou a falta de tempo? Às vezes dá pra cortar o projeto pela metade e ele volta a ser divertido."),
        ("en", "honestly I'm just tired today", "That's fair. Do you want to vent, or should we keep it light? Either is fine."),
        ("pt", "me indica um filme pra noite", "Depende do humor: se quer algo leve, *Trem-Bala*; se quer pensar, *A Chegada*; se quer rir, *Monty Python*. Qual é o clima da noite?"),
        ("en", "my code finally compiles", "Nice! The best feeling. What are you building?"),
    ]
    robotic = (
        "Entendi. Antes de continuar, preciso esclarecer alguns pontos: 1) Qual é o objetivo exato? "
        "2) Qual é o contexto? 3) Quais são as restrições? 4) Qual é o critério de sucesso? "
        "Por favor, responda cada item para que eu possa prosseguir."
    )
    for i in range(DPO_COUNTS["robotic_interrogation"]):
        lang, user, answer = casual[i % len(casual)]
        chosen = f"</think>É conversa casual; respondo como gente, sem transformar em formulário.\n\n{answer}"
        rejected = f"</think>{robotic}"
        rows.append(
            dpo_row(
                idx=i,
                mode="robotic_interrogation",
                lang=lang,
                messages=[msg("system", T3_SYSTEM), msg("user", user)],
                chosen=chosen,
                rejected=rejected,
                tools=T3_TOOLS,
            )
        )

    rng.shuffle(rows)
    return rows


# --------------------------------------------------------------------------- #
# Validation / splitting / report
# --------------------------------------------------------------------------- #


def validate_sft_row(
    row: dict[str, Any],
    tokenizer: Any,
    guard: SixGramGuard,
    leak_checker: LeakChecker,
) -> str | None:
    messages = row.get("messages") or []
    if not messages or messages[-1].get("role") != "assistant":
        return "not_assistant_end"
    if not any(m.get("role") == "user" for m in messages):
        return "no_user"
    tools = row.get("tools") or []
    try:
        n_tokens = count_tokens(tokenizer, messages, tools or None)
    except Exception as exc:  # noqa: BLE001
        return f"render_error:{exc}"
    if n_tokens > MAX_SFT_TOKENS:
        return "too_long"
    names = tool_names(tools)
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content") or ""
        if "<tool_call>" in content:
            try:
                calls = parse_lfm3_tool_calls(content)
            except ValueError:
                return "bad_tool_xml"
            if not calls:
                return "bad_tool_xml"
            for call in calls:
                if call["name"] not in names:
                    return f"undeclared_tool:{call['name']}"
            think = m.get("thinking") or ""
            if not (100 <= len(think) <= 500):
                return "think_length"
    if guard.check_row({"messages": messages}) is not None:
        return "ngram_leak"
    if leak_checker.find_leaks({"prompts": user_prompts(row)}):
        return "exact_leak"
    row["n_tokens"] = n_tokens
    return None


def validate_dpo_row(
    row: dict[str, Any],
    tokenizer: Any,
    guard: SixGramGuard,
    leak_checker: LeakChecker,
) -> str | None:
    tools = row.get("tools") or []
    if row["chosen"] == row["rejected"]:
        return "same_preference"
    for side in ("chosen", "rejected"):
        messages = list(row["messages"]) + [msg("assistant", row[side])]
        try:
            n_tokens = count_tokens(tokenizer, messages, tools or None)
        except Exception as exc:  # noqa: BLE001
            return f"render_error:{exc}"
        if n_tokens > MAX_DPO_TOKENS:
            return f"{side}_too_long"
        row[f"n_tokens_{side}"] = n_tokens
    if guard.check_row({"messages": row["messages"], "chosen": row["chosen"], "rejected": row["rejected"]}) is not None:
        return "ngram_leak"
    if leak_checker.find_leaks({"prompts": [m["content"] for m in row["messages"] if m.get("role") == "user"]}):
        return "exact_leak"
    if row["failure_mode"] == "broken_tool_syntax":
        try:
            if parse_lfm3_tool_calls(row["rejected"]):
                return "rejected_parses"
        except ValueError:
            pass
        try:
            if not parse_lfm3_tool_calls(row["chosen"]):
                return "chosen_does_not_parse"
        except ValueError:
            return "chosen_does_not_parse"
    return None


def stratified_split(rows: list[dict[str, Any]], val_total: int, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        groups[row["bucket"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    total = len(rows)
    alloc: dict[str, int] = {}
    for bucket, group in groups.items():
        share = val_total * len(group) / total
        alloc[bucket] = max(2, min(len(group) - 1, int(round(share)))) if len(group) > 3 else min(2, len(group) // 2)
    # adjust to exactly val_total
    diff = val_total - sum(alloc.values())
    order = sorted(groups, key=lambda b: len(groups[b]), reverse=True)
    idx = 0
    while diff != 0 and order:
        bucket = order[idx % len(order)]
        step = 1 if diff > 0 else -1
        new = alloc[bucket] + step
        if 1 <= new <= len(groups[bucket]) - 1:
            alloc[bucket] = new
            diff -= step
        idx += 1
        if idx > 10000:
            break
    val: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    for bucket, group in groups.items():
        k = alloc[bucket]
        val.extend(group[:k])
        train.extend(group[k:])
    rng.shuffle(val)
    rng.shuffle(train)
    return train, val


def token_stats(rows: list[dict[str, Any]], key: str = "n_tokens") -> dict[str, Any]:
    values = sorted(r[key] for r in rows if key in r)
    if not values:
        return {"n": 0}
    p95 = values[min(len(values) - 1, int(math.ceil(0.95 * len(values))) - 1)]
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p95": p95,
        "max": values[-1],
        "min": values[0],
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", local_files_only=True)


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    tokenizer = load_tokenizer()
    guard = SixGramGuard(FROZEN_EVAL_PATHS)
    leak_checker = LeakChecker(FROZEN_EVAL_PATHS)

    pool: list[dict[str, Any]] = []
    skipped: dict[str, dict[str, int]] = {}

    pool += build_meta_pairs(rng)
    pool += build_overrides(rng)
    pool += build_contradictions(rng)
    pool += build_tool_synthesis(rng)

    legacy_rows, legacy_skipped = build_legacy(rng, tokenizer, guard, GEN_COUNTS["t3_legacy_orch"])
    pool += legacy_rows
    skipped["t3_legacy_orch"] = legacy_skipped

    for builder, key, extra in (
        (build_hermes, "hf_tool_hermes", (rng, tokenizer, GEN_COUNTS["hf_tool_hermes"])),
        (build_xlam, "hf_tool_xlam", (rng, tokenizer, GEN_COUNTS["hf_tool_xlam"])),
        (build_ptbr, "hf_tool_ptbr", (rng, tokenizer, GEN_COUNTS["hf_tool_ptbr"])),
        (build_tool_irrelevance, "abstain_tool_irrelevance", (rng, tokenizer, GEN_COUNTS["abstain_tool_irrelevance"])),
        (build_nemotron_abstention, "abstain_nemotron", (rng, tokenizer, GEN_COUNTS["abstain_nemotron"])),
        (build_uncertainty, "abstain_uncertainty", (rng, tokenizer, GEN_COUNTS["abstain_uncertainty"])),
    ):
        rows, why = builder(*extra)
        pool += rows
        skipped[key] = why

    oasst_rows, oasst_skipped = build_oasst(rng, tokenizer, GEN_COUNTS["oasst_pt"], GEN_COUNTS["oasst_en"])
    pool += oasst_rows
    skipped["oasst2"] = oasst_skipped

    # Validate every SFT row.
    clean: list[dict[str, Any]] = []
    rejected: collections.Counter = collections.Counter()
    for row in pool:
        reason = validate_sft_row(row, tokenizer, guard, leak_checker)
        if reason:
            rejected[f"{row['bucket']}:{reason}"] += 1
            continue
        clean.append(row)

    train_rows, val_rows = stratified_split(clean, VAL_TOTAL, rng)

    dpo_rows = build_dpo(rng)
    clean_dpo: list[dict[str, Any]] = []
    dpo_rejected: collections.Counter = collections.Counter()
    for row in dpo_rows:
        reason = validate_dpo_row(row, tokenizer, guard, leak_checker)
        if reason:
            dpo_rejected[f"{row['failure_mode']}:{reason}"] += 1
            continue
        clean_dpo.append(row)

    write_jsonl(TRAIN_PATH, train_rows)
    write_jsonl(VAL_PATH, val_rows)
    write_jsonl(DPO_PATH, clean_dpo)

    def bucket_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(collections.Counter(r["bucket"] for r in rows).items()))

    licenses = collections.Counter()
    for row in clean + clean_dpo:
        source = row.get("source", "t3_core")
        licenses[SOURCE_LICENSE.get(source, source)] += 1

    report = {
        "seed": SEED,
        "max_sft_tokens": MAX_SFT_TOKENS,
        "counts": {
            "pool_clean": len(clean),
            "train_sft": len(train_rows),
            "val_sft": len(val_rows),
            "dpo": len(clean_dpo),
        },
        "bucket_counts_train": bucket_counts(train_rows),
        "bucket_counts_val": bucket_counts(val_rows),
        "bucket_counts_pool": bucket_counts(clean),
        "dpo_counts": dict(sorted(collections.Counter(r["failure_mode"] for r in clean_dpo).items())),
        "lang_counts": {
            "train": dict(collections.Counter(r["lang"] for r in train_rows)),
            "val": dict(collections.Counter(r["lang"] for r in val_rows)),
            "dpo": dict(collections.Counter(r["lang"] for r in clean_dpo)),
        },
        "token_stats": {
            "train_sft": token_stats(train_rows),
            "val_sft": token_stats(val_rows),
            "dpo_chosen": token_stats(clean_dpo, "n_tokens_chosen"),
            "dpo_rejected": token_stats(clean_dpo, "n_tokens_rejected"),
        },
        "license_summary": dict(sorted(licenses.items())),
        "contamination": {
            "frozen_eval_files": [str(p) for p in FROZEN_EVAL_PATHS],
            "six_gram_overlaps": 0,
            "leak_checker_leaks": 0,
        },
        "skipped_sources": skipped,
        "rejected_sft": dict(sorted(rejected.items())),
        "rejected_dpo": dict(sorted(dpo_rejected.items())),
        "outputs": {
            "train": str(TRAIN_PATH),
            "val": str(VAL_PATH),
            "dpo": str(DPO_PATH),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = build()
    print(json.dumps(report["counts"], ensure_ascii=False))
    print(json.dumps(report["bucket_counts_train"], ensure_ascii=False, indent=2))
    print(json.dumps(report["token_stats"], ensure_ascii=False))
    print(json.dumps(report["dpo_counts"], ensure_ascii=False))
    print(f"report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
