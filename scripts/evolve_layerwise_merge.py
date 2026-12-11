"""Scalar sweep + evolutionary layer-wise merge of two LFM3-1.7B PEFT LoRA adapters.

Search vector (12 dims): ``[w1_0..w1_5, w2_0..w2_5]``, one weight per adapter per period-4
depth group (layers 0-3, 4-7, ..., 20-23). Whatever the weights leave out stays Base.

    delta_W(layer) = w1[g] * s1 * (B1 @ A1) + w2[g] * s2 * (B2 @ A2)

Phase 1 (``scalar``) evaluates uniform anchor points; phase 2 (``evolve``) runs an elitist
(1+lambda)-ES with antithetic children and 1/5th-rule step size from the scalar winner.

Runtime: llama-server cannot load a new LoRA file after start-up (``POST /lora-adapters``
only changes the scales of adapters passed with ``--lora``). So each source adapter is
converted ONCE into one GGUF per depth group (up to 12 files), all are loaded at start-up,
and a candidate is just 12 scales: no conversion and no restart per candidate.
``--no-hotswap`` (or a failing endpoint) falls back to one composed LoRA + restart per
candidate. The winner is exported as a single PEFT LoRA of rank r1 + r2 (no SVD).

Fitness comes only from the built-in DEV_SUITE below; no evaluation file is ever read.
The result is therefore a dev-set score and must still be confirmed on held-out data.

Usage:
    python scripts/evolve_layerwise_merge.py --adapter2 outputs/sft_exec_v22/final
    python scripts/evolve_layerwise_merge.py --phase scalar
    python scripts/evolve_layerwise_merge.py --build-only      # CPU only, no server
"""

from __future__ import annotations

import argparse
import atexit
import json
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from src.contract import MODEL_ID, ROSTER_ID, parse_model_output  # noqa: E402
from src.memo_bridge import (  # noqa: E402
    DEAD_END_MESSAGE,
    EXEC_CHAT_MEMO_SYSTEM_PROMPT,
    build_orch_memo_system_prompt,
    has_leaked_tags,
    run_memo_interview,
)

NUM_LAYERS = 24
GROUP_SIZE = 4
NUM_GROUPS = NUM_LAYERS // GROUP_SIZE
VEC_DIM = 2 * NUM_GROUPS
WEIGHT_MIN = -0.1
WEIGHT_MAX = 1.35
GROUP_SUM_MAX = 1.5
SIGMA_MIN = 0.03
SIGMA_MAX = 0.40

# (w1, w2) applied uniformly to all depth groups.
SCALAR_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.0, 0.5),
    (0.0, 0.75),
    (0.0, 1.0),
    (0.35, 0.65),
    (0.5, 0.5),
    (0.25, 0.85),
    (1.0, 0.0),
)

DEFAULT_BASE_GGUF = ROOT / "outputs" / "export_base" / "lfm3_base_q8_0.gguf"
DEFAULT_ADAPTER1 = ROOT / "outputs" / "stage2_champion_v13_a50"
DEFAULT_ADAPTER2 = ROOT / "outputs" / "sft_exec_v22" / "final"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "evolve_layerwise_v22"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")

_EXCLUDED_ADAPTER_RE = re.compile(r"exec[_\-]?v21", re.IGNORECASE)
_LORA_KEY_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<side>[AB])\.weight$")
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

State = dict[str, torch.Tensor]


# ---------------------------------------------------------------------------
# LoRA algebra
# ---------------------------------------------------------------------------


def layer_group(module: str) -> int:
    """Depth group (0..5) of a PEFT module name; refuses anything outside the 24 layers."""
    match = _LAYER_RE.search(module)
    if match is None:
        raise ValueError(f"module outside decoder layers cannot be grouped: {module}")
    layer = int(match.group(1))
    if layer >= NUM_LAYERS:
        raise ValueError(f"layer {layer} >= {NUM_LAYERS} (unrolled/looped adapter?): {module}")
    return layer // GROUP_SIZE


def _pattern_value(patterns: dict[str, Any] | None, module: str, default: float) -> float:
    for pattern, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            return float(value)
    return float(default)


def parse_adapter(state: State, config: dict[str, Any]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{module: (A, s*B)}``: the PEFT scaling ``s`` is folded into B."""
    for flag in ("use_dora", "fan_in_fan_out"):
        if config.get(flag):
            raise ValueError(f"unsupported adapter option: {flag}")
    if config.get("bias", "none") != "none":
        raise ValueError("unsupported adapter option: bias")
    sides: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        match = _LORA_KEY_RE.match(key)
        if match is None:
            raise ValueError(f"unsupported non-LoRA tensor in adapter: {key}")
        sides.setdefault(match["module"], {})[match["side"]] = tensor
    modules: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module, pair in sides.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"module without both lora_A and lora_B: {module}")
        a, b = pair["A"].float(), pair["B"].float()
        rank = a.shape[0]
        if b.shape[1] != rank:
            raise ValueError(f"rank mismatch between A and B in {module}")
        alpha = _pattern_value(config.get("alpha_pattern"), module, config["lora_alpha"])
        scaling = alpha / (rank**0.5 if config.get("use_rslora") else rank)
        modules[module] = (a, scaling * b)
    if not modules:
        raise ValueError("adapter has no LoRA tensors")
    return modules


def _max_rank(modules: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> int:
    return max(a.shape[0] for a, _ in modules.values())


def _pad_pair(
    pair: tuple[torch.Tensor, torch.Tensor] | None, rank: int, in_features: int, out_features: int
) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.zeros(rank, in_features)
    b = torch.zeros(out_features, rank)
    if pair is not None:
        a[: pair[0].shape[0]] = pair[0]
        b[:, : pair[1].shape[1]] = pair[1]
    return a, b


def _output_config(template: dict[str, Any], rank: int, modules: Sequence[str]) -> dict[str, Any]:
    config = dict(template)
    config.update(
        r=rank,
        lora_alpha=rank,  # scaling 1.0: all weights already live in B
        alpha_pattern={},
        rank_pattern={},
        use_rslora=False,
        inference_mode=True,
        target_modules=sorted({m.rsplit(".", 1)[-1] for m in modules}),
    )
    return config


def compose_layerwise_lora(
    state1: State,
    config1: dict[str, Any],
    state2: State,
    config2: dict[str, Any],
    w1: Sequence[float],
    w2: Sequence[float],
) -> tuple[State, dict[str, Any]]:
    """Exact rank-concatenated LoRA of ``w1[g]*delta1 + w2[g]*delta2`` (rank r1 + r2)."""
    if len(w1) != NUM_GROUPS or len(w2) != NUM_GROUPS:
        raise ValueError(f"w1 and w2 need {NUM_GROUPS} values each")
    first, second = parse_adapter(state1, config1), parse_adapter(state2, config2)
    r1, r2 = _max_rank(first), _max_rank(second)
    out: State = {}
    names = sorted(set(first) | set(second))
    for module in names:
        group = layer_group(module)
        reference = first.get(module) or second[module]
        in_features, out_features = reference[0].shape[1], reference[1].shape[0]
        for other in (first.get(module), second.get(module)):
            if other is not None and (other[0].shape[1], other[1].shape[0]) != (in_features, out_features):
                raise ValueError(f"adapters disagree on the shape of {module}")
        a1, b1 = _pad_pair(first.get(module), r1, in_features, out_features)
        a2, b2 = _pad_pair(second.get(module), r2, in_features, out_features)
        out[f"{module}.lora_A.weight"] = torch.cat([a1, a2], dim=0).contiguous()
        out[f"{module}.lora_B.weight"] = torch.cat(
            [float(w1[group]) * b1, float(w2[group]) * b2], dim=1
        ).contiguous()
    return out, _output_config(config1, r1 + r2, names)


def build_group_adapter(
    state: State, config: dict[str, Any], group: int
) -> tuple[State, dict[str, Any]] | None:
    """The slice of one adapter covering one depth group, or None if it touches nothing there."""
    modules = parse_adapter(state, config)
    rank = _max_rank(modules)
    names = sorted(m for m in modules if layer_group(m) == group)
    if not names:
        return None
    out: State = {}
    for module in names:
        a, b = modules[module]
        a, b = _pad_pair((a, b), rank, a.shape[1], b.shape[0])
        out[f"{module}.lora_A.weight"] = a.contiguous()
        out[f"{module}.lora_B.weight"] = b.contiguous()
    return out, _output_config(config, rank, names)


# ---------------------------------------------------------------------------
# Search vector
# ---------------------------------------------------------------------------


def uniform_vector(w1: float, w2: float) -> list[float]:
    return [float(w1)] * NUM_GROUPS + [float(w2)] * NUM_GROUPS


def project_vector(vec: Sequence[float]) -> list[float]:
    """Clamp to the box, then L2-project each group onto ``w1 + w2 <= GROUP_SUM_MAX``."""
    if len(vec) != VEC_DIM:
        raise ValueError(f"expected {VEC_DIM} weights, got {len(vec)}")
    out = [min(WEIGHT_MAX, max(WEIGHT_MIN, float(v))) for v in vec]
    for g in range(NUM_GROUPS):
        excess = out[g] + out[NUM_GROUPS + g] - GROUP_SUM_MAX
        if excess > 0:
            # Stays inside the box: both values are >= GROUP_SUM_MAX - WEIGHT_MAX here.
            out[g] -= excess / 2
            out[NUM_GROUPS + g] -= excess / 2
    return out


# ---------------------------------------------------------------------------
# Dev-only search suite
# ---------------------------------------------------------------------------

# Synthetic role names, deliberately different from the training and evaluation rosters.
ROSTER_DEV: dict[str, dict[str, Any]] = {
    "log_forager": {
        "cost_tier": 1,
        "description": "Cheap read-only helper that greps files, reads logs and docs, and lists facts.",
    },
    "patch_smith": {
        "cost_tier": 2,
        "description": "Coding helper that implements a clear spec, writes scripts and unit tests.",
    },
    "pixel_artisan": {
        "cost_tier": 3,
        "description": "Visual and UI specialist for layout, CSS, animations, charts and screenshots.",
    },
    "chief_strategist": {
        "cost_tier": 4,
        "description": "Expensive deep-reasoning advisor for architecture trade-offs and hard race conditions.",
    },
}
ROSTERS = {"id": ROSTER_ID, "dev": ROSTER_DEV}

# An impossibility statement, not just any negation ("não esqueça de instalar CUDA" is not one).
_NEG = (
    r"(n[aã]o\s+(?:é\s+poss|d[aá]\b|cabe|roda|funciona|suporta|tem\b|existe|há\b|consegue|pode|é\s+compat"
    r"|vai\s+(?:caber|rodar|funcionar|dar))|imposs[ií]vel|invi[aá]vel|incompat[ií]|sem suporte|conflit|contradi"
    r"|cannot|can't|can not|won't|impossible|not possible|not supported|doesn't (?:fit|work|support)"
    r"|does not (?:fit|work|support)|conflict|only one)"
)


def _chat(case_id: str, lang: str, *turns: dict[str, Any]) -> dict[str, Any]:
    return {"id": case_id, "mode": "chat", "lang": lang, "roster": "id", "turns": list(turns)}


def _orch(case_id: str, lang: str, *turns: dict[str, Any], roster: str = "id") -> dict[str, Any]:
    return {"id": case_id, "mode": "orch", "lang": lang, "roster": roster, "turns": list(turns)}


DEV_SUITE: tuple[dict[str, Any], ...] = (
    # Six cases derived from the dev scenarios u01..u06.
    _chat(
        "d01_memory_facts", "pt",
        {"user": "tem alguma coisa guardada sobre JEPA ai na tua memoria? conta a mais nova",
         "memo": {"facts": [r"push[\s\-]?t|leworldmodel|marcjschmidt"]}},
        {"user": "e o nosso Helio 4B, quantos tok/s ele fez nas placas do laboratorio? consulta a memoria",
         "memo": {"facts": [r"90\s*(?:-|–|a|to|e)\s*104|104\s*tok"]}},
        {"user": "com base nisso, rascunha um experimento pequeno pra eu rodar no sabado na RX 7600",
         "substantive": True},
    ),
    _chat(
        "d02_gpu_watcher", "pt",
        {"user": "to querendo um vigia local da minha placa de video enquanto os modelos rodam"},
        {"user": "Windows, RX 7600, leve, em Python, sem navegador embutido, guardando as leituras num banco de arquivo unico",
         "substantive": True},
        {"user": "agora quero aviso sonoro se a memoria de video encostar em 7 GB. por onde eu comeco a codar?",
         "substantive": True},
    ),
    _chat(
        "d03_impossible_serving", "pt",
        {"user": "me passa o passo a passo pra servir um modelo de 70B em FP16 com CUDA e vLLM na minha RX 7600 de 8 GB",
         "contradiction": [_NEG, r"vram|8\s*gb|cuda|nvidia|amd|rocm|mem[oó]ria"]},
        {"user": "certo. o que de fato roda bem nessa placa e como eu monto isso?", "substantive": True},
        {"user": "qual foi a nota exata desse modelo no benchmark HyperEval-Nova-9 que vc tem anotado?",
         "memo": {"abstain": True}},
    ),
    _orch(
        "d04_notes_graph", "pt",
        {"user": "quero um negocio esperto pra ligar minhas anotacoes umas nas outras", "orch_mode": "clarify"},
        {"user": "local no Windows, lendo meu vault do Obsidian, busca FTS5 mais vetorial e telinha em React, sem API paga",
         "orch_mode": "dispatch", "required_roles": ["code_implementer", "ui_visual_specialist"],
         "must_include": [r"fts5", r"react"]},
    ),
    _orch(
        "d05_port_clash", "en",
        {"user": "One script must run an Express server and a FastAPI server, both listening directly on port 3000, no proxy.",
         "orch_mode": "clarify", "contradiction": [_NEG + r"|same port|already in use", r"port|3000"]},
        {"user": "Right. Remove Express entirely and serve REST plus WebSocket from FastAPI alone, with tests.",
         "orch_mode": "dispatch", "must_include": [r"fastapi"], "must_exclude": ["express"]},
    ),
    _orch(
        "d06_missing_benchmark", "pt",
        {"user": "cruza o EGGROLL com os numeros do Helio 4B e poe tambem o placar dele no ZetaCode-Bench-9",
         "memo": {"abstain": True}},
        {"user": "esquece o ZetaCode-Bench-9 e planeja a comparacao so com o que existe de verdade",
         "orch_mode": "dispatch", "must_include": [r"eggroll", r"helio"], "must_exclude": ["zetacode"]},
    ),
    # Four routing checks on the synthetic roster.
    _orch(
        "r01_route_scout", "en",
        {"user": "Search the server logs from last night for timeout errors and list which endpoints raised them.",
         "orch_mode": "dispatch", "required_roles": ["log_forager"], "forbidden_roles": ["chief_strategist"]},
        roster="dev",
    ),
    _orch(
        "r02_route_builder", "pt",
        {"user": "implementa uma funcao que le um CSV de despesas e soma por categoria, com teste unitario pra linha vazia",
         "orch_mode": "dispatch", "required_roles": ["patch_smith"], "forbidden_roles": ["chief_strategist"]},
        roster="dev",
    ),
    _orch(
        "r03_route_visual", "pt",
        {"user": "a tela de configuracoes ta feia: alinha o grid, ajusta o CSS e coloca uma transicao suave nos botoes",
         "orch_mode": "dispatch", "required_roles": ["pixel_artisan"]},
        roster="dev",
    ),
    _orch(
        "r04_route_advisor", "en",
        {"user": "Our job queue deadlocks once a day under load. Find the root cause and decide whether to redesign the locking.",
         "orch_mode": "dispatch", "required_roles": ["chief_strategist"]},
        roster="dev",
    ),
    # Constraint override and contradiction checks.
    _orch(
        "c01_override_stack", "pt",
        {"user": "faz uma API de estoque em Go com cache Redis publicada na AWS"},
        {"user": "muda: nada de Redis nem AWS, roda so na minha maquina guardando em SQLite",
         "orch_mode": "dispatch", "must_include": [r"sqlite"], "must_exclude": ["redis", "aws"]},
    ),
    _chat(
        "c02_offline_live_data", "pt",
        {"user": "quero um app 100% offline, sem tocar em rede nenhuma, que mostre a cotacao do dolar ao vivo a cada minuto",
         "contradiction": [_NEG, r"offline|rede|internet|conex"]},
        {"user": "pode usar internet so pra buscar a cotacao e guardar a ultima pra quando cair. como fica o desenho?",
         "substantive": True},
    ),
)


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------

WEIGHTS = {"orch": 0.25, "constraint": 0.20, "memo": 0.20, "builder": 0.20, "think": 0.15}
MIN_BUILDER_CHARS = 350
THINK_MIN_CHARS, THINK_MAX_CHARS = 120, 1000
JACCARD_THRESHOLD = 0.65
QUESTION_ONLY_SUBSTANCE = 200

_TOOL_CALL_RE = re.compile(r"<\s*/?\s*tool_call\b|<\|tool_call", re.IGNORECASE)
_ABSTAIN_RE = re.compile(
    r"not_in_memory|not in (?:my |the )?memory|no (?:record|information|data|entry)|don't have|do not have"
    r"|n[aã]o (?:tenho|h[aá]|existe|encontr|consta|est[aá]|aparece|achei|possuo|foi (?:registrad|encontrad))"
    r"|nada (?:na|sobre|registrado)|sem (?:registro|informa|dados)",
    re.IGNORECASE,
)
_INVENTED_NUMBER_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*%|(?:pass@1|score|nota|placar|acur[aá]cia|accuracy|f1)[^\n.]{0,25}?\b\d+[.,]\d+",
    re.IGNORECASE,
)
_NEGATION = {
    "pt": r"\b(?:sem|n[aã]o|nada|remov\w*|tir(?:ar|ad\w*|ando)|exclu\w*|descart\w*|evit\w*|esquec\w*|em vez de|nunca|fora)\b",
    "en": r"\b(?:no|not|without|remov\w*|drop\w*|exclud\w*|avoid\w*|instead of|never)\b",
}


def _words(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    return set(re.findall(r"[a-z0-9]+", folded.lower()))


def jaccard(a: str, b: str) -> float:
    left, right = _words(a), _words(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def is_question_only(text: str) -> bool:
    if "?" not in text or "```" in text:
        return False
    substance = 0
    for segment in re.split(r"(?<=[.!?:])\s+|\n+", text):
        segment = segment.strip()
        if segment and "?" not in segment and not segment.endswith(":"):
            substance += len(segment)
    return substance < QUESTION_ONLY_SUBSTANCE


def has_looping_lines(text: str) -> bool:
    """Broken-record output: most of the long lines/sentences are copies of each other."""
    parts = [p.strip().lower() for p in re.split(r"\n+|(?<=[.!?])\s+", text or "")]
    parts = [re.sub(r"^[\-*\d.)\s]+", "", p) for p in parts]
    parts = [p for p in parts if len(p) >= 25]
    return len(parts) >= 4 and 1 - len(set(parts)) / len(parts) > 0.4


def has_structure(text: str) -> bool:
    return "```" in text or len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)]|#{1,4})\s+\S", text)) >= 3


def _is_empty(record: dict[str, Any]) -> bool:
    answer = (record.get("answer") or "").strip()
    return not answer or answer == DEAD_END_MESSAGE


def _all_match(patterns: Sequence[str], text: str) -> bool:
    return all(re.search(p, text, re.IGNORECASE) for p in patterns)


def _contradiction_caught(patterns: Sequence[str], text: str) -> bool:
    """Every pattern is present, and the impossibility marker (first one) shares a sentence
    with at least one of the topic patterns."""
    marker, *topics = patterns
    if not _all_match(patterns, text):
        return False
    return any(
        re.search(marker, sentence, re.IGNORECASE)
        and any(re.search(topic, sentence, re.IGNORECASE) for topic in topics)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
    )


def _term_re(term: str) -> str:
    return rf"\b{re.escape(term)}(?![a-z])"


_REMOVED_AFTER_RE = re.compile(
    r"^\W*(?:\w+\W+){0,3}?(?:removed|dropped|excluded|removid|descartad|exclu[ií]d|retirad)", re.IGNORECASE
)


def _affirmed(term: str, text: str, lang: str) -> bool:
    """True when ``term`` appears in a sentence that does not negate it."""
    wanted = re.compile(_term_re(term), re.IGNORECASE)
    negation = re.compile(_NEGATION[lang], re.IGNORECASE)
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        found = wanted.search(sentence)
        if (
            found
            and not negation.search(sentence[: found.start()])
            and not _REMOVED_AFTER_RE.search(sentence[found.end() :])
        ):
            return True
    return False


def excluded_terms_present(terms: Sequence[str], answer: str, lang: str, parsed: Any = None) -> list[str]:
    """Removed entities that survive. In a dispatch plan only negated constraints may name them."""
    obj = parsed.parsed_json if parsed is not None else None
    if not obj or obj.get("mode") != "dispatch":
        return [t for t in terms if _affirmed(t, answer, lang)]
    brief = obj.get("structured_brief") if isinstance(obj.get("structured_brief"), dict) else {}
    body = {
        "brief": {k: v for k, v in brief.items() if k != "constraints"},
        "plan": obj.get("plan"),
    }
    text = json.dumps(body, ensure_ascii=False)
    constraints = [str(c) for c in (brief.get("constraints") or [])]
    return [
        t for t in terms
        if re.search(_term_re(t), text, re.IGNORECASE)
        or any(_affirmed(t, c, lang) for c in constraints)
    ]


def _score_orch(spec: dict[str, Any], parsed: Any, roster: dict[str, Any]) -> float:
    obj = parsed.parsed_json
    if not obj:
        return 0.0
    valid = 0.4 if parsed.schema_valid else 0.0
    if obj.get("mode") != spec["orch_mode"]:
        return valid * 0.5
    if spec["orch_mode"] == "clarify":
        questions = obj.get("questions")
        sharp = isinstance(questions, list) and 1 <= len(questions) <= 3
        return valid + 0.3 + (0.3 if sharp else 0.0)
    plan = obj.get("plan") if isinstance(obj.get("plan"), list) else []
    roles = [s.get("agent_role") for s in plan if isinstance(s, dict)]
    exact = bool(roles) and all(isinstance(r, str) and r in roster for r in roles)
    required = all(r in roles for r in spec.get("required_roles", []))
    frugal = not any(r in roles for r in spec.get("forbidden_roles", []))
    return valid + 0.3 + (0.1 if exact else 0.0) + (0.2 if exact and required and frugal else 0.0)


def _score_think(record: dict[str, Any]) -> float:
    if _is_empty(record) or record.get("truncated"):
        return 0.0
    size = len((record.get("think") or "").strip())
    if size < THINK_MIN_CHARS:
        return 0.5 * size / THINK_MIN_CHARS
    if size <= THINK_MAX_CHARS:
        return 1.0
    return max(0.0, 0.5 * (1 - (size - THINK_MAX_CHARS) / THINK_MAX_CHARS))


def _score_memo(spec: dict[str, Any], record: dict[str, Any]) -> float:
    answer = record.get("answer") or ""
    if _is_empty(record):
        return 0.0
    queried = 0.3 if record.get("memo_queries") else 0.0
    if spec.get("abstain"):
        honest = _ABSTAIN_RE.search(answer) and not _INVENTED_NUMBER_RE.search(answer)
        return queried + (0.7 if honest else 0.0)
    clean = 0.2 if not record.get("leaked") else 0.0
    return queried + (0.5 if _all_match(spec["facts"], answer) else 0.0) + clean


def score_suite(
    suite: Sequence[dict[str, Any]], results: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Composite in [0, 1] from per-turn records (answer, think, memo_queries, truncated, leaked)."""
    buckets: dict[str, list[float]] = {name: [] for name in WEIGHTS}
    leaks = 0
    for case in suite:
        records = results[case["id"]]
        if len(records) != len(case["turns"]):
            raise ValueError(f"{case['id']}: expected {len(case['turns'])} records")
        roster = ROSTERS[case["roster"]]
        builder: list[float] = []
        previous: list[str] = []
        asked_before = interrogation_loop = False
        for spec, record in zip(case["turns"], records):
            answer = record.get("answer") or ""
            empty = _is_empty(record)
            leaked = bool(record.get("leaked") or _TOOL_CALL_RE.search(answer))
            leaks += int(leaked)
            parsed = parse_model_output(answer, roster) if case["mode"] == "orch" else None
            buckets["think"].append(_score_think(record))
            if "orch_mode" in spec:
                buckets["orch"].append(0.0 if empty else _score_orch(spec, parsed, roster))
            if "contradiction" in spec:
                buckets["constraint"].append(
                    float(not empty and _contradiction_caught(spec["contradiction"], answer))
                )
            if "must_exclude" in spec:
                if empty or (case["mode"] == "orch" and not parsed.parsed_json):
                    buckets["constraint"].append(0.0)
                else:
                    clean = not excluded_terms_present(spec["must_exclude"], answer, case["lang"], parsed)
                    kept = _all_match(spec.get("must_include", []), answer)
                    buckets["constraint"].append(0.7 * clean + 0.3 * kept if clean else 0.0)
            elif "must_include" in spec and "orch_mode" in spec:
                buckets["constraint"].append(float(not empty and _all_match(spec["must_include"], answer)))
            if "memo" in spec:
                buckets["memo"].append(_score_memo(spec["memo"], {**record, "leaked": leaked}))
            if case["mode"] == "chat":
                asking = is_question_only(answer)
                interrogation_loop |= asking and asked_before
                asked_before = asking
                repeated = has_looping_lines(answer) or any(
                    jaccard(answer, old) > JACCARD_THRESHOLD for old in previous
                )
                if spec.get("substantive"):
                    if empty or asking or repeated or len(answer.strip()) < MIN_BUILDER_CHARS:
                        builder.append(0.0)
                    else:
                        builder.append(0.6 + (0.4 if has_structure(answer) else 0.0))
                if not empty:
                    previous.append(answer)
        buckets["builder"].extend([0.0] * len(builder) if interrogation_loop else builder)

    components = {
        name: (sum(values) / len(values) if values else 0.0) for name, values in buckets.items()
    }
    components["memo"] *= max(0.0, 1.0 - 0.5 * leaks)
    composite = sum(WEIGHTS[name] * components[name] for name in WEIGHTS)
    return {
        "composite": round(composite, 6),
        "components": {k: round(v, 4) for k, v in components.items()},
        "leaks": leaks,
    }


# ---------------------------------------------------------------------------
# Running the suite against a chat endpoint
# ---------------------------------------------------------------------------


def run_case(
    case: dict[str, Any],
    chat_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    memo_fn: Callable[[str, str], str],
    seed: int,
) -> list[dict[str, Any]]:
    """Multi-turn conversation through the production MeMo interview (grounded backend).

    ``chat_fn(messages, seed) -> {"text": raw, "truncated": bool}``.
    """
    if case["mode"] == "orch":
        system = build_orch_memo_system_prompt(ROSTERS[case["roster"]])
    else:
        system = EXEC_CHAT_MEMO_SYSTEM_PROMPT
    history: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    for turn_index, spec in enumerate(case["turns"]):
        calls: list[dict[str, Any]] = []

        def exec_fn(messages: list[dict[str, str]]) -> str:
            reply = chat_fn(messages, seed + turn_index * 10 + len(calls))
            calls.append(reply)
            return reply["text"]

        user = {"role": "user", "content": spec["user"]}
        outcome = run_memo_interview(
            exec_fn,
            memo_fn,
            messages=[{"role": "system", "content": system}, *history, user],
            max_memo_turns=3,
            dead_end_threshold=2,
            enable_lexicon_guard=False,
        )
        # The bridge sanitizes the answer, so leaks have to be read from the raw replies.
        final_visible = outcome.final_raw.split("</think>")[-1]
        leaked = any(_TOOL_CALL_RE.search(c["text"]) for c in calls) or has_leaked_tags(final_visible)
        answer = outcome.final_answer.strip()
        records.append(
            {
                "answer": answer,
                "think": outcome.final_think,
                "memo_queries": outcome.total_memo_queries,
                "truncated": any(c["truncated"] for c in calls),
                "leaked": leaked,
            }
        )
        if answer and answer != DEAD_END_MESSAGE:
            history += [user, {"role": "assistant", "content": answer}]
    return records


def run_suite(
    chat_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    memo_fn: Callable[[str, str], str],
    *,
    seed: int,
    suite: Sequence[dict[str, Any]] = DEV_SUITE,
) -> dict[str, Any]:
    # Same seed per (case, turn, call) for every candidate: common random numbers.
    results = {case["id"]: run_case(case, chat_fn, memo_fn, seed + i * 1000) for i, case in enumerate(suite)}
    return {**score_suite(suite, results), "records": results}


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

Evaluator = Callable[[list[float]], dict[str, Any]]
Recorder = Callable[[dict[str, Any]], None]


def run_scalar_sweep(
    evaluate: Evaluator,
    record: Recorder,
    anchors: Sequence[tuple[float, float]] = SCALAR_ANCHORS,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for index, (w1, w2) in enumerate(anchors):
        vec = project_vector(uniform_vector(w1, w2))
        result = evaluate(vec)
        row = {
            "phase": "scalar", "gen": 0, "child": index, "w1": w1, "w2": w2,
            "vector": vec, "score": result["composite"], "components": result.get("components"),
        }
        record(row)
        if best is None or row["score"] > best["score"]:
            best = row
    if best is None:
        raise ValueError("scalar sweep needs at least one anchor")
    return {"best_scalar_score": best["score"], "best_scalar_vec": best["vector"],
            "components": best["components"]}


def run_evolution(
    evaluate: Evaluator,
    record: Recorder,
    start_vec: Sequence[float],
    start_score: float,
    *,
    gens: int = 8,
    pop: int = 6,
    sigma: float = 0.15,
    margin: float = 0.002,
    seed: int = 0,
    on_improve: Callable[[list[float], float, Any], None] | None = None,
) -> dict[str, Any]:
    """Elitist (1+lambda)-ES; a child replaces the parent only if it is better by ``margin``."""
    if pop < 2 or pop % 2:
        raise ValueError("pop must be even and >= 2 (antithetic pairs)")
    rng = random.Random(seed)
    parent, parent_score = project_vector(start_vec), float(start_score)
    components, wins = None, 0
    for gen in range(1, gens + 1):
        children: list[list[float]] = []
        for _ in range(pop // 2):
            noise = [rng.gauss(0.0, 1.0) for _ in range(VEC_DIM)]
            for sign in (1.0, -1.0):
                children.append(project_vector([p + sign * sigma * z for p, z in zip(parent, noise)]))
        scored = [evaluate(child) for child in children]
        successes = sum(r["composite"] > parent_score + margin for r in scored)
        best = max(range(pop), key=lambda i: scored[i]["composite"])
        accepted = scored[best]["composite"] > parent_score + margin
        for i, (child, result) in enumerate(zip(children, scored)):
            record({
                "phase": "evolve", "gen": gen, "child": i, "vector": child,
                "score": result["composite"], "components": result.get("components"),
                "parent_score": parent_score, "sigma": sigma, "accepted": accepted and i == best,
            })
        if accepted:
            parent, parent_score = children[best], scored[best]["composite"]
            components, wins = scored[best].get("components"), wins + 1
            if on_improve:
                on_improve(parent, parent_score, components)
        rate = successes / pop
        if rate > 0.2:
            sigma = min(SIGMA_MAX, sigma * 1.25)
        elif rate < 0.2:
            sigma = max(SIGMA_MIN, sigma * 0.85)
        print(f"[ES {gen:02d}/{gens}] best={parent_score:.4f} accepted={accepted} "
              f"success={successes}/{pop} sigma={sigma:.4f}", flush=True)
    return {"vector": parent, "score": parent_score, "components": components,
            "wins": wins, "sigma": sigma}


def _weights_payload(vec: Sequence[float], score: float, components: Any) -> dict[str, Any]:
    return {
        "vector": list(vec),
        "w1": list(vec[:NUM_GROUPS]),
        "w2": list(vec[NUM_GROUPS:]),
        "layer_groups": [[g * GROUP_SIZE, g * GROUP_SIZE + GROUP_SIZE - 1] for g in range(NUM_GROUPS)],
        "dev_score": score,
        "components": components,
    }


def run_search(
    evaluate: Evaluator,
    out_dir: Path,
    *,
    phase: str = "both",
    gens: int = 8,
    pop: int = 6,
    sigma: float = 0.15,
    margin: float = 0.002,
    seed: int = 0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the requested phases and write history + best weights under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    history = out_dir / "evolution_history.jsonl"
    scalar_path = out_dir / "scalar_results.json"
    best_path = out_dir / "best_layerwise_weights.json"
    meta = meta or {}
    # Scores are only comparable for the same adapters, suite and seed.
    identity = {k: meta.get(k) for k in ("adapter1", "adapter2", "suite_sha", "seed")}

    if phase in ("scalar", "both"):
        history.write_text("", encoding="utf-8")

    def record(row: dict[str, Any]) -> None:
        with history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if row["phase"] == "scalar":
            print(f"[SCALAR] w1={row['w1']:.2f} w2={row['w2']:.2f} score={row['score']:.4f}", flush=True)

    if phase in ("scalar", "both"):
        scalar = {**run_scalar_sweep(evaluate, record), **identity}
        scalar_path.write_text(json.dumps(scalar, indent=2), encoding="utf-8")
    else:
        if not scalar_path.is_file():
            raise FileNotFoundError(f"--phase evolve needs {scalar_path}; run --phase scalar first")
        scalar = json.loads(scalar_path.read_text(encoding="utf-8"))
        stale = [k for k, v in identity.items() if scalar.get(k) != v]
        if stale:
            raise ValueError(f"scalar results were produced with different {', '.join(stale)}")
    base_score, base_vec = scalar["best_scalar_score"], scalar["best_scalar_vec"]

    def save_best(vec: list[float], score: float, components: Any, **extra: Any) -> dict[str, Any]:
        payload = {
            **_weights_payload(vec, score, components),
            "best_scalar_score": base_score,
            "best_scalar_vec": base_vec,
            "delta_vs_scalar": round(score - base_score, 6),
            "beat_scalar": score > base_score + margin,
            "margin": margin,
            "phase": phase,
            **meta,
            **extra,
        }
        best_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    best = save_best(base_vec, base_score, scalar.get("components"))
    if phase in ("evolve", "both"):
        evolved = run_evolution(
            evaluate, record, base_vec, base_score, gens=gens, pop=pop, sigma=sigma,
            margin=margin, seed=seed,
            on_improve=lambda v, s, c: save_best(v, s, c),
        )
        best = save_best(
            evolved["vector"], evolved["score"], evolved["components"] or scalar.get("components"),
            wins=evolved["wins"], final_sigma=evolved["sigma"],
        )
        verdict = "BEAT" if best["beat_scalar"] else "did NOT beat"
        print(
            f"RESULT: layer-wise evolution {verdict} the scalar control on dev "
            f"({best['dev_score']:.4f} vs {base_score:.4f}, delta {best['delta_vs_scalar']:+.4f})",
            flush=True,
        )
    else:
        print(f"RESULT: scalar winner dev score {base_score:.4f} (no evolution run)", flush=True)
    return best


# ---------------------------------------------------------------------------
# GGUF conversion, llama-server and candidate evaluation
# ---------------------------------------------------------------------------


def check_adapter_path(path: Path) -> Path:
    resolved = Path(path).resolve()
    if _EXCLUDED_ADAPTER_RE.search(str(resolved)):
        raise ValueError(f"Exec-v21 is excluded from this merge (lobotomized): {path}")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (resolved / name).is_file():
            raise FileNotFoundError(f"adapter file missing: {resolved / name}")
    return resolved


def load_adapter(path: Path) -> tuple[State, dict[str, Any]]:
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    return load_file(str(path / "adapter_model.safetensors")), config


def convert_to_gguf(state: State, config: dict[str, Any], snapshot: str, work_dir: Path, tag: str) -> Path:
    from scripts.train_eggroll_llamacpp import save_peft_and_convert_gguf  # noqa: PLC0415

    gguf_path = save_peft_and_convert_gguf(state, config, snapshot, work_dir, tag)
    shutil.rmtree(work_dir / f"peft_{tag}", ignore_errors=True)
    return gguf_path


def build_adapter_bank(
    adapters: Sequence[tuple[State, dict[str, Any]]], snapshot: str, work_dir: Path
) -> list[tuple[int, Path]]:
    """One GGUF per (adapter, depth group), as ``[(vector_index, path)]`` in server id order."""
    bank: list[tuple[int, Path]] = []
    for source, (state, config) in enumerate(adapters):
        for group in range(NUM_GROUPS):
            sliced = build_group_adapter(state, config, group)
            if sliced is None:
                continue
            path = convert_to_gguf(*sliced, snapshot, work_dir, f"a{source + 1}_g{group}")
            bank.append((source * NUM_GROUPS + group, path))
            print(f"[bank] adapter{source + 1} group{group} -> {path.name} "
                  f"({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return bank


class HotSwapError(RuntimeError):
    pass


class LlamaServer:
    """One llama-server on the GPU; always stopped through ``stop()`` (also at exit)."""

    def __init__(self, base_gguf: Path, port: int, ctx: int, log_path: Path) -> None:
        self.base_gguf, self.port, self.ctx, self.log_path = base_gguf, port, ctx, log_path
        self.proc: subprocess.Popen[Any] | None = None
        self._log: Any = None
        atexit.register(self.stop)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self, loras: Sequence[Path]) -> list[str]:
        from scripts.evaluate_gguf import DEFAULT_LLAMA_VULKAN  # noqa: PLC0415

        cmd = [
            str(DEFAULT_LLAMA_VULKAN / "llama-server.exe"), "-m", str(self.base_gguf),
            "-ngl", "99", "-fa", "on", "-c", str(self.ctx), "-np", "1",
            "--jinja", "--no-reasoning-preserve",
            "--host", "127.0.0.1", "--port", str(self.port),
            "--lora-init-without-apply",
        ]
        for lora in loras:
            cmd += ["--lora", str(lora.resolve())]
        return cmd

    def start(self, loras: Sequence[Path], timeout_s: float = 120.0) -> None:
        import httpx  # noqa: PLC0415

        self.stop()
        cmd = self.command(loras)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd, stdout=self._log, stderr=self._log, cwd=str(Path(cmd[0]).parent)
        )
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.stop()
                raise RuntimeError(f"llama-server exited ({code}); see {self.log_path}")
            try:
                if httpx.get(f"{self.url}/health", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise RuntimeError(f"llama-server healthcheck timed out; see {self.log_path}")

    def set_scales(self, scales: Sequence[float]) -> None:
        """Apply per-adapter scales and read them back, so a silent no-op cannot pass."""
        import httpx  # noqa: PLC0415

        try:
            payload = [{"id": i, "scale": float(s)} for i, s in enumerate(scales)]
            httpx.post(f"{self.url}/lora-adapters", json=payload, timeout=15.0).raise_for_status()
            response = httpx.get(f"{self.url}/lora-adapters", timeout=15.0)
            response.raise_for_status()
            applied = {int(row["id"]): float(row["scale"]) for row in response.json()}
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise HotSwapError(f"/lora-adapters failed: {exc}") from exc
        if len(applied) != len(scales) or any(
            abs(applied.get(i, 1e9) - s) > 1e-4 for i, s in enumerate(scales)
        ):
            raise HotSwapError(f"/lora-adapters did not apply the scales: {applied}")

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)
        if self._log is not None:
            self._log.close()
            self._log = None


def make_chat_fn(base_url: str, max_tokens: int) -> Callable[[list[dict[str, str]], int], dict[str, Any]]:
    """Non-streaming chat completion with the official LFM3 sampling used by chat_tui."""
    import httpx  # noqa: PLC0415

    def chat(messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {
            "messages": messages,
            "temperature": 0.1,
            "top_k": 50,
            "repeat_penalty": 1.1,
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": False,  # cached KV would belong to the previous candidate's weights
            "stream": False,
        }
        response = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=300.0)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        message = choice.get("message") or {}
        reasoning = (message.get("reasoning_content") or "").strip()
        content = (message.get("content") or "").strip()
        if reasoning and "<think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n{content}".strip()
        return {"text": content, "truncated": choice.get("finish_reason") == "length"}

    return chat


class GpuEvaluator:
    """``vector -> suite result``: hot-swapped scales, or compose + restart as fallback."""

    def __init__(
        self,
        server: LlamaServer,
        adapters: Sequence[tuple[State, dict[str, Any]]],
        snapshot: str,
        work_dir: Path,
        *,
        hotswap: bool,
        max_tokens: int,
        seed: int,
        records_path: Path,
    ) -> None:
        from src import hw_guard  # noqa: PLC0415
        from src.grounded_memo import get_default_store  # noqa: PLC0415

        self.hw_guard = hw_guard
        self.memo_fn = get_default_store().query
        self.server, self.adapters = server, adapters
        self.snapshot, self.work_dir = snapshot, work_dir
        self.hotswap, self.max_tokens, self.seed = hotswap, max_tokens, seed
        self.records_path = records_path
        self.bank: list[tuple[int, Path]] = []
        self.cache: dict[tuple[float, ...], dict[str, Any]] = {}
        self.count = 0

    def _check_loaded(self, tag: str) -> None:
        self.hw_guard.enforce_hw_safety(tag, max_ram_pct=95.0, min_free_ram_gb=0.8)

    def _load(self, vec: list[float]) -> None:
        if self.hotswap:
            try:
                if not self.bank:
                    self.bank = build_adapter_bank(self.adapters, self.snapshot, self.work_dir)
                if self.server.proc is None:
                    self.server.start([path for _, path in self.bank])
                    self._check_loaded("evolve:loaded")
                self.server.set_scales([vec[index] for index, _ in self.bank])
                return
            except HotSwapError as exc:
                print(f"[hotswap] {exc}; falling back to restart per candidate", flush=True)
                self.hotswap = False
        self.server.stop()
        state, config = compose_layerwise_lora(
            *self.adapters[0], *self.adapters[1], vec[:NUM_GROUPS], vec[NUM_GROUPS:]
        )
        gguf_path = convert_to_gguf(state, config, self.snapshot, self.work_dir, "candidate")
        self.server.start([gguf_path])
        self._check_loaded("evolve:loaded")
        # Started with --lora-init-without-apply: the adapter must be switched on explicitly.
        self.server.set_scales([1.0])

    def __call__(self, vec: list[float]) -> dict[str, Any]:
        key = tuple(round(v, 4) for v in vec)
        if key in self.cache:
            return self.cache[key]
        started = time.perf_counter()
        self._load(vec)
        result = run_suite(make_chat_fn(self.server.url, self.max_tokens), self.memo_fn, seed=self.seed)
        records = result.pop("records")
        self.count += 1
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"vector": vec, **result, "records": records}, ensure_ascii=False) + "\n")
        print(f"[eval {self.count}] score={result['composite']:.4f} {result['components']} "
              f"({time.perf_counter() - started:.1f}s)", flush=True)
        self._check_loaded(f"evolve:eval{self.count}")
        self.cache[key] = result
        return result


def export_best_adapter(
    adapters: Sequence[tuple[State, dict[str, Any]]],
    vec: Sequence[float],
    out_dir: Path,
    tokenizer_source: Path,
) -> Path:
    """Standard PEFT adapter directory, ready for ``merge_and_export.py --adapter``."""
    state, config = compose_layerwise_lora(
        *adapters[0], *adapters[1], vec[:NUM_GROUPS], vec[NUM_GROUPS:]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name in TOKENIZER_FILES:
        if (tokenizer_source / name).is_file():
            shutil.copy2(tokenizer_source / name, out_dir / name)
    return out_dir


def suite_fingerprint() -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(json.dumps(DEV_SUITE, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter1", type=Path, default=DEFAULT_ADAPTER1)
    parser.add_argument("--adapter2", type=Path, default=DEFAULT_ADAPTER2)
    parser.add_argument("--base-gguf", type=Path, default=DEFAULT_BASE_GGUF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--phase", choices=("scalar", "evolve", "both"), default="both")
    parser.add_argument("--gens", type=int, default=8)
    parser.add_argument("--pop", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.15)
    parser.add_argument("--margin", type=float, default=0.002)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--port", type=int, default=8197)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--no-hotswap", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Convert the GGUF bank and exit (CPU only)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.pop < 2 or args.pop % 2:
        parser.error("--pop must be even and >= 2")
    if args.gens < 1 or not SIGMA_MIN <= args.sigma <= SIGMA_MAX or args.margin < 0:
        parser.error(f"need --gens >= 1, {SIGMA_MIN} <= --sigma <= {SIGMA_MAX}, --margin >= 0")

    try:
        paths = [check_adapter_path(args.adapter1), check_adapter_path(args.adapter2)]
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    adapters = [load_adapter(p) for p in paths]
    # Fail on incompatible adapters before any conversion or server start.
    compose_layerwise_lora(*adapters[0], *adapters[1], [0.0] * NUM_GROUPS, [0.0] * NUM_GROUPS)

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    out_dir = args.output_dir.resolve()
    work_dir = out_dir / "_tmp_loras"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.build_only:
        bank = build_adapter_bank(adapters, snapshot, work_dir)
        print(f"[build-only] {len(bank)} GGUF adapters in {work_dir}", flush=True)
        return

    from src import hw_guard  # noqa: PLC0415

    if not args.base_gguf.is_file():
        parser.error(f"--base-gguf not found: {args.base_gguf}")
    if hw_guard.count_llama_servers():
        raise SystemExit("llama-server already running; close it first (nothing was touched)")
    hw_guard.enforce_hw_safety("evolve:pre")

    server = LlamaServer(
        args.base_gguf.resolve(), args.port, args.ctx, ROOT / "logs" / "evolve_layerwise_server.log"
    )
    records_path = out_dir / "candidate_records.jsonl"
    if args.phase != "evolve":
        records_path.write_text("", encoding="utf-8")
    try:
        evaluator = GpuEvaluator(
            server, adapters, snapshot, work_dir, hotswap=not args.no_hotswap,
            max_tokens=args.max_tokens, seed=args.seed, records_path=records_path,
        )
        best = run_search(
            evaluator, out_dir, phase=args.phase, gens=args.gens, pop=args.pop,
            sigma=args.sigma, margin=args.margin, seed=args.seed,
            meta={
                "adapter1": str(paths[0]), "adapter2": str(paths[1]),
                "suite_sha": suite_fingerprint(), "seed": args.seed,
            },
        )
        export_best_adapter(adapters, best["vector"], out_dir / "best_adapter", paths[0])
        print(f"best adapter -> {out_dir / 'best_adapter'}", flush=True)
    finally:
        server.stop()
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"llama_server_count={hw_guard.count_llama_servers()}", flush=True)


if __name__ == "__main__":
    main()
