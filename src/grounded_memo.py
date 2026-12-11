"""Deterministic grounded memory retriever (CPU-only, stdlib-only, no model server).

Drop-in ``memo_fn(query, stage_hint)`` for ``src.memo_bridge.run_memo_interview``: an
in-memory SQLite FTS5 index over ``data/v20/concept_cards.jsonl`` plus a few local
hardware notes. Every answer is copied from a card; when the query names an identifier
or entity that no candidate card contains, the answer is exactly ``NOT_IN_MEMORY``.
"""

from __future__ import annotations

import functools
import json
import math
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONCEPT_CARDS_PATH = ROOT / "data" / "v20" / "concept_cards.jsonl"

NOT_IN_MEMORY = "NOT_IN_MEMORY"
MAX_WORDS = 90

LOCAL_HARDWARE_FACTS: tuple[dict[str, str], ...] = (
    {
        "card_id": "hw_alex_pc",
        "topic": "PC pessoal do Alex (casa): AMD Radeon RX 7600",
        "mechanism": (
            "Windows 11 Pro; CPU AMD Ryzen 5 5600; GPU AMD Radeon RX 7600 com 8 GB de VRAM (RDNA3); "
            "16 GB de RAM. Apenas ROCm ou Vulkan: NÃO há CUDA nem nvidia-smi."
        ),
        "keywords": "alex pc computador máquina casa home hardware gpu placa vídeo vram cuda rocm vulkan",
    },
    {
        "card_id": "hw_college_lab",
        "topic": "Lab da faculdade: Helio 4B nas RTX 2060 SUPER (2060S)",
        "mechanism": (
            "Lab da faculdade: 15 PCs workers (mais 1 chefe) com RTX 2060 SUPER (2060S) 8 GB. "
            "Helio 4B INT8 com last_loop mediu 90-104 tok/s."
        ),
        "keywords": "lab laboratório faculdade college hardware gpu helio 4b rtx 2060 workers throughput velocidade",
    },
    {
        "card_id": "hw_local_lfm3",
        "topic": "LFM3-1.7B local na RX 7600",
        "mechanism": "LFM3-1.7B Q8_0 roda a ~112 tok/s na RX 7600 via Vulkan (llama.cpp).",
        "keywords": "lfm3 1.7b q8_0 rx 7600 vulkan local throughput velocidade tok/s llama.cpp",
    },
)

# Details present in the source note but dropped by the card extractor. Verbatim, with provenance.
CARD_ADDENDA: dict[str, str] = {
    # local notes, @MarcJSchmidt 2026-11-19
    "cc_234": "Nota original: modelo 30x menor e 100x mais rápido que o LeWorldModel (alegação do post).",
}

# Query words that carry no retrieval signal (PT-BR + EN, accent-folded).
_STOPWORDS = frozenset(
    """
    a o os as um uma uns umas de do da dos das em no na nos nas num numa por para pra pro com sem
    sobre entre ate apos que qual quais quando onde como quanto quanta quantos quantas porque pq
    e ou mas se nao sim ja ainda tambem so mais menos muito pouco ser estar esta estao foi sao era
    ter tem temos tinha ha existe existem usa usamos usar fala falam diz dizem sabe sabemos
    me meu minha nosso nossa nos voce vc vcs seu sua ele ela eles elas isso isto esse essa este
    aquele aquilo la ai aqui algo alguma algum
    memoria novidade novidades recente recentes ultimo ultima paper artigo post nota notas fato
    fatos detalhe detalhes info informacao informacoes dado dados numero numeros exato exata
    exatos resultado resultados metrica metricas explique explica resuma resumo liste diga
    registrado registrada registro anotado
    the an of in on at to for from with without about into over under and or but if not no yes
    is are was were be been being do does did has have had can could would should will
    what which who when where how why much many this that these those it its they them we our
    you your i my me there here any some
    memory recent latest news paper article post note notes fact facts detail details info
    information data number numbers exact result results metric metrics explain summarize
    summary list tell say says record recorded
    arxiv github url link fonte source
    fale falar hoje ontem agora pode poderia preciso quero gente today now please can
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")
_RAW_TOKEN_RE = re.compile(r"[^\W_]+(?:[.\-_][^\W_]+)*")
_UNIT_RE = re.compile(r"\d+(?:\.\d+)?(?:gb|mb|tb|kb|g|c|k|ms|h|x|min|w|hz|fps|th|st|nd|rd)")
_VERSIONED_NAME_RE = re.compile(
    r"\b(rfc|rocm|cuda|vulkan|python|windows|ubuntu|llama|qwen|gpt|gemini|claude|neurips|icml|iclr|"
    r"rtx|rx|gtx|pytorch|torch|vllm)[ \-]?(\d+(?:\.\d+)*[a-z]?)\b"
)
_CVE_RE = re.compile(r"\bcve-(?:\d{4}(?:-\d+)?)?")
_DOTTED_VERSION_RE = re.compile(r"v?\d+(?:\.\d+){2,}|v\d+(?:\.\d+)*|\d{4}\.\d{4,5}")
_MARKUP_RE = re.compile(
    r"<\|[^|>]*\|>|<\s*/?\s*(?:think|memo_query|memo_response|tool_call)\b[^>]*>", re.IGNORECASE
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Bare parameter sizes / quantizations never veto a recall anchored by a real entity.
_SIZE_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?[bmk]$")
_QUANT_TOKEN_RE = re.compile(r"^(?:bf|fp|int)\d+$|^q\d")
_CANON_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
_PLATFORM_TOKENS = (
    "rocm",
    "cuda",
    "vulkan",
    "windows",
    "ubuntu",
    "linux",
    "python",
    "pytorch",
    "torch",
    "vllm",
    "llama",
    "tensorflow",
    "jax",
    "onnx",
    "directx",
    "metal",
)
_NEGATION_TOKENS = frozenset({"nao", "sem", "nem", "not", "no", "never", "without", "jamais"})
_GPU_PREFIXES = frozenset({"rx", "rtx", "gtx"})


def _fold(text: str) -> str:
    """Accent- and case-insensitive form."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _canonical(text: str) -> str:
    """Folded text with hyphens/underscores/whitespace unified to one space."""
    return re.sub(r"[\s\-_]+", " ", _fold(text)).strip()


@dataclass(frozen=True)
class _Card:
    card_id: str
    source: str
    topic: str
    mechanism: str
    note: str
    keywords: str
    canonical: str
    is_hardware: bool


def _make_card(raw: dict, source: str, note: str, *, is_hardware: bool = False) -> _Card:
    card_id = str(raw.get("card_id") or "")
    keywords = raw.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = " ".join(str(k) for k in keywords)
    topic = str(raw.get("topic") or "")
    mechanism = str(raw.get("mechanism") or "")
    note = " ".join(part for part in (note, CARD_ADDENDA.get(card_id, "")) if part)
    return _Card(
        card_id=card_id,
        source=source,
        topic=topic,
        mechanism=mechanism,
        note=note,
        keywords=str(keywords),
        canonical=_canonical(" ".join((card_id, topic, mechanism, note, str(keywords)))),
        is_hardware=is_hardware,
    )


def _load_cards(path: Path) -> list[_Card]:
    rows: list[dict] = []
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    # trade_off/pitfall are often templated boilerplate; only card-specific pitfalls are evidence.
    pitfall_counts: dict[str, int] = {}
    for row in rows:
        pitfall = str(row.get("pitfall") or "")
        pitfall_counts[pitfall] = pitfall_counts.get(pitfall, 0) + 1
    cards = []
    for row in rows:
        pitfall = str(row.get("pitfall") or "")
        note = pitfall if pitfall_counts[pitfall] == 1 else ""
        cards.append(_make_card(row, str(row.get("source_bucket") or "concept_cards"), note))
    cards.extend(
        _make_card(fact, "local_hardware_notes", "", is_hardware=True) for fact in LOCAL_HARDWARE_FACTS
    )
    return cards


def _identifiers(folded_query: str) -> list[str]:
    """Specific version/benchmark/paper/ID tokens that a grounded card must contain."""
    found: list[str] = []
    found += [m.group(0).rstrip("-") for m in _CVE_RE.finditer(folded_query)]
    found += [f"{m.group(1)} {m.group(2)}" for m in _VERSIONED_NAME_RE.finditer(folded_query)]
    for match in _TOKEN_RE.finditer(folded_query):
        token = match.group(0)
        if _UNIT_RE.fullmatch(token) or token.startswith("cve-"):
            continue
        mixed = any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
        if mixed or _DOTTED_VERSION_RE.fullmatch(token):
            found.append(token)
    return list(dict.fromkeys(_canonical(item) for item in found))


def _contains_identifier(card: _Card, identifier: str) -> bool:
    pattern = re.escape(identifier).replace(r"\ ", " ?")
    return re.search(rf"(?<![a-z0-9.]){pattern}(?![a-z0-9]|\.\d)", card.canonical) is not None


def _is_strict_identifier(identifier: str) -> bool:
    """True for fake-paper/benchmark/CVE traps that must veto any recall.

    Strict: CVEs, RFC numbers, arXiv-style numeric ids, standalone dotted versions,
    venue+year editions, and coined name+version compounds (TurboLoRA-X9,
    EGGROLL-v3, LFM3-9B, QuantumBench-2027). Soft (never vetoing): bare parameter
    sizes (34B, 405B), quantizations (BF16), GPU models (RX 7600, RTX 2060S) and
    external platform versions (CUDA 12.4, Llama 3) — a sentence may mention those
    alongside a real card entity without invalidating it.
    """
    if identifier.startswith("cve") or re.fullmatch(r"rfc \d+", identifier):
        return True
    if re.fullmatch(r"\d{4}\.\d{4,5}", identifier):  # arXiv-style numeric id
        return True
    if re.fullmatch(r"v?\d+(?:\.\d+){2,}", identifier):  # standalone dotted version
        return True
    if re.fullmatch(r"(?:neurips|icml|iclr) \d{4}", identifier):
        return True
    tokens = identifier.split()
    if tokens and tokens[0] in _GPU_PREFIXES:
        return False
    if tokens and re.fullmatch(r"(?:rx|rtx|gtx)\d{3,4}[a-z]?", tokens[0]):
        return False  # spaceless GPU model: rx7600, rtx2060s
    if all(_SIZE_TOKEN_RE.fullmatch(t) or _QUANT_TOKEN_RE.match(t) for t in tokens):
        return False
    for token in tokens:
        if _SIZE_TOKEN_RE.fullmatch(token) or _QUANT_TOKEN_RE.match(token):
            continue
        if any(c.isdigit() for c in token) and any(c.isalpha() for c in token):
            return True
    return any(re.fullmatch(r"\d{4}", t) for t in tokens) and any(
        len(t) >= 5 and t.isalpha() for t in tokens
    )  # edition names: QuantumBench-2027, HumanEval-Pro-2027


def _hardware_anchors(q: str) -> list[tuple[str, ...]]:
    """Explicit local-hardware entities named in q, as canonical token tuples."""
    canonical = _canonical(q)

    def split(match_text: str) -> tuple[str, ...]:
        return tuple(re.findall(r"[a-z]+|\d+[a-z]*", match_text))

    anchors = [split(m.group(0)) for m in re.finditer(r"\b(?:rx|rtx|gtx) ?\d{3,4}[a-z]?\b", canonical)]
    anchors += [split(m.group(0)) for m in re.finditer(r"\bryzen ?(?:\d )?\d{3,4}\b", canonical)]
    anchors += [(m.group(1),) for m in re.finditer(r"\b(\d{4}s)\b", canonical)]
    if "windows 11" in canonical and re.search(r"\d+\s?gb\b", canonical):
        anchors.append(("windows", "11"))
    return list(dict.fromkeys(anchors))


def _card_token_set(card: _Card) -> set[str]:
    return set(_CANON_TOKEN_RE.findall(card.canonical))


def _affirmed_platforms(card: _Card) -> set[str]:
    """Platform tokens the card asserts (present and not negated nearby).

    Keywords are excluded: they list search terms the card is *about* (the RX 7600
    card keywords include "cuda" precisely because the machine has none).
    """
    tokens = _CANON_TOKEN_RE.findall(_canonical(" ".join((card.topic, card.mechanism, card.note))))
    affirmed: set[str] = set()
    for index, token in enumerate(tokens):
        for platform in _PLATFORM_TOKENS:
            # Exact token only: "llama.cpp" affirms that runtime, not base "llama".
            if token == platform:
                window = tokens[max(0, index - 4) : index]
                if not any(w in _NEGATION_TOKENS for w in window):
                    affirmed.add(platform)
    return affirmed


def _entity_terms(query: str) -> set[str]:
    """Folded tokens that look like proper names (CamelCase, ACRONYM or mid-query Capitalized)."""
    entities: set[str] = set()
    for index, match in enumerate(_RAW_TOKEN_RE.finditer(query)):
        token = match.group(0)
        camel = any(c.isupper() for c in token[1:]) and any(c.islower() for c in token)
        acronym = len(token) >= 3 and token.isupper()
        capitalized = index > 0 and len(token) >= 5 and token[0].isupper()
        if camel or acronym or capitalized:
            entities.add(_fold(token))
    return entities


def _clip_words(text: str, budget: int) -> str:
    words = text.split()
    if len(words) <= budget:
        return " ".join(words)
    return " ".join(words[:budget]) + " …" if budget > 0 else ""


def _excerpt(text: str, terms: list[str], budget: int) -> str:
    """Verbatim sentences (query-relevant first, original order kept) within a word budget."""
    sentences = [s for s in _SENTENCE_RE.split(text.strip()) if s]
    if len(text.split()) <= budget:
        return " ".join(text.split())
    ranked = sorted(
        range(len(sentences)),
        key=lambda i: (-sum(term in _canonical(sentences[i]) for term in terms), i),
    )
    chosen: list[int] = []
    used = 0
    for i in ranked:
        size = len(sentences[i].split())
        if used + size <= budget:
            chosen.append(i)
            used += size
    if not chosen:
        return _clip_words(sentences[ranked[0]], budget - 1)
    return " ".join(sentences[i] for i in sorted(chosen))


class GroundedMemoStore:
    """In-memory FTS5 index answering memory queries with verbatim card text."""

    def __init__(self, cards_path: Path | str | None = None) -> None:
        path = Path(cards_path) if cards_path is not None else DEFAULT_CONCEPT_CARDS_PATH
        self.cards = _load_cards(path)
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE cards USING fts5("
            "topic, mechanism, note, keywords, tokenize='porter unicode61 remove_diacritics 2')"
        )
        self._db.executemany(
            "INSERT INTO cards(rowid, topic, mechanism, note, keywords) VALUES (?, ?, ?, ?, ?)",
            [(i, c.topic, c.mechanism, c.note, c.keywords) for i, c in enumerate(self.cards)],
        )

    def _match(self, expression: str) -> dict[int, float]:
        rows = self._db.execute(
            "SELECT rowid, bm25(cards, 3.0, 1.0, 1.0, 1.5) FROM cards WHERE cards MATCH ?",
            (expression,),
        )
        return {int(rowid): float(score) for rowid, score in rows}

    def _terms(self, q: str) -> list[str]:
        terms = []
        for token in _TOKEN_RE.findall(_fold(q)):
            if len(token) >= 2 and token not in _STOPWORDS:
                terms.append(_canonical(token))
        return list(dict.fromkeys(terms))

    def _rank(self, q: str) -> list[tuple[int, float]]:
        if self._stack_blocked(q):
            return []
        terms = self._terms(q)
        if not terms:
            return []
        total = len(self.cards)
        matches = {t: self._match('"{}"'.format(t.replace(".", " "))) for t in terms}
        entities = {_canonical(e) for e in _entity_terms(q)}
        # An unseen entity no longer vetoes the whole lookup: a long natural sentence
        # may name one real card entity plus unrelated external terms (FlashAttention-3
        # next to RX 7600). Unseen terms only lose weight below; strict fake-paper /
        # benchmark identifiers still veto via _is_strict_identifier.

        max_idf = math.log(1 + total)
        weights = {
            t: math.log(1 + total / len(matches[t])) if matches[t] else max_idf * 0.5 for t in terms
        }
        anchor_limit = max(3, int(total * 0.06))
        anchors = {t for t in terms if 0 < len(matches[t]) <= anchor_limit}
        # Rare terms (<=2% of the corpus) are distinctive anchors: mentioning one is
        # strong evidence even inside a long sentence full of unseen everyday words.
        distinctive_limit = max(3, int(total * 0.02))
        distinctive = {t for t in terms if 0 < len(matches[t]) <= distinctive_limit}
        entity_distinctive = {t for t in distinctive if t in entities and len(matches[t]) <= 2}
        # A lone entity hit is evidence when the entity is still rare (<=3% of cards);
        # ubiquitous terms like GPU (df 21) are not.
        entity_single = {
            t for t in terms if t in entities and 0 < len(matches[t]) <= max(3, int(total * 0.03))
        }
        topic_hits = {
            t: self._match('topic : "{}"'.format(t.replace(".", " "))) for t in terms if matches[t]
        }
        denominator = sum(weights.values())
        known_denominator = sum(weights[t] for t in terms if matches[t]) or denominator

        scored: list[tuple[float, float, int, float, int, list[str]]] = []
        for rowid in {rowid for hits in matches.values() for rowid in hits}:
            hit = [t for t in terms if rowid in matches[t]]
            coverage = sum(weights[t] for t in hit) / denominator
            topic = sum(weights[t] for t in hit if rowid in topic_hits[t]) / denominator
            bonus = 0.15 * topic + (0.05 if self.cards[rowid].is_hardware and len(hit) >= 2 else 0.0)
            # A near-unique proper name (JEPA, Multi-Branch) identifies its card
            # directly; generic context words around it must not outvote it.
            if entity_distinctive.intersection(hit):
                bonus += 0.30
            bm25 = sum(matches[t][rowid] for t in hit)
            anchored = len(anchors.intersection(hit))
            scored.append((coverage + bonus, bm25, rowid, coverage, anchored, hit))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        # Only strict identifiers veto: soft ones (sizes, quants, external platform
        # versions, GPU models) may freely co-occur with a real anchored entity.
        strict = [i for i in _identifiers(_fold(q)) if _is_strict_identifier(i)]
        if strict:
            pool = [self.cards[item[2]] for item in scored[:8]]
            if not all(any(_contains_identifier(c, ident) for c in pool) for ident in strict):
                return []

        accepted = []
        for score, _bm25, rowid, _coverage, _anchored, hit in scored:
            hit_set = set(hit)
            if len(hit) >= 2:
                # Coverage is measured over terms memory actually knows: unseen
                # everyday words in a long sentence must not dilute a real anchor.
                coverage_known = sum(weights[t] for t in hit) / known_denominator
                topic_known = (
                    sum(weights[t] for t in hit if rowid in topic_hits[t]) / known_denominator
                )
                passes = bool(distinctive.intersection(hit_set)) and (
                    coverage_known + 0.15 * topic_known >= 0.5
                )
            elif len(hit) == 1:
                # One hit is evidence only when it is a rare named entity.
                passes = bool(entity_single.intersection(hit_set))
            else:
                passes = False
            if passes:
                accepted.append((rowid, round(score, 4)))
        return accepted

    def _stack_blocked(self, q: str) -> bool:
        """True when q claims a version of the local stack that memory never recorded.

        Only platform+version phrases naming a stack the candidate hardware cards
        *affirm* (e.g. ROCm on the RX 7600 PC) block when absent; platforms the cards
        negate or never mention (CUDA on AMD) are external and never block.
        """
        claims = [(m.group(1), m.group(2)) for m in _VERSIONED_NAME_RE.finditer(_fold(q))]
        if not claims:
            return False
        anchors = _hardware_anchors(q)
        if not anchors:
            return False
        scope = [
            c
            for c in self.cards
            if c.is_hardware and any(set(a) <= _card_token_set(c) for a in anchors)
        ]
        if not scope:
            return False
        for platform, version in claims:
            phrase = f"{platform} {version}"
            if any(_contains_identifier(c, phrase) for c in scope):
                continue
            if any(platform in _affirmed_platforms(c) for c in scope):
                return True
        return False

    def _hardware_fallback(self, q: str) -> list[tuple[int, float]]:
        """Best hardware card when q explicitly names a local hardware entity.

        Unrelated external software/model terms in the same sentence never veto
        this recall; strict fake-paper/benchmark identifiers still do.
        """
        anchors = _hardware_anchors(q)
        if not anchors:
            return []
        strict = [i for i in _identifiers(_fold(q)) if _is_strict_identifier(i)]
        terms = self._terms(q)
        best: tuple[int, int] | None = None
        for rowid, card in enumerate(self.cards):
            if not card.is_hardware:
                continue
            if not any(set(a) <= _card_token_set(card) for a in anchors):
                continue
            if any(not _contains_identifier(card, s) for s in strict):
                continue
            overlap = sum(1 for t in terms if _contains_identifier(card, t))
            key = (overlap, -rowid)
            if best is None or key > best:
                best = key
        if best is None:
            return []
        return [(-best[1], 1.0)]

    def recall_for_turn(self, user_text: str, top_k: int = 2) -> str:
        """Pre-turn recall for chat: same grounded lookup as ``query``."""
        return self.query(user_text, top_k=top_k)

    def query(self, q: str, stage_hint: str = "grounding", top_k: int = 3) -> str:
        """Return a <= 90-word cited summary, or exactly ``NOT_IN_MEMORY``.

        ``stage_hint`` is accepted for ``memo_fn`` compatibility; retrieval is stateless.
        """
        text = q or ""
        if self._stack_blocked(text):
            return NOT_IN_MEMORY
        # An explicitly named local hardware entity always recalls its hardware card;
        # unrelated external terms (FlashAttention-3, CUDA 12.4, 34B) never veto it.
        ranked = (self._hardware_fallback(text) or self._rank(text))[: max(top_k, 0)]
        if not ranked:
            return NOT_IN_MEMORY
        terms = self._terms(q)
        best_id, best_score = ranked[0]
        answer = self._format(self.cards[best_id], terms, MAX_WORDS)
        for rowid, score in ranked[1:]:
            card = self.cards[rowid]
            if score < best_score * 0.9:
                break
            extra = f"Ver também [{card.card_id} | {card.source}] {_clip_words(card.topic, 12)}"
            if len(f"{answer} {extra}".split()) > MAX_WORDS:
                break
            answer = f"{answer}\n{_MARKUP_RE.sub('', extra)}"
        return answer

    @staticmethod
    def _format(card: _Card, terms: list[str], budget: int) -> str:
        header = f"[{card.card_id} | {card.source}]"
        # The addendum and the source verdict qualify the claim, so they are never dropped.
        qualifiers = [CARD_ADDENDA.get(card.card_id, "")]
        verdict = card.note.removesuffix(qualifiers[0]).strip()
        if verdict.startswith("Veredito"):
            qualifiers.append(_clip_words(verdict, 20))
        tail = " ".join(part for part in qualifiers if part)
        # Many extracted topics are just the truncated start of the mechanism.
        if _canonical(card.mechanism).startswith(_canonical(card.topic)[:30]):
            title = ""
        else:
            title = card.topic.rstrip(".") + "."
        remaining = budget - len(f"{header} {title} {tail}".split())
        body = _excerpt(card.mechanism, terms, remaining)
        return _MARKUP_RE.sub("", " ".join(part for part in (header, title, body, tail) if part))


@functools.lru_cache(maxsize=1)
def get_default_store() -> GroundedMemoStore:
    """Process-wide store over the default concept cards."""
    return GroundedMemoStore()


def recall_for_turn(user_text: str, top_k: int = 2) -> str:
    """Pre-turn recall over the default store; ``NOT_IN_MEMORY`` when ungrounded."""
    return get_default_store().query(user_text, top_k=top_k)
