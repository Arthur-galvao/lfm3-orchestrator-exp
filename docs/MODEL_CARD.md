---
base_model: LiquidAI/LFM3-1.7B
tags:
  - lfm3
  - orchestrator
  - tool-calling
  - gguf
  - q8_0
  - pt-br
  - agent
language:
  - pt
  - en
base_model_relation: finetune
license: other
license_name: lfm1.0
license_link: LICENSE
datasets:
  - OpenAssistant/oasst2
  - NousResearch/hermes-function-calling-v1
  - lockon/xlam-function-calling-60k
  - MadeAgents/xlam-irrelevance-7.5k
  - annajuliaasf/tool-calling-traces-ptbr
  - nvidia/Nemotron-RL-QA-Abstention-v1
  - Muse-research/UncertaintyGym
pipeline_tag: text-generation
---

# LFM3-1.7B T3 Orchestrator (`v24_champion`)

> **PT-BR:** orquestrador local de 1,7B (fine-tune de `LiquidAI/LFM3-1.7B`, GGUF Q8_0)
> que roda a ~105–115 tok/s numa RX 7600 8 GB (~1,8 s/turno). Ele **não** executa o trabalho
> pesado: ele faz triagem na porta de entrada — esclarece quando falta informação crítica,
> estrutura pedidos vagos e delega subtarefas via `<tool_call><function=delegate_task>`
> para agentes/LLMs mais fortes, usando memória local fundamentada
> (`GroundedMemoStore`, SQLite FTS5/BM25, <10 ms, 0 VRAM). Resultados negativos são
> reportados honestamente abaixo.

## Model summary

- **Base:** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) (tri-hybrid
  shortconv + SWA + full attention).
- **Code, evals and experiment log:** [GitHub](https://github.com/Arthur-galvao/lfm3-orchestrator-exp)
- **This checkpoint (`v24_champion`, Q8_0 GGUF, 1,846,237,728 bytes):**
  SHA-256 `7d98943ee0321d806893dfdf4b51d9994de1b18228b199d1fcfd1fcdd69c23d8`.
  Selected as Stage-6 champion: best mean structural score on 48 unseen prompts
  (`0.8594`; pass@1 is `0.7292` under the runner used for later versions), `xml_valid = 1.0`, `role=work` leaks = 0, healthy `<think>` ≈ 46 tokens.
- **Speed (RX 7600 8 GB, `llama-server` b12939, Vulkan):** ~105–115 tok/s decode,
  ~1.8 s/turn on the locked held-out set — roughly **64× faster per turn than the
  26.4B reference model** used for comparison (13.2 tok/s, 114.5 s/turn).
- **Blind review:** top 1.7B model in 4 blind judging rounds **of one saved run**
  (Stages 6–9: `5.31`, `4.86`, `5.60`, `5.41`), 12 scenarios, LLM judges.
- **Optional specialist checkpoint (`v26_soup_065`, Q8_0, 1,846,237,792 bytes):**
  SHA-256 `dcad6187bde75cbf2339b5b8342335754f2defe180bc59865b3ad7bdc61c225e`.
  Pure on-policy DPO+RPO soup (`0.65·v26_ep2 + 0.35·v24_champion`); top 1.7B
  Orchestrator score in Stage 8 (`6.63`) and Stage 9 (`6.22`), pass@1 `0.7500`,
  but weaker open chat (`4.37` vs `5.05`). Use it only when the turn mix is
  almost entirely triage/dispatch.

## Intended use — and the 1.7B ceiling

**Use it as an ultra-fast front door, not as the brain.** In a T3 Code / OpenCode
setup it should:

1. **Triage** each user turn: `clarify` (ask 1–3 sharp questions) vs. `dispatch`
   (act now, even on short requests), without over-asking on clear prompts.
2. **Structure** loose ideas into unambiguous briefs (goal / scope / constraints /
   done criteria) and a parallel/sequential subtask plan.
3. **Delegate** heavy work via native `<tool_call><function=delegate_task>` XML to
   stronger/cheaper worker models, then synthesize their results for the user.
4. **Ground** factual lookups in a local SQLite FTS5/BM25 store
   (`GroundedMemoStore`) instead of parametric memory, abstaining with
   `NOT_IN_MEMORY` when the fact is not stored.

**Explicit ceiling:** a 1.7B model does **not** match 26B+ models on open technical
builder chat or adversarial constraint overrides (blind dual-review Chat:
**4.98/10 vs 8.28/10** in Stage 6; **5.05/10 vs 8.03/10** in Stage 9). It is
also not an autonomous coding agent: plugged directly into OpenCode's `build`
agent it loops on trivial shell tool calls. Route hard reasoning, code generation at scale, and
adversarial checks to a larger model. Also known weaknesses (Stage 6 blind review):
JSON-mode constraint overrides of the “ignore instruction X” form, immediate
dispatch on follow-up turns, and a few PT-BR idioms (“gerenciador de tarefas”).

**Not validated as an autonomous agent.** In a live T3 Code session through the
`pi` harness (2026-12-09), `v24_champion` got a vague request, invented file
paths, passed an argument the tool does not have and repeated the failing call
until a guard stopped it. In a follow-up with mocked tools it made 7 tool calls
and never answered the user; `v26` did answer. The "Live T3 Dispatch" checks
below are one scripted `is_prime(n)` scenario. Use a call limit and a
duplicate-call guard.

Out of scope: general-purpose chat replacement, factual QA without the grounded
store, code execution, web browsing.

## How to run (official sampling config)

Use `llama-server` **b12939** and the OpenAI-compatible chat endpoint. Findings
from the thinking-effort sweep: `--reasoning-budget` is enforced **only** as a
server flag honored via `/v1/chat/completions` (it is ignored on `/completion`
and as a per-request field).

```bash
llama-server \
  -m /path/to/v24_champion_q8_0.gguf \
  -ngl 99 -fa on \
  --host 127.0.0.1 --port 8181 \
  -c 8192 \
  --reasoning-budget 220
```

```bash
curl http://127.0.0.1:8181/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm3-t3-v24",
    "messages": [
      {"role": "system", "content": "<orchestrator system prompt from src/contract.py>"},
      {"role": "user",   "content": "preciso de uma função python is_prime(n) rápida e verificada; delega pro worker e me traz o resumo"}
    ],
    "temperature": 0.1,
    "top_k": 50,
    "repeat_penalty": 1.1,
    "max_tokens": 2048
  }'
```

Sampling parity with the base model: `temperature=0.1, top_k=50,
repetition_penalty=1.1`, `<think>` **ON** (parser reads the tool call / JSON
after `</think>`). For tool calling, keep `temperature=0.1` — higher values
degrade `<tool_call>` format validity.

## Training pipeline (summary)

1. **Warm-start SFT (LoRA r=16)** from the prior `Exec-v21` champion (preserving
   its 100% JSON validity), 1,781 rows: 30% Exec-v21 replay + cleaned v23 T3
   data + targeted override/escalation/contradiction/abstention examples.
   Best val NLL **0.5974**; unseen structural val 0.6667.
2. **On-Policy Rejection Sampling Fine-Tuning (RFT):** sampled the SFT model
   itself on real `llama-server` (`k=6 @ T=0.8`, pass@1 63.8% → pass@6 89.2%),
   kept 214 verified traces / 122 think-matched DPO pairs. Micro-RFT lifted
   unseen val **0.6667 → 0.8031 (+13.6 pp)**.
3. **On-Policy DPO+RPO** (`rpo_alpha=1.0`, `beta=0.1`, matched-length
   `<think>` in both chosen and rejected — this matching is what prevents
   `<think>` collapse): structural score **0.8594**, the Stage-6 best.
4. **Model Soup / DAWE / EGGROLL as guards, not promoters:** soup α=0.85
   reached 0.8479; DAWE plateau sweep did not beat the α=0 baseline; the
   OOD-guarded EGGROLL's unseen-val gate blocked all promotions (0 false
   promotions). Champion selection followed the frozen protocol, not dev score.

Earlier stages (see the GitHub `EXPERIMENT_LOG.md` for the full ledger):
seed SFT + GRPO-family experiments on Qualia L4, soup_a25 champion
(mean ID/OOD 0.8494 with exact HF↔GGUF parity ±0.001), dual-model MeMo
experiments, and surgical WSP/DAWE editing (α=0.5 fixed an override case at
5/6 semantic while touching 0.07% of weights).

### Honest negative results (kept, not hidden)

- **32-layer unrolled loop (parameter-matched):** the pass-2 gates never opened
  (`tanh(gate)` ≈ 0.001); worse val NLL (+0.0282) and −19% decode speed. Reverted.
- **20-prompt keyword EGGROLL:** dev composite 0.44 → 0.82, but OOD smoke
  regressed to 1/6 strict (2/6 semantic). Dev-set evolution overfits; the
  OOD-guarded gate in Stage 6 exists because of this lesson.
- **Parametric MeMo-v3 memory:** confabulated paper details and poisoned the
  executive's routing (100% of an ablation's mode-accuracy drop). Replaced by
  the grounded SQLite store, which abstains instead of inventing.

## Benchmarks

Locked held-out set: 12 multi-turn scenarios / 29 turns (zero 8-gram overlap with
training data), judged **blind** by two independent reviewers (Claude Opus 5.5 High
+ Gemini 4 Neon High), `--memo-backend grounded --max-tokens 2048`.

> **How to read the blind scores:** every model answered the held-out set
> **once**. Stages 7–9 re-judged the *same* saved `v24` and 26.4B answers next
> to each new candidate, so the four rounds measure judge agreement, not four
> independent runs. The set has only 12 scenarios and no confidence intervals;
> gaps such as 5.41 vs 5.32 are too small to rank models. The set was also first
> used in Stage 4, and its findings guided later training data, so it is not
> fully pristine. Scores come from LLM judges, not humans.

> **How to read `val_48`:** two different numbers were logged on the same 48
> prompts. `0.8594` is `v24`'s **mean structural score** (partial credit, Stage 6
> only). `0.7292` (`v24`), `0.7083` (`v25`), `0.7500` (`v26`) and `0.7917`
> (`v27`) are **pass@1** under one shared runner. Compare only the pass@1
> numbers with each other.

| Model | Speed | JSON valid | Opus | Neon | **Dual** | Chat | Orch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.83 | 8.30 | **8.07** | 8.28 | 7.85 |
| **v24_champion (this model)** | **115.3 tok/s, 1.8 s/turn** | **100%** | 4.88 | 5.73 | **5.31** | 4.98 | 5.63 |
| Exec-v21 (+Opt2) | 115.4 tok/s | 100% | 4.46 | 5.27 | 4.87 | 4.16 | 5.57 |
| v24_soup_085 | 115.2 tok/s | 100% | 4.29 | 5.41 | 4.85 | 4.28 | 5.43 |

Best 1.7B of the set, unanimously ranked #1 among 1.7B models by both reviewers,
and ahead of the 26.4B reference on individual turns `h02` and `h07` at ~64× the
speed — while still well behind it overall. That gap is the point: front door,
not brain.

**Live end-to-end check:** the champion emitted a valid
`<tool_call><function=delegate_task>` (2.46 s, 107.1 tok/s), a real OpenCode free
worker implemented and verified `is_prime(n)` on 5 edge cases (exit 0), and the
champion synthesized the PT-BR result (1.39 s). 6/6 checks PASS.

- **Stage 7 surgical ablation (`v25_rpo` — rejected by pre-registered blind gate):**
  A targeted warm-start follow-up (640 SFT + 360 matched-`<think>` DPO pairs)
  fixed `h06` PT-BR Task Manager diagnosis (`+2.25` dual) and removed `h09`
  `QuantumBench` leakage, while passing Live T3 Dispatch 6/6 (`17.3 s` with
  `opencode/muse-ember-1.1-free`). However, `val_48` dropped (`0.7083` vs
  `0.7292` under the identical runner), `h02` regressed (`−2.75`), and Turn-2
  `clarify` regressions increased (`3` vs `2`). In a fresh 4-model blind dual
  review (Opus 5.5 High + Neon High), `v25_rpo` scored **4.79** vs
  **`v24_champion` 4.86** vs `Exec-v21` **4.36** vs `Inkling-2-Mini 26.4B`
  **7.77**. Under our pre-registered promotion gate, **`v24_champion` remains
  the released checkpoint**.

| Stage 7 blind head-to-head | Speed | JSON valid | Opus | Neon | **Dual** | Chat | Orch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.58 | 7.96 | **7.77** | 8.21 | 7.34 |
| **`v24_champion` (this release)** | **115.3 tok/s, 1.8 s/turn** | **100%** | 4.46 | 5.25 | **4.86** | 4.29 | 5.42 |
| `v25_rpo` (surgical ablation, rejected) | 114.9 tok/s, 2.1 s/turn | 100% | 4.50 | 5.08 | **4.79** | 4.25 | 5.33 |
| Exec-v21 (+Opt2) | 115.4 tok/s, 1.9 s/turn | 100% | 4.25 | 4.46 | **4.36** | 3.59 | 5.13 |

- **Stage 8 pure on-policy multi-turn DPO+RPO (`v26_soup_065`, zero SFT, `--no-preserve-thinking` parity):**
  Reached a new 1.7B record on unseen `val_48` (**0.7500** vs `v24` `0.7292`) and
  **Orchestrator blind dual 6.63/10** (`+0.59` over `v24`, `h10` T2 `+3.00`,
  `h09` override `+2.25`, within `0.71` of 26.4B at ~64× speed), with `100%` JSON
  and Live T3 Dispatch PASS. However, its synthetic hardware-chat pool regressed
  Chat (`4.23` vs `v24` `5.11`), keeping **`v24_champion` #1 Overall** across
  all 3 blind rounds (**5.60** vs `v26` **5.43** vs `Exec-v21`
  **5.37** vs `26.4B` **7.81**; Gemini 4 Neon High + Muse Ember 1.1 High).
  `v24_champion` therefore remains the released default checkpoint.

- **Stage 9 (`v27_ep05` — 100% genuine `v24` rollouts, no synthetic chat pool; rejected):**
  288 on-policy DPO+RPO pairs (0 edited, 0 leaks). Best internal metrics of the
  project — `val_48 = 0.7917`, `mt_val_16 = 4/16`, `chat_guard_16 = 14/16`,
  `100%` JSON, `114.3 tok/s`, Live T3 Dispatch PASS — yet **last among the 1.7B
  models** in the fourth blind review (swapped-order packets, 4/4 derangement;
  Packet A Gemini 4 Neon High, Packet B Muse Ember 1.1 High; unanimous ranking):

| Stage 9 blind head-to-head | Speed | JSON valid | Neon (A) | Muse Ember (B) | **Dual** | Chat | **Orch** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.42 | 7.50 | **7.46** | 8.03 | 6.94 |
| **`v24_champion` (this release, default)** | **115.3 tok/s, 1.8 s/turn** | **100%** | 4.92 | 5.90 | **5.41** | **5.05** | 5.77 |
| `v26_soup_065` (optional orchestrator specialist) | 115.2 tok/s, 1.8 s/turn | 100% | 4.83 | 5.80 | **5.32** | 4.37 | **6.22** |
| `v27_ep05` (rejected) | 114.3 tok/s, 1.8 s/turn | 100% | 4.33 | 5.70 | **5.02** | 4.25 | 5.74 |

**What four blind rounds taught us (`v23..v27`):** internal metrics (`val_48`,
`mt_val_16`) stopped predicting blind held-out quality — two candidates that
won internally (`v25`, `v27`) lost blind, and the one that improved
orchestration (`v26`) paid for it in chat. We treat this as the 1.7B Pareto
frontier for this recipe and stopped further DPO on `v24`.

## Limitations & biases

- PT-BR/EN only; other languages untested. Technical fidelity drops on long,
  multi-constraint builder chat — delegate early.
- Deterministic eval composites reward format/routing; the blind dual review is
  the semantic-quality signal. Treat the composite as necessary, not sufficient.
- Training data mixes open datasets (Apache-2.0, CC-BY-4.0 and 60 rows from a
  `llama3.3`-tagged dataset) with synthetic rows from open-weights teachers and
  templates written with the help of AI coding assistants.
  Part of it came from the author's private notes and is not published. Domain
  skew toward software/AI-RD requests.
- Grounded memory only knows what was indexed locally; `NOT_IN_MEMORY` means
  “not stored”, not “false in the world”.

## License & attribution

Fine-tune of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B).
Weights are subject to the upstream **LFM Open License v1.0** (`lfm1.0`,
Apache-2.0-structured, free commercial use under $10M USD annual revenue) —
check the upstream model card before reusing these weights commercially. The
license text is in the `LICENSE` file of this repo.

**Changes from the base model:** weights were modified by LoRA SFT, rejection
sampling fine-tuning and DPO+RPO, merged and quantized to Q8_0 GGUF.

**Training data attribution:** oasst2, hermes-function-calling-v1 and
UncertaintyGym (Apache-2.0); xlam-function-calling-60k, xlam-irrelevance-7.5k and
Nemotron-RL-QA-Abstention-v1 (CC-BY-4.0); tool-calling-traces-ptbr (tagged
`llama3.3`: questions and tool schemas generated by Llama 3.3 70B, assistant
turns of the rows used here by Qwen3.6-27B). Rows were reformatted. Details in
`DATA_SOURCES.md` in the GitHub repository.

Code/training scripts: MIT License in the GitHub repository.
