# LFM3-1.7B T3 Orchestrator — ultra-fast local front door

> **PT-BR (resumo):** orquestrador local de 1,7B (fine-tune de
> `LiquidAI/LFM3-1.7B`, GGUF Q8_0) que roda a ~105–115 tok/s numa RX 7600 8 GB
> (~1,8 s/turno). Ele **não** faz o trabalho pesado: faz triagem
> (esclarecer vs. despachar), estrutura pedidos vagos e delega via
> `<tool_call><function=delegate_task>` para agentes/models mais fortes,
> com memória local fundamentada (SQLite FTS5/BM25, <10 ms, 0 VRAM).
> Resultados negativos estão reportados honestamente — leia a seção
> “What didn’t work”.

A **1.7B local front-door orchestrator** for T3 Code / OpenCode: a fine-tune of
[`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) that triages
every turn — clarify when a blocking ambiguity exists, otherwise dispatch a
structured brief with a subtask plan — and delegates heavy work via **native
`<tool_call>` delegation** to stronger or cheaper workers. Grounded local
memory (`GroundedMemoStore`, SQLite FTS5/BM25, <10 ms lookup, 0 VRAM) replaces
parametric memorization: facts are either retrieved or the model abstains with
`NOT_IN_MEMORY`.

Measured on an **RX 7600 8 GB** with `llama-server` b12939: **~105–115 tok/s,
~1.8 s/turn**, 100% valid output format on the locked held-out set.

**Release status (Stage 9, 2026-12-09) — two checkpoints, final:**

| Checkpoint | Role | Q8_0 GGUF SHA-256 | Blind evidence |
| --- | --- | --- | --- |
| **`v24_champion`** (`lfm3-t3-v24-champion`) | **Default general 1.7B** | `7d98943e…69c23d8` | Top 1.7B in all 4 judging rounds of one saved run (`5.31`, `4.86`, `5.60`, `5.41`) |
| `v26_soup_065` (`lfm3-t3-v26-orch`) | Optional pure-orchestrator specialist | `dcad6187…dc61c225e` | Top 1.7B Orchestrator score in Stage 8 (`6.63`) and Stage 9 (`6.22`), same saved run; weaker open chat |

Across four blind judging rounds (`v23..v27`), internal metrics (`val_48`,
`mt_val_16`) stopped predicting blind held-out quality — `v27_ep05` set new
internal records yet ranked last among the 1.7B models. We read this as the
**1.7B Pareto frontier for this recipe** and stopped DPO churn on `v24`.

**Not validated as an autonomous agent.** In a live T3 Code session through the
`pi` harness (2026-12-09), `v24_champion` got a vague request, invented file
paths, passed an argument the tool does not have and repeated the failing call
until a guard stopped it. In a follow-up with mocked tools it made 7 tool calls
and never answered the user; `v26` did answer. The "Live T3 Dispatch" checks
below are one scripted `is_prime(n)` scenario. Use a call limit and a
duplicate-call guard.


## Architecture & scientific findings

**What worked (Stage 6 champion pipeline, `v24_champion`):**

1. **Warm-start SFT** (LoRA r=16) from the prior Exec-v21 champion, preserving
   its 100% JSON validity: val NLL 0.5974, unseen structural val 0.6667.
2. **On-policy rejection sampling (RFT):** sampled the SFT model itself on real
   `llama-server` (`k=6 @ T=0.8`; pass@1 63.8% → pass@6 89.2%), kept 214
   verified traces. Micro-RFT lifted unseen val **0.6667 → 0.8031 (+13.6 pp)**.
3. **Matched-`<think>` DPO+RPO** (`rpo_alpha=1.0`, `beta=0.1`): identical
   short `<think>` (40–120 tok) in chosen *and* rejected prevents `<think>`
   collapse. Unseen val structural score **0.8594** (Stage-6 best), healthy ~46-token `<think>`,
   0 `role=work` leaks, `xml_valid = 1.0`.
4. **Model Soup + surgical WSP/DAWE as guards:** soup α=0.85 reached 0.8479;
   DAWE plateau sweep (α 0.25–0.65) never beat α=0 — reported, not promoted.
   Earlier, WSP/DAWE α=0.5 fixed an override case (5/6 semantic) while editing
   0.07% of weights.
5. **Multiturn JSON/chat triage** with reason-before-commitment `<think>`
   (extract constraints → check conflicts/missing slots → decide
   `clarify|dispatch` → emit tool call/JSON).

**What didn’t work — negative results, kept on purpose:**

- **32-layer unrolled loop at matched parameter count:** pass-2 gates never
  opened (`tanh(gate)` ≈ 0.001); val NLL worse (+0.0282) and decode −19%.
  Cleanly falsified, reverted (`src/looped_lfm3.py` retained as a record).
- **20-prompt keyword EGGROLL:** dev composite 0.44 → 0.82 while OOD smoke
  regressed to 1/6 strict (2/6 semantic). Small dev sets overfit; Stage 6
  therefore gates evolution on a disjoint unseen-val set (0 false promotions).
- **Parametric MeMo-v3 memory:** confabulated paper details and poisoned the
  executive’s routing in ablation. Replaced by grounded retrieval, which
  abstains instead of inventing.

## Verified benchmarks

Locked held-out set — 12 unseen multi-turn scenarios / 29 turns, zero 8-gram
overlap with training data, judged **blind** by two independent reviewers
(Claude Opus 5.5 High + Gemini 4 Neon High). The 1.7B is the *front door*, not
the brain: the 26.4B reference wins overall, the 1.7B wins on speed by ~64×
and on individual triage turns `h02`/`h07`.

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

| Stage 6 model | Speed | JSON valid | Dual score | Chat | Orch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | **8.07** | 8.28 | 7.85 |
| **`v24_champion` (this release)** | **115.3 tok/s, 1.8 s/turn** | **100%** | **5.31** | 4.98 | 5.63 |
| Exec-v21 (+Opt2) | 115.4 tok/s | 100% | 4.87 | 4.16 | 5.57 |
| v24_soup_085 | 115.2 tok/s | 100% | 4.85 | 4.28 | 5.43 |
| T3-v23-DAWE α0.5 | 115.2 tok/s | 58.3% | 1.13 | — | — |

Progression highlights (full ledger in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)):

- **Stage 4:** Exec-v21 + grounded memory reached dual **5.59** (best 1.7B at
  the time) vs 26.4B at 8.20; the 32-layer loop pilot was falsified.
- **Stage 5:** WSP/DAWE α=0.5 — 5/6 semantic on the probe suite; cosine
  EGGROLL promoted on dev, regressed OOD (1/6 strict) → not promoted.
- **Stage 6:** pipeline above; champion structural score **0.8594**; 6-prompt smoke
  5/6 in one run, 4/6 in the selection run and in the Stage 7 rerun.
- **Live end-to-end dispatch:** champion emitted a valid
  `<tool_call><function=delegate_task>` (2.46 s, 107.1 tok/s) → real OpenCode
  free worker implemented & verified `is_prime(n)` on 5 edge cases (exit 0) →
  champion synthesized the PT-BR result (1.39 s). **6/6 PASS.**
- **Stage 7 (`v25` surgical ablation — rejected by pre-registered blind gate):**
  warm-started from `v24_champion` on 640 surgical SFT + 360 matched-`<think>`
  DPO pairs targeting `h06`/`h09`/`h12`. Live T3 dispatch passed 6/6 (`17.3 s`
  with `opencode/muse-ember-1.1-free`), `h06` jumped **+2.25** (`4.50` vs `2.25`
  dual), and `QuantumBench` leakage disappeared — **but** `val_48` fell
  (`0.7083` vs `0.7292` under the same runner), `h02` regressed (**−2.75**),
  and Turn-2 `clarify` regressions rose (`3` vs `2`). In a second
  blind dual review (Opus 5.5 High + Neon High, 4 models), `v25_rpo` tied
  slightly behind `v24_champion` (**4.79** vs **4.86** dual; both beat
  `Exec-v21` at **4.36**; 26.4B reference **7.77**). By our pre-registered
  promotion rule, **`v24_champion` remains the official public release**.

| Stage 7 blind head-to-head (4 models) | Speed | JSON valid | Opus | Neon | **Dual** | Chat | Orch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.58 | 7.96 | **7.77** | 8.21 | 7.34 |
| **`v24_champion` (public release)** | **115.3 tok/s, 1.8 s/turn** | **100%** | 4.46 | 5.25 | **4.86** | 4.29 | 5.42 |
| `v25_rpo` (surgical ablation, not promoted) | 114.9 tok/s, 2.1 s/turn | 100% | 4.50 | 5.08 | **4.79** | 4.25 | 5.33 |
| Exec-v21 (+Opt2) | 115.4 tok/s, 1.9 s/turn | 100% | 4.25 | 4.46 | **4.36** | 3.59 | 5.13 |

- **Stage 8 (`v26_soup_065` — pure on-policy multi-turn DPO+RPO, zero SFT, `--no-preserve-thinking` parity):**
  fixing `v25`'s off-policy SFT forgetting and template-parity mismatch pushed
  **unseen `val_48` to `0.7500`** (new 1.7B record vs `v24` `0.7292`) and lifted
  **Orchestrator blind dual score to `6.63/10`** (`+0.59` over `v24`, `h10` T2
  `+3.00`, `h09` override `+2.25`, closing to within `0.71` of the 26.4B model
  at ~64× speed!). However, its small synthetic hardware-chat pool (`Pool C`)
  regressed open chat (`h02` −5.50, `h06` −1.75), leaving `v24_champion` #1
  **Overall** across all three blind rounds (`5.60` vs `5.43` vs
  `Exec-v21` `5.37`; 26.4B `7.81` — judged blind by Gemini 4 Neon High +
  Muse Ember 1.1 High). **`v24_champion` stays the default public release**,
  while `v26_soup_065` is documented as a pure-orchestrator trade-off checkpoint.

| Stage 8 blind head-to-head (4 models) | Speed | JSON valid | Neon | Muse Ember | **Dual** | Chat | **Orch** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.92 | 7.70 | **7.81** | 8.24 | 7.34 |
| **`v24_champion` (default public release)** | **115.3 tok/s, 1.8 s/turn** | **100%** | **5.50** | **5.70** | **5.60** | **5.11** | 6.04 |
| `v26_soup_065` (pure-orch specialist, not default) | 115.2 tok/s, 1.8 s/turn | 100% | 5.25 | 5.60 | **5.43** | 4.23 | **6.63** |
| Exec-v21 (+Opt2) | 115.4 tok/s, 1.9 s/turn | 100% | 5.04 | 5.70 | **5.37** | 4.64 | 6.10 |

- **Stage 9 (`v27_ep05` — on-policy DPO+RPO with 0 synthetic chat pool; REJECTED negative ablation):**
  288 pairs (120 genuine `v24_champion` rollouts, 0 edited, 0 Pool C + 168
  Pool D replay; 0 leaks), `beta=0.1`, `rpo_alpha=1.0`, `lr=4e-6`, peak
  `4.62 GB`. `v27_ep05` set new 1.7B **internal** records — `val_48 = 0.7917`,
  `mt_val_16 = 4/16`, `chat_guard_16 = 14/16`, `100%` JSON, `114.3 tok/s`,
  Live T3 Dispatch PASS (`16.61 s` worker, `role=design`) — but placed **last
  among the 1.7B models** in the fourth blind review. Packets were swapped-order
  (4/4 derangement): Packet A scored by Gemini 4 Neon High, Packet B by Muse
  Ember 1.1 High (Claude hit its 5 h limit); the unblinded ranking was unanimous.

| Stage 9 blind head-to-head (4 models) | Speed | JSON valid | Neon (A) | Muse Ember (B) | **Dual** | Chat | **Orch** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini 26.4B (reference) | 13.2 tok/s, 114.5 s/turn | 91.7% | 7.42 | 7.50 | **7.46** | 8.03 | 6.94 |
| **`v24_champion` (default public release)** | **115.3 tok/s, 1.8 s/turn** | **100%** | 4.92 | 5.90 | **5.41** | **5.05** | 5.77 |
| `v26_soup_065` (pure-orch specialist) | 115.2 tok/s, 1.8 s/turn | 100% | 4.83 | 5.80 | **5.32** | 4.37 | **6.22** |
| `v27_ep05` (rejected; best internal metrics) | 114.3 tok/s, 1.8 s/turn | 100% | 4.33 | 5.70 | **5.02** | 4.25 | 5.74 |

**Conclusion (4 blind rounds, `v23..v27`):** internal gates (`val_48`,
`mt_val_16`) diverged from blind held-out quality — `v25` and `v27` both
"won" internally and lost blind. This is the 1.7B Pareto frontier for this
recipe: further DPO on `v24` trades chat for orchestration (or neither), not
both. Ship `v24_champion` as the default, `v26_soup_065` as the opt-in
orchestrator specialist; stop iterating on this base.

## Quickstart

Download the GGUF from [Hugging Face](https://huggingface.co/uno-neon/lfm3-1.7b-t3-orchestrator) (or build it with
`scripts/merge_and_export.py`), then:

```powershell
# 1. Serve it (llama.cpp b12939; --reasoning-budget is a *server* flag honored
#    only via /v1/chat/completions — a Stage-5 finding, not a per-request field):
llama-server -m /path/to/v24_champion_q8_0.gguf `
  -ngl 99 -fa on --host 127.0.0.1 --port 8181 -c 8192 --reasoning-budget 220

# Optional: copy lfm3-gpu-presets.example.ini to lfm3-gpu-presets.ini, set the
# GGUF paths and run start-lfm3-gpu.cmd to serve both checkpoints.

# 2. Terminal chat UI (starts/stops llama-server for the selected model):
.\.venv-rocm\Scripts\python.exe scripts\chat_tui.py

# 3. One-shot CLI:
.\.venv-rocm\Scripts\python.exe scripts\orch.py "seu pedido aqui"
```

Sampling parity with the base model: `temperature=0.1, top_k=50,
repetition_penalty=1.1`, `<think>` ON (tool call / JSON is read after
`</think>`). Keep `temperature=0.1` for tool calling.

OpenCode provider snippet (`~/.config/opencode/opencode.json`, adapt paths):

```json
{
  "provider": {
    "lfm3-local": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8181/v1", "apiKey": "local" },
      "models": {
        "lfm3-t3-v24-champion": { "name": "LFM3-1.7B T3 Orchestrator (default, Q8_0)" },
        "lfm3-t3-v26-orch": { "name": "LFM3-1.7B T3 Orchestrator specialist (Q8_0)" }
      }
    }
  }
}
```

> **Caveat (smoke, 2026-12-09):** used directly as OpenCode's general `build`
> agent (`opencode run -m local-lfm3/lfm3-t3-v24-champion "…"`), the 1.7B
> connects fine but loops on trivial `bash` tool calls until timeout. Use it
> as a front door with the T3 orchestrator system prompt (or plain
> `/v1/chat/completions`), not as an autonomous coding agent.

## Repo map

- `src/contract.py` — system prompts, agent rosters (ID/OOD), JSON/tool-call
  schema, `<think>`-safe parser.
- `src/grounded_memo.py` — `GroundedMemoStore`: SQLite FTS5/BM25 memory
  (<10 ms, 0 VRAM, abstains with `NOT_IN_MEMORY`).
- `src/memo_bridge.py`, `src/rewards.py` — memo interview bridge; deterministic
  rewards/eval metrics shared by training and evaluation.
- `src/wsp_dawe.py`, `src/looped_lfm3.py`, `src/hw_guard.py` — surgical
  weight editing probes and the (falsified) looped-architecture pilot.
- `scripts/` — dataset builders (`build_t3_v24_dataset.py`, …), SFT/DPO+RPO
  ROCm trainers (`train_sft.py`, `train_dpo_rpo_rocm.py`), on-policy RFT
  (`rft_onpolicy_v24.py`), soup/DAWE/EGGROLL guards, evaluators, `chat_tui.py`,
  live T3 dispatch test (`test_live_t3_dispatch.py`).
- `tests/` — contract/reward unit tests, data builders, grounded-memo,
  training-config and guard tests (see [Reproducibility](#reproducibility)).
- `data/` — training/eval JSONL (immutable ID/OOD/stress splits are frozen;
  see `EXPERIMENT_LOG.md`).
- `EXPERIMENT_LOG.md` — **the full scientific ledger**, including every
  negative result and revert decision. Read it before citing any number.

## Reproducibility

```powershell
python -m venv .venv-rocm
.\.venv-rocm\Scripts\python.exe -m pip install -r requirements.txt
```

Training ran natively on Windows ROCm (RX 7600, 4.2–5.4 GB peak VRAM with
chunked `lm_head` CE) and on a Qualia L4; inference parity HF↔GGUF was verified
to ±0.001 on mean ID/OOD composite.

The full suite does **not** pass in a fresh clone. Ten test files need something
this repository does not ship:

- **Withheld data** (`data/v20`, the private gauntlet set): `test_grounded_memo.py`,
  `test_memo_bridge.py`, `test_eggroll_absurd.py`, `test_sweep_thinking_effort.py`,
  `test_v26_onpolicy_dpo.py`, `test_v27_onpolicy_dpo.py`. They pass when that data is present.
- **Qualia cloud SDK** (`qualia`): `test_data_factory_l4.py`, `test_grpo_config.py`.
- **`torch.distributed`**, missing from the Windows ROCm build:
  `test_eggroll_a100.py`, `test_grpo_v2_rosters.py`.

Everything else runs with:

```powershell
$skip = 'grounded_memo','memo_bridge','eggroll_absurd','sweep_thinking_effort','v26_onpolicy_dpo','v27_onpolicy_dpo','data_factory_l4','grpo_config','eggroll_a100','grpo_v2_rosters' | ForEach-Object { "--ignore=tests/test_$_.py" }
.\.venv-rocm\Scripts\python.exe -m pytest -q @skip
```

Training data mixes open datasets (Apache-2.0, CC-BY-4.0 and 60 rows from a
`llama3.3`-tagged dataset) with synthetic rows from open-weights teachers and
templates written with the help of AI coding assistants. See
[`DATA_SOURCES.md`](DATA_SOURCES.md) for licenses and for what is **not**
published here: some training data came from private notes, so the released
weights cannot be reproduced exactly from this repository.

## License & attribution

Fine-tune of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B).
Weights are governed by the upstream **LFM Open License v1.0** (`lfm1.0`,
Apache-2.0-structured with free commercial use under $10M USD annual revenue —
always verify current terms on the upstream model card before commercial
redistribution). Code and training/eval scripts in this repository are
released under the [MIT License](LICENSE); the upstream license text is in
[`LICENSE-LFM`](LICENSE-LFM) and third-party data in [`DATA_SOURCES.md`](DATA_SOURCES.md).
