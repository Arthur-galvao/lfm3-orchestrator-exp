# Release notes — v1.0 (`v24_champion`, 1.7B T3 front-door orchestrator)

## GitHub Release `v1.0` (`v24_champion`)

**LFM3-1.7B T3 Orchestrator (`v24_champion`, Q8_0 GGUF)** — an ultra-fast local
front door for T3 Code / OpenCode: ~105–115 tok/s on an RX 7600 8 GB (~1.8 s/turn),
100% valid JSON/tool-call format on the locked held-out set, native
`<tool_call><function=delegate_task>` delegation plus grounded local memory
(SQLite FTS5/BM25, <10 ms, 0 VRAM).

What worked (Stage 6, final protocol):

- Warm-start SFT from Exec-v21 → val NLL 0.5974, unseen structural val 0.6667.
- On-policy rejection sampling (`k=6 @ T=0.8`, pass@1 63.8% → pass@6 89.2%) +
  micro-RFT: unseen val **0.6667 → 0.8031**.
- Matched-`<think>` on-policy **DPO+RPO (`rpo_alpha=1.0`)**: val **0.8594**,
  healthy ~46-token `<think>`, zero `role=work` leaks. ← this checkpoint
  (`0.8594` is a mean structural score; the same checkpoint's pass@1 is `0.7292`,
  the number to compare with later stages).
- Model Soup (α=0.85, 0.8479), DAWE plateau and OOD-guarded EGGROLL acted as
  anti-overfit guards: no false promotions on unseen val.

Honest results, no hype:

- Blind dual review on 12 unseen multi-turn scenarios: **5.31/10 dual**
  (Opus 4.88 / Neon 5.73), best 1.7B in the set, 100% JSON — vs **8.07/10** for a
  26.4B reference at 13.2 tok/s / 114.5 s/turn. A 1.7B is a front door
  (triage/clarify/delegate), not a replacement for large models; it still beat
  the 26.4B on individual turns `h02`/`h07` at ~64× the speed.
- All blind rounds judged **one saved run** of 12 scenarios with LLM judges;
  small gaps between the 1.7B models are not significant.
- Not validated as an autonomous agent: in a live T3 Code session through the
  `pi` harness, `v24` invented paths and repeated a failing tool call.
- Scripted end-to-end check: valid `delegate_task` → real OpenCode free worker verified
  `is_prime(n)` → PT-BR synthesis. **6/6 PASS.**
- Negative results kept in the log: 32-layer unrolled loop (gates never opened,
  reverted), 20-prompt keyword EGGROLL (dev ↑, OOD 1/6 — overfit), parametric
  MeMo-v3 memory (confabulated; replaced by grounded retrieval).
- **Stage 7 (`v25_rpo` surgical ablation — rejected by pre-registered blind gate):**
  fixed `h06` (+2.25 dual) and `QuantumBench` leakage, passed Live T3 Dispatch
  6/6, but tied slightly behind `v24_champion` (**4.79** vs **4.86** dual in a
  second 4-model blind review; `Exec-v21` **4.36**; `26.4B` **7.77**) with a
  `h02` regression (−2.75) and lower `val_48` (`0.7083` vs `0.7292`). Keeping
  **`v24_champion`** as the official public release.
- **Stage 8 (`v26_soup_065` pure on-policy DPO+RPO, zero SFT, `--no-preserve-thinking` parity):**
  new 1.7B record on `val_48` (**0.7500**) and **Orchestrator blind dual 6.63/10**
  (`+0.59` over `v24`, `h10` T2 `+3.00`, `h09` `+2.25`), but regressed open chat
  (`4.23` vs `5.11`), leaving **`v24_champion`** #1 Overall across 3
  blind rounds (**5.60** vs `5.43` vs `Exec-v21` `5.37`).
- **Stage 9 (`v27_ep05`, 100% genuine `v24` rollouts, no synthetic chat pool — rejected):**
  best internal metrics of the project (`val_48` **0.7917**, `mt_val_16` 4/16,
  `chat_guard_16` 14/16, Live T3 Dispatch PASS) yet last among the 1.7B models
  in a fourth blind review (swapped-order packets; Gemini 4 Neon High + Muse
  Ember 1.1 High; unanimous): 26.4B **7.46**, **`v24_champion` 5.41**,
  `v26_soup_065` **5.32** (Orch **6.22**, #1 1.7B), `v27_ep05` **5.02**.
- **Conclusion:** after four blind rounds (`v23..v27`) internal metrics no
  longer predict blind quality — the 1.7B Pareto frontier for this recipe.
  DPO churn on `v24` stops here.

Artifacts ([Hugging Face](https://huggingface.co/uno-neon/lfm3-1.7b-t3-orchestrator)):

- **`v24_champion_q8_0.gguf`** — default general checkpoint, top 1.7B in all 4
  judging rounds of one saved run (`5.31`, `4.86`, `5.60`, `5.41`). 1,846,237,728 B,
  SHA-256 `7d98943ee0321d806893dfdf4b51d9994de1b18228b199d1fcfd1fcdd69c23d8`.
- **`v26_champion_q8_0.gguf`** (`v26_soup_065`) — optional pure-orchestrator
  specialist, top 1.7B Orchestrator score in Stages 8 (`6.63`) and 9 (`6.22`), weaker
  open chat. 1,846,237,792 B,
  SHA-256 `dcad6187bde75cbf2339b5b8342335754f2defe180bc59865b3ad7bdc61c225e`.

Training/eval code, most dataset builders and the experiment ledger are in this
repo; data built from private notes is not (see `DATA_SOURCES.md`). Base model: `LiquidAI/LFM3-1.7B` (**LFM Open License v1.0**,
`lfm1.0`).
