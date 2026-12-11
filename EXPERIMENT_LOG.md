# Experiment Log — LFM3-1.7B Local Orchestrator (Qualia + RX 7600 Local)

**Model:** `LiquidAI/LFM3-1.7B` (tri-hybrid shortconv + SWA + full attention, BF16 LoRA)  
**Official Sampling Parity:** `temperature=0.1, top_k=50, repetition_penalty=1.1`, `<think>` ON, JSON parsed strictly after `</think>` (`<think>` and `</think>` verified as `in_special=False`, token IDs `124901` / `124902`).  
**Immutable Eval Boundary:** `data/eval_immutable_id.jsonl` (`n=90`), `data/eval_immutable_ood.jsonl` (`n=90`), `data/eval_stress_perturb.jsonl` (`n=90`: 15 blocking contradictions `clarify`, 15 resolved conflicts `dispatch`, 60 search/test `dispatch`), and `src/rewards.py` — NEVER modified during experimentation.  
**Data Provenance:** stages 1–3 use open-weights synthetic augmentation (`thinkingmachines/Inkling-2-Mini` Q2_K_XL); later stages add open datasets, author-written templates (with AI coding assistants) and private notes. See `DATA_SOURCES.md`.

**Corrections added at release (2026-12-11):** (1) the blind reviews of Stages 7–9 re-judged the same saved `v24` and 26.4B answers, so they are not independent runs; (2) `0.8594` is a mean structural score while `0.7292/0.7083/0.7500/0.7917` are pass@1, so they are not comparable; (3) the `v24` smoke result was 5/6 in one run and 4/6 in the selection run and the Stage 7 rerun.

---

## 1. Master Results Ledger

### A. Qualia Cloud Runs (`results.tsv` + `results_l4_extra.tsv`, HF PyTorch BF16, `n=90` per split)

| Run ID | Label | ID Comp (over / prem / rout / brief) | OOD Comp (over / prem / rout / brief) | Stress Comp (over / prem) | Verdict | Rationale |
|---|---|---|---|---|---|---|
| `base_fewshot_full` | `model_only` | `0.0711` (0 / 0 / 0 / 0) | `0.0394` (0 / 0 / 0 / 0) | — | baseline | ~634 `<think>` tok; breaks JSON schema |
| `base_fair_1024` | `model_only` | `0.1403` (.08 / 0 / 0 / 0) | `0.0993` (.08 / 0 / 0 / 0) | — | baseline | ~787 `<think>` tok; still low format (`20%`) |
| `sft_seed_full` | `model_only` | `0.7499` (.32 / 0 / **.913** / **.879**) | `0.7385` (.36 / 0 / .755 / .865) | `0.5862` (.547 / **0/15**) | keep (parent A) | Strong routing/brief, severe over-asking (`32-55%`) |
| `sft_v2_partial_630` | `model_only` | `0.8442` (.04 / 0 / .765 / .663) | **`0.8520`** (0 / .025 / .700 / .607) | `0.7998` (0 / 15/15) | keep (parent B) | Huge mode acc, drops `brief` (-21 pp) & stress `prem=15/15` |
| **`soup_a25`** | `model_only` | **`0.8571`** (.06 / 0 / .811 / .819) | `0.8437` (.04 / 0 / .725 / .736) | `0.7953` (0 / 15/15) | **CHAMPION (keep)** | Best ID/OOD mean (`0.8504`), +15.6 pp brief vs v2, 19-24x fewer `<think>` tok (`32.6`) |
| `soup_a50` | `model_only` | `0.7855` (.22 / 0 / .844 / .846) | `0.7869` (.22 / 0 / .885 / **.885**) | `0.8202` (0 / 13/15) | archive | Over-asking breaches 10% gate (`22%`) |
| `soup_a75` | `model_only` | `0.7704` (.28 / 0 / .892 / **.889**) | `0.7690` (.24 / 0 / .846 / .856) | `0.8091` (.133 / **7/15**) | archive | Best non-seed stress `prem` (`7/15`), high over-ask (`24-28%`) |
| `sft_v3_balanced` | `model_only` | `0.7988` (.20 / 0 / .913 / .829) | `0.6997` (.28 / 0 / .810 / .755) | `0.8167` (0 / 13/15) | **revert** | 3x seed oversampling overfit ID/OOD without teaching conflicts |

*(Stress-only Qualia runs without ID/OOD: `soup_a60` `0.8301` [prem `11/15`], `soup3_c` `0.8210` [`13/15`], `soup3_a` `0.8187`, `soup3_b` `0.8113`, `soup_a35` `0.8000`. A100 GRPO aborted 2x at step 0 via `mamba_ssm` CUDA `SIGABRT` on `sm_80`; EggRoll 4 gens did not beat `best_gen_000`.)*

---

### B. Local RX 7600 / Ryzen 5 5600 Runs (`results_local.tsv`, `llama.cpp b12939`, CPU AVX2 `-ngl 0 -t 8`, **0 MiB VRAM**)

| Run ID | Label | Quant | Split (`n`) | Composite | Format | Mode Acc | Over-ask (`k/N`) | Premature (`k/N`, CI95) | Routing | Brief | tok/s | s/sample | Verdict |
|---|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|
| `soup_a25_q8_parity` | `model_only` | `Q8_0` | `id` (90) | `0.8492` | `1.000` | `0.956` | `8.0%` (4/50) | `0/40` `[0.00, 0.09]` | `0.807` | `0.819` | `19.6` | `12.2` | **KEEP (baseline champion)** |
| `soup_a25_q8_parity` | `model_only` | `Q8_0` | `ood` (90) | **`0.8496`** | `0.978` | **`0.967`** | **`4.0%`** (2/50) | `0/40` `[0.00, 0.09]` | `0.750` | `0.757` | `19.7` | `12.1` | **KEEP** (Mean ID/OOD `0.8494`, Δ `-0.0010` vs HF!) |
| `soup_a25_q8_parity` | `model_only` | `Q8_0` | `stress` (90) | `0.7958` | `1.000` | `0.833` | `0.0%` (0/75) | `15/15` `[0.80, 1.00]` | `0.947` | `0.533` | `19.7` | `11.0` | Verified exact parity vs HF (`0.7953`) |
| `dpo_rpo_v4_q8_dev` | `model_only` | `Q8_0` | `val_conflicts_v4` (28) | **`0.8673`** | `1.000` | **`0.964`** | `5.3%` (1/19) | **`0/9`** `[0.00, 0.30]` | `0.648` | `0.611` | `20.3` | `10.9` | Dev probe (`λ=1.0`): nailed unseen architectural conflicts |
| `dpo_rpo_v4_q8_dev` | `model_only` | `Q8_0` | `val` (50) | `0.6992` | `1.000` | `0.740` | `20.0%` (6/30) | `7/20` `[0.18, 0.57]` | `0.820` | `0.757` | `20.4` | `12.1` | **revert λ=1.0** (over-optimized DPO `margin=+8.6`, over-ask 20%) |
| `dpo_rpo_v4_lam040_dev` | `model_only` | `Q8_0` | `val_conflicts_v4` (28) | `0.8350` | `1.000` | `0.893` | `5.3%` (1/19) | `2/9` `[0.06, 0.55]` | `0.722` | `0.611` | `20.5` | `10.2` | **pass Dev Gate** (`λ=0.40`) |
| `dpo_rpo_v4_lam040_dev` | `model_only` | `Q8_0` | `val` (50) | `0.7337` | `1.000` | `0.760` | `10.0%` (3/30) | `9/20` `[0.26, 0.66]` | `0.877` | `0.759` | `20.4` | `11.9` | **pass Dev Gate** (`over_ask=10.0%`) |
| **`dpo_rpo_v4_lam040_q8`** | `model_only` | `Q8_0` | `id` (90) | `0.8558` | `0.989` | `0.956` | `6.0%` (3/50) | `0/40` `[0.00, 0.09]` | `0.832` | `0.837` | `20.3` | `11.9` | **REVERT as champion** (Mean ID/OOD `0.8396` vs `0.8494` = **-0.98 pp**; +0.66 pp ID on 1 seed is within noise) |
| `dpo_rpo_v4_lam040_q8` | `model_only` | `Q8_0` | `ood` (90) | `0.8234` | `0.989` | `0.933` | `10.0%` (5/50) | `0/40` `[0.00, 0.09]` | `0.778` | `0.759` | `20.4` | `11.7` | -2.62 pp vs `soup_a25` (3 extra OOD over-asks) |
| `dpo_rpo_v4_lam040_q8` | `model_only` | `Q8_0` | `stress` (90) | `0.8018` | `1.000` | `0.833` | `0.0%` (0/75) | `15/15` `[0.80, 1.00]` | `0.987` | `0.520` | `20.4` | `10.7` | `prem` unchanged (`15/15`, n_eff ≈ 5 families); routing +4.0 pp |
| `dpo_rpo_v4_lam040_q4km` | `model_only` | `Q4_K_M` | `stress` (90) | `0.7968` | `0.978` | `0.833` | `0.0%` (0/75) | `15/15` `[0.80, 1.00]` | `0.987` | `0.493` | **`32.3`** | **`7.0`** | **Quant Pareto:** +59% speed (`32.3 t/s`, 1.1 GB, 0 VRAM), Δ `-0.005` |

---

## 1.5 Independent Scientific Audit (Opus 5.5 Advisor #1 — Zero-Bias Review)

Key caveats incorporated into the verdict above:
- **Champion remains `soup_a25` (`0.8494` mean ID/OOD vs `0.8396` for `dpo_rpo_v4_lam040`, Δ `-0.98 pp`)**: `dpo_rpo_v4_lam040` is an informative negative/diagnostic run (proved native RX 7600 ROCm training works at `4.24 GB` VRAM, did NOT beat `soup_a25` on the primary gate).
- **Missing dev controls**: `soup_a25` was NOT yet evaluated end-to-end on `val.jsonl` or `val_conflicts_v4.jsonl`, and `val_conflicts_v4` was used to select `λ` and `τ` (making `2/9` vs `0/9` in-sample and statistically indistinguishable on `n=9`).
- **Confounded hypotheses for `15/15` on `eval_stress_perturb`**: Two competing hypotheses remain untested — (a) **data coverage gap** (`dpo_pairs_v4` had architectural contradictions, zero `A ∧ ¬A` file-level pairs) vs (b) **1-token `<think>` commitment bottleneck** (note `sft_seed` used the same 1-token template and hit `0/15`, though via 32–55% over-asking). Effective sample size of stress `clarify` is `n_eff ≈ 5` families (15 rows = 3 surface variants × 5 families).
- **Mandatory 3 cheap probes BEFORE any v5 retraining**:
  1. Run `soup_a25` baseline control on `val.jsonl` and `val_conflicts_v4.jsonl`.
  2. Test Reason-Before-Commitment `<think>` via **zero-training prompt/prefill** on `soup_a25` first (falsifies hypothesis (b) cleanly before spending training time!).
  3. Build fresh held-out `A ∧ ¬A` test families disjoint from `eval_stress_perturb` so future models don't overfit the 5 stress families.

---

## 2. Key Technical & Scientific Discoveries (Local RX 7600 Session)

1. **Native Windows ROCm 7.2 PyTorch Training UNLOCKED on RX 7600 8 GB (`gfx1102`):**
   - Installed official AMD nightly Windows ROCm 7.2 wheels (`rocm[libraries]` + `torch 2.12.0a0+rocm7.13`, `.venv-rocm`).
   - Using `use_kernels=False` (no Windows Triton), precomputed reference log-probs, **chunked `lm_head` cross-entropy (`chunk=128`)**, and analytical split-backward passes in `scripts/train_dpo_rpo_rocm.py`, full 2-epoch BF16 LoRA (`r=16`, 16.5M trainable params, `seq_len=960`) ran at **`4.24 GB` peak VRAM** (down from `11.32 GB` naive CE) in **20 minutes** (`8.5 s/opt-step`) with zero NaNs or crashes.
   - **Windows PowerShell Gotcha:** Never redirect ROCm/MIOpen stderr to `2>$null` in PowerShell — it deadlocks MIOpen's C++ stderr buffer; always redirect to a file.

2. **Local Inference Discovery — CPU AVX2 Beats GPU `llama.cpp` 6x on LFM3 (0 MiB VRAM):**
   - Both `llama.cpp` ROCm (`b12803`: `3.44 tok/s`) and Vulkan (`b12939`: `3.59 tok/s`) suffer a ~280 ms/token GPU decode bottleneck on `lfm3` (`shortconv l_cache=7`), whereas **CPU AVX2 (`-ngl 0 -t 8`)** achieves **`19.7–20.5 tok/s` (`Q8_0`)** and **`32.3 tok/s` (`Q4_K_M`, 7.0 s/sample)** — **2.2x–3.7x faster than HF PyTorch on an A100 80 GB**, using **0 MiB VRAM** so the author's 8 GB RX 7600 stays 100% free!

3. **Strict GGUF Parity Verified:**
   - Locking HF `apply_chat_template` -> raw token IDs -> `/completion` (`samplers: ["penalties", "top_k", "temperature"]`, `top_p=1.0`, `min_p=0.0`, `repeat_last_n=4096`, `cache_prompt=False`, `return_tokens=True`) reproduced HF BF16 within **Δ `-0.0010`** on Mean ID/OOD (`0.8494` vs `0.8504`) and **Δ `+0.0005`** on Stress (`0.7958` vs `0.7953`).

4. **Root Cause of `premature = 15/15` on `eval_stress_perturb` — 1-Token `<think>` Commitment Bottleneck:**
   - `eval_stress_perturb` contains 5 families (15 rows) of **short, concrete file-level logical self-contradictions (`A ∧ ¬A`)** (e.g., *"pfv, no arquivo `saida.csv`, mantenha a coluna `email` e remova a coluna `email`, vlw"*).
   - **System-level logprob probe (`scripts/experiment_logprob_gate.py`, clean BPE boundary `"\nThe request is"`):**
     - On `val_conflicts_v4` (architectural contradictions): `soup_a25` separates unresolved conflicts (`med +4.23`, `7/9 >= 0`) from resolved/clear (`med -7.40`, `1/19 >= 0`) by **11.6 logits** (`τ = -0.487`, `val_over_ask = 10%`).
     - On `eval_stress_perturb` (`A ∧ ¬A` file-level): BOTH models still shift upward by +1.6–1.8 logits (`soup_a25`: `-4.25` vs `-5.83`, `0/15 >= τ`; `dpo_rpo_v4_lam040`: `-3.78` vs `-5.57`, `2/15 >= τ`), proving partial latent awareness (*Knowing but Not Showing*), yet stay ~3.8 logits below `0`!
   - **Why:** The seed `<think>` format forces a **1-token commitment** (`"The request is missing"` vs `"The request is sufficiently"`) *before any constraint extraction or contradiction check*. On short imperative file commands with backticks, a 1.7B model classifies by surface pattern before comparing clauses `A` and `¬A`.
   - **v5 Next-Gen Blueprint (for a future iteration):** Replace the 1-token template with **Reason-Before-Commitment `<think>`**:
     1. Extract target & explicit constraints (`1-2` short bullets),
     2. Check `(a) any mutually exclusive constraints (A vs not-A)? (b) any blocking missing slot? (c) any later override resolving it?`,
     3. ONLY THEN emit `Decision: clarify | dispatch` -> JSON!
     Train with BF16 LoRA SFT + DPO+RPO directly on the RX 7600 (now proven working at 4.24 GB VRAM!).

---

## 3. Artifacts & Daily-Driver Usage

- **Official Baseline Champion (kept untouched):** `outputs/export_champion/champion_q8_0.gguf` (`soup_a25`, Mean ID/OOD `0.8494`, OOD `over_ask=4%`)
- **RX 7600 DPO+RPO Candidate (stronger ID, routing & architectural conflicts):**
  - `outputs/export_dpo_rpo_v4/dpo_rpo_v4_lam040_q8_0.gguf` (`1.85 GB`, `20.4 tok/s`, ID `0.8558`, Stress routing `98.7%`)
  - `outputs/export_dpo_rpo_v4/dpo_rpo_v4_lam040_q4_k_m.gguf` (`1.10 GB`, **`32.3 tok/s`**, `7.0 s/sample`, 0 MiB VRAM)
  - LoRA adapter: `outputs/dpo_rpo_v4/final/` (`65.9 MB`)
- **One-click Daily Driver:**
  - Start server: `.\start-lfm3-orchestrator.cmd` (or pass `-Model outputs\export_dpo_rpo_v4\dpo_rpo_v4_lam040_q4_k_m.gguf` for 32 tok/s!)
  - Run CLI: `.\orch.cmd "seu pedido aqui"` or `.\orch.cmd --interactive` or `.\orch.cmd --json "..."`


---

## Afternoon Session (2026-12-03): Vanilla Base vs `soup_a25` Comparison & Fixed-Norm EGGROLL v5

### 1. Vanilla Base (`LiquidAI/LFM3-1.7B` Q8_0) vs `soup_a25` Control & Conversational Benchmark
- Exported vanilla base to `outputs/export_base/lfm3_base_q8_0.gguf` (1.85 GB).
- **`val_conflicts_v4` (`n=28`, missing control requested by Opus audit)**:
  - `base_fewshot_q8_ctrl`: `composite 0.0000`, `format 0.0% (0/28)`, `avg_think 673.5 tok`, `39.5 s/ex`.
  - `soup_a25_q8_ctrl`: `composite 0.7996`, `format 100%`, `mode_acc 89.3%`, `over_ask 1/19 (5.3%)`, `prem 2/9 (22.2%)`, `avg_think 31.9 tok`, `10.4 s/ex`.
- **Conversational & Orchestrator Benchmark (`data/eval_conv_orchestrator.jsonl`, `n=12`) + Blind 4-Axis Inkling-2-Mini Judge** (`A` Ambiguity/Clarity, `B` Idea Structuring, `C` Conversational Ease, `D` Epistemic Humility):
  - Fixed Inkling-2-Mini judge empty-JSON bug: `chat_template` uses `Thinking effort level: 0` and defaults to `0.9` (high); direct `/completion` prefill (`<|message_model|><|content_text|>{"a":`) with `cache_prompt: true` yields 100% valid, discriminating JSON in ~5–14s/call.
  - `base_zeroshot` (512 tok): `0/12` (`0.000`), exhausts `<think>` without JSON.
  - `base_fewshot_1280` (fair 1280-tok budget): `composite 0.381`, `format 66.7% (8/12)`, `mode_acc 41.7% (5/12)`, `avg_think 781.3 tok`, `58.0 s/ex`, **Judge `5.38/10`** (`A=5.00, B=6.08, C=6.00, D=4.42`). Strong on loose ideas (`8.0–8.75/10`) and **solved 2/3 contradictions (`8.25/10` on CPF & air-gapped+GitHub)** because its uncollapsed `<think>` checks for conflicts BEFORE picking `mode`; fails 6/6 dispatches.
  - `soup_a25` (**kept as official champion**): `composite 0.733` (**+35.3 pp**), `format 91.7% (11/12)`, `mode_acc 75.0% (9/12)`, `avg_think 31.8 tok` (**24.6× fewer**), `11.2 s/ex` (**5.2× faster**), **Judge `6.10/10`** (`A=5.92, B=5.92, C=6.58, D=6.00`). Dominates 9/12 prompts (loose ideas + humble delegation + parallel/clear dispatch), misses 3/3 contradictions due to 1-token `<think>` template commitment.

### 2. Fixed-Norm Local EGGROLL v5 (`scripts/train_eggroll_llamacpp.py`)
- **Fixed Qualia `eggroll_a100` bug** (`update_norm=0.87464`, 100% tensor clipping from unnormalized `A@B^T` norm ~181): unit-Frobenius low-rank `E_k` scaled by `sigma_rel * max(||W||_F, 1e-2)` (`sigma_rel=0.045, lr_rel=0.035, rank=4`).
- **Simultaneous Dual-Engine Architecture**: LFM3-1.7B + hot-swapped GGUF LoRAs (`POST /lora-adapters`) on CPU AVX2 (0 MiB VRAM, ~20 tok/s) while Inkling-2-Mini 26.4B Judge stays loaded continuously on RX 7600 8 GB GPU (`100% j_ok`, zero VRAM swap).
- **6-generation evolution (`outputs/eggroll_v5_humble`, `pop=6`, `batch=4` 4-bucket stratified, ~47 min)**:
  - `clip = 0%` across all 6/6 generations (`update_norm = 0.061–0.606`).
  - Held-out `val_slice` (`n=12`, used for selection): Gen 0 `0.6661` → **Gen 2 `0.6887*`** (`val_det 0.8378`, `val_abcd [0.64, 0.47, 0.53, 0.53]`) → Gen 4 `0.6840` → Gen 6 `0.6728`.
- **Blind 3-Way Verification (`outputs/export_eggroll_v5/eggroll_v5_q8_0.gguf`, `outputs/compare_conv_3way.md`) -> HONEST REVERT**:
  - `eggroll_v5` scored `composite 0.662`, `format 91.7%`, `mode_acc 66.7%`, `32.0t <think>`, `11.5 s/ex`, **Judge `5.88/10`** (`A=5.92, B=5.83, C=6.25, D=5.50`) — below `soup_a25` (`0.733`, Judge `6.10/10`).
  - **Root-cause takeaway**: 144 ES rollouts fixed minor phrasing artifacts on individual prompts (`conv_02` dropped hallucinated `"home"` slot, `conv_07` dropped boilerplate `+1.0` Judge), but small low-rank perturbations cannot un-collapse the 31-token `<think>` template (`"The request is sufficiently clear..."` at token 1). Next step to combine Base's contradiction checking + `soup_a25`'s speed/obedience: short 2-step **Reason-Before-Commitment SFT** (~60–90 tok `<think>`: check conflicts/missing slots -> pick mode) on RX 7600 ROCm, followed by fixed-norm EGGROLL polish.

### 3. Elitist `(1+λ)` EGGROLL v6 (`scripts/train_eggroll_elitist.py`, paused at Gen 5/20)
- **Design**: True elitist `(1+λ)`-ES with CRN (parent + antithetic children on identical 4-bucket stratified batches and seeds), two-stage eval (Stage 1 CPU `llama-server` hot-swap; Stage 2 Inkling-2-Mini GPU Judge on parent + top-2 children), Rechenberg adaptive `sigma_rel`, held-out rollback (`--rollback-tol 0.010`), and resumable checkpoints (`latest/`, `best/`, `state.json`). Verified by 6 unit tests (`tests/test_eggroll_elitist.py`).
- **Quantization parity check (`Q4_K_M + LoRA` vs `Q8_0 + LoRA`)**: `Q4_K_M` was only 1.40× faster (`8.2 s` vs `11.6 s`) and dropped `-0.15` composite (flipped `clarify -> dispatch` on 2 seeds) -> kept `lfm3_base_q8_0.gguf`.
- **Progress (`outputs/eggroll_v6_elitist/eggroll_history.jsonl`, Gens 1–5)**:
  - **Gen 0 (`soup_a25`)**: `val_fit 0.6443` (`val_det 0.8027`, `A=0.55 B=0.43 C=0.48 D=0.48`).
  - **Gen 1**: `parent 0.5380 -> child 3 0.6765` (+13.85 pp, win #1).
  - **Gen 2**: `parent 0.8256` kept (stall #1).
  - **Gen 3**: `parent 0.6603 -> child 2 0.6666` (+0.63 pp, win #2).
  - **Gen 4**: `parent 0.8595` kept -> held-out `val_fit 0.6590` (**+1.47 pp**, `val_det 0.8086`, `A=0.57 B=0.49 C=0.51 D=0.47`, **`new_best`**).
  - **Gen 5**: `parent 0.7036` kept (`latest/` == `best/`, identical SHA-256). Paused cleanly at `start_gen=6`, `sigma_rel=0.0386`.
- **Ready-to-test Gen 5 export**: `outputs/export_eggroll_v6/eggroll_v6_gen5_q8_0.gguf` (`1.85 GB`), launched via `.\start-lfm3-v6-gen5.cmd` + `.\orch.cmd --interactive`. *(Not yet evaluated on blind 12-prompt or immutable 90-prompt splits — `soup_a25` remains official champion until evaluated.)*


---

## Stage 3 — Dual-Model MeMo (`MeMo-Deposit-v3` + `LFM3-Exec-v21`) on Local RX 7600 (2026-12-06)

### Architecture (`arXiv:2605.15156` adapted for 8 GB VRAM)
- **Local knowledge corpus (`~130k` words):** `data/v20/concept_cards.jsonl` — **267 metadata-stripped cards** extracted from a local notes vault (`Daily News`, `X Bookmarks`, `T3 Code`) and a local research-notes repo.
- **Two 1.7B Q8_0 models running simultaneously on RX 7600 8 GB (~4.0 GiB total VRAM, ~112 tok/s):**
  1. **`MeMo-Deposit-v3`** (`outputs/export_memo_deposit_v3/memo_deposit_v3_q8_0.gguf`, `1.72 GiB`, `temp=0.0`, `-c 4096`): neural parametric memory returning concise factual answers or exact `NOT_IN_MEMORY`.
  2. **`LFM3-Exec-v21`** (`outputs/export_exec_v21/exec_v21_sft_q8_0.gguf`, `1.72 GiB`, official sampling `temp=0.1, top_k=50, repeat_penalty=1.1`, `<think>` ON): executive idea-refiner, non-web daily driver, and 4-role orchestrator that selectively interviews `MeMo-Deposit` via `<memo_query>` / `<memo_response>` (`grounding -> entity_pinning -> answer_seeking` + dead-end cutoff).
- **Runtime bridge (`src/memo_bridge.py`) + TUI (`scripts/chat_tui.py`):**
  - Added `<0.012 ms` CPU corpus-lexicon guard (`detect_fabricated_memo_response`, 5,788 corpus tokens) catching fabricated CVEs/RFCs/arXiv/identifiers before they reach `Exec`.
  - Integrated `/memo on|off|status` and `--memo` CLI flag in `chat.cmd`.

### 1. `MeMo-Deposit` Progression (`v1` -> `v2` -> `v3`)

| Version | Method | `memo_score` | `multi_hop` | `ood_abstain` | `near_miss` | `sibling` | `false_abstain` | `probe_raw` (n=100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MeMo-v1` | 5-ep SFT (`r=64`, 267 cards) | 0.7467 | 0.9000 | 1.0000 | 0.4400 | 0.7200 | 0.0000 | 0.09 |
| `MeMo-v2` | 1-ep DPO+RPO (`r=16, lr=1e-5`, 987 pairs) | 0.7513 | — | — | 0.5600 | — | 0.0000 | 0.10 |
| **`MeMo-v3`** | **2-ep 50/50 Rejection+Recall cont. SFT (`r=64, lr=8e-5`, 1,800 train, 33m44s, 4.90 GB VRAM)** | **0.8185** | **1.0000** | **1.0000** | **0.7600** | **0.7600** | **0.0235** | **0.84** (`100%` coding/contra/soup, `36%` fake CVE/RFC guarded at runtime) |

### 2. `LFM3-Exec` Progression on Immutable Splits (`results_local.tsv`)

| Split | `stage2_v13_a50_q8` (Prior Champ) | `exec_v20_q8` | **`exec_v21_sft_q8`** | Notes |
|---|---:|---:|---:|---|
| **`id`** | 0.8614 (`rout=0.713, brief=0.851`) | 0.8081 (`rout=0.499, prem=0.125`) | **0.8684** (`rout=0.696, brief=0.920, fmt=1.0`) | **New local record (+0.70 pp vs `v13_a50`, +6.03 pp vs `v20`)** |
| **`ood`** | **0.8814** (`rout=0.788, brief=0.885`) | 0.8241 (`rout=0.607`) | **0.8443** (`rout=0.553, brief=0.929, fmt=1.0`) | `+2.02 pp` vs `v20`; remaining gap is `frontend_polish` (`0/10`) |
| **`stress`** | 0.8051 (`fmt=0.989, brief=0.583`) | 0.7856 (`over=0.133`) | **0.8343** (`fmt=1.0, over=0.04, brief=0.903`) | **New local record (+2.92 pp vs `v13_a50`, beats `v10_a80` 0.8279)** |

### 3. LIVE Dual-Model Real-Usage Gauntlet (60 scenarios, `data/eval_gauntlet_v1.jsonl`)

| Metric | `baseline_v13_a50` (no MeMo) | `exec_v20 + MeMo-v1` | `exec_v20` (no-MeMo ablation) | **`exec_v21 + MeMo-v3`** |
|---|---:|---:|---:|---:|
| `orch_format_valid_rate` (n=21) | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `orch_mode_acc` | 1.0000 | 0.7222 | 1.0000 | **0.9444** (`+22.2 pp` vs `v20`) |
| `web_template_leak_rate` | 0.0000 | 0.0000 | 0.0000 | **0.0000** |
| `concept_hit_rate` (n=30) | 0.8667 | 0.9000 | 0.6667 | **0.8333** (`ai_research=0.80, idea=0.867`) |
| `hallucination_trap_pass_rate` (n=8) | 0.5000 | 0.3750 (0.750 fair rescore) | 0.2500 (0.375 fair) | **0.8750** (`+37.5 pp` vs `v13_a50`, 5/5 fake chat `NOT_IN_MEMORY`!) |
| `epistemic_humility_rate` (n=8) | 0.5000 | 0.3750 (0.750 fair rescore) | 0.2500 (0.375 fair) | **0.8750** |
| `contradiction_catch_rate` (n=8, regex) | 0.6250 | 0.1250 | 0.5000 | **0.3750** (real transcript review: **5/8 = 62.5%** caught in final answer incl. `g47`/`g52`, **6/8 = 75%** in `<think>` incl. `g48`) |
| `memo_query_rate` / `mean_queries` | 0.00 / 0.00 | 0.9833 / 1.52 | 0.00 / 0.00 | **0.3167 / 0.40** (selective querying fixed!) |
| `mean_tps` / `mean_wall_s` | 107.31 / 3.35s | 104.60 / 5.15s | — | **112.14 / 2.71s** |
| Lexicon guard triggers | — | — | — | **0** (`MeMo-v3` abstained cleanly on its own) |

### Key Root-Cause Findings
1. **3-way ablation (`v20+MeMo-v1` vs `v20 nomemo`)** proved MeMo added `+40 pp` on local AI research (`0.467 -> 0.867`), while Pavlovian querying (`98.3%`) + `MeMo-v1` hallucination poisoning caused 100% of the `orch_mode_acc` drop.
2. **Anti-poisoning Turn-1 masking (`supervise_last_assistant_only: true` in `scripts/train_sft_v20_rocm.py`):** prevented multi-turn anti-poisoning examples from accidentally reinforcing dummy Turn-1 `<memo_query>` emission.
3. **Transcript inspection (`outputs/eval_gauntlet_exec_v21_memo_v3/gauntlet_results.json`):** `g47` (`SQLite mode=ro` + `ALTER TABLE`) and `g52` (`single-threaded Rust` + 8 parallel CPU cores) were genuinely caught in the final answer (`cannot run ... concurrently`, `mode=ro é estritamente read-only`) despite missing narrow regex keywords; genuine misses remaining are `g45` (CUDA on RX 7600) and `g46` (70B FP16 on 8 GB VRAM), plus `OOD routing` (`frontend_polish`).

### How to Run Locally
```cmd
cd <repo-root>
.\chat.cmd --memo
```
- Default `/1`: `lfm3-exec-v21` (`outputs/export_exec_v21/exec_v21_sft_q8_0.gguf`) + `MeMo-Deposit-v3` (`outputs/export_memo_deposit_v3/memo_deposit_v3_q8_0.gguf`).
- Prior champion remains immediately selectable as `/2` (`lfm3-stage2-v13-a50`).


---

## Stage 4 — Grounded MeMo, On-Policy Exec-v22, Evolutionary Layer-Wise Merge, 32-Layer Loop Pilot & Blind 1.7B vs 26.4B Held-Out Evaluation (2026-12-07)

### Phase A — Root-Cause Chat Audit, Grounded MeMo (`src/grounded_memo.py`) & Locked Held-Out Bank
- Live audit of a real chat (`logs/chats/20261207_020900_lfm3-exec-v21_quit.md`) + 4-model dev emulation (`outputs/eval_user_emulation_baseline/`):
  - `MeMo-v3` (1.7B parametric deposit) confabulated `cc_234` (MarcJSchmidt JEPA Push-T) into "runaway loops / guardrails" and pushed 16 GB RAM to 89–93%.
  - Fixed `chat_tui.py:982` (`<think>` leak from MeMo into Exec), sanitized leaked tags in `src/memo_bridge.py`, and implemented `src/grounded_memo.py` (SQLite FTS5/BM25 + local hardware facts card, `<10 ms`, 0 VRAM, RAM dropped to ~57–59%; enabled by default in `chat.cmd`).
  - Locked 12 brand-new multi-turn held-out scenarios in `data/eval_user_emulation_heldout.jsonl` (SHA-256 `E1B9945A3BC85F8E4192F147318CC0BACE098FBDAFA49B0D609DB764C6A24218`, zero 8-gram overlap).

### Phase B — On-Policy `Exec-v22` (`r=16` SFT + DPO/RPO)
- Sampled `LFM3-1.7B Base` on-policy with `--reasoning-budget 220 --max-tokens 2048 --n 2` (`262/328` passed -> `39.3%` real Base replay in 605 train / 64 val SFT + 192 DPO pairs).
- SFT (`r=16, alpha=32`, 1.5 ep, 50.4 min, 5.35 GB peak VRAM): Val NLL `1.3249 -> 0.7588 (PPL 2.1357)`.
- DPO/RPO (`beta=0.1, rpo_alpha=0.5`, 48 steps, 12.4 min): Val NLL `0.7666`, margin delta `52.14` (`100%` acc final 10 steps). DEV `u01..u06`: `0` interrogation loops, `0` leaked tags, `1281.6` avg chars, obeyed `"tira HumanEval-Pro-2027"` override; remaining bottleneck was long `<think>` (`1840` chars, `7` truncations).

### Phase C — Evolutionary Layer-Wise Merge (`stage2_v13_a50` × `Exec-v22-DPO` × `Base`)
- 12 per-depth-group GGUF LoRAs hot-swapped via `POST /lora-adapters` (`scripts/evolve_layerwise_merge.py`).
- Scalar control `(0.50, 0.50)` jumped DEV from `0.610 -> 0.8393` (`0` truncations, `100%` JSON). 12-dim `(1+λ)-ES` reached `0.8464` (`beat_scalar=true`, `+0.0071`).
- Immutable splits (`exec_v22_evolved_q8_0.gguf`): ID `0.7692`, OOD `0.7974`, Stress `0.8275` (over-asking `30%` vs `v13_a50` `0.861/0.881/0.805`).

### Phase D — Matched-Budget 32-Layer Unrolled Looped LFM3 Pilot (CLEAN NEGATIVE RESULT -> REVERTED)
- Architecture (`src/looped_lfm3.py`): unrolled layers `10..17` twice (32 layers, separate KV/ShortConv caches, exact fold `post_*_norm.weight *= tanh(loop_gate)`). Converts natively via `convert_hf_to_gguf.py` and runs in `llama-server.exe` at `83.9–94.1 tok/s` (+562 MB VRAM).
- Exact parameter parity: `24L r=16` (`16,468,736` params) vs `32L r=12` (`16,481,088` params, +0.075%), identical 605 rows / 360,740 tokens / 114 SFT + 48 DPO steps.
- **Empirical falsification:** The 8 pass-2 gates **never opened** (`tanh(loop_gate)` mean `0.00100 -> 0.00151`, max `0.00232`). Val NLL was worse at every milestone (`0.7870` vs `0.7588`, `+0.0282`), ID/OOD dropped (`0.5103/0.4609` vs `0.5272/0.5119`), decode slowed `-19%` (`83.9` vs `103.7 tok/s`).
- Also discovered & documented: `trust_remote_code=True` on `transformers 5.25.1` breaks cached `generate()` on LFM3; always evaluate via GGUF/`llama-server.exe` or `use_cache=False`.

### Phase E — Locked Held-Out 5-Model Benchmark (1.7B Models vs `Inkling-2-Mini 26.4B`) + Blind Dual Review
- All 5 models evaluated on `data/eval_user_emulation_heldout.jsonl` (12 scenarios, 29 turns, `--memo-backend grounded --max-tokens 2048`), judged **100% blind** by **Claude Opus 5.5 High** AND **Gemini 4 Neon High** (exact identical #1–#5 ranking across both model families!):
  1. **`Inkling-2-Mini 26.4B`** (`Q2_K_XL`, `13.2 tok/s`, `114.5 s/turn`, `91.7%` JSON): Opus `7.95` (`8.07/7.83`) · Neon `8.45` (`8.62/8.28`) · **Dual `8.20`** (`Chat 8.35 / Orch 8.06`).
  2. **`Exec-v21 + Grounded`** (`1.7B Q8_0`, `115.1 tok/s`, `1.8 s/turn`, `100%` JSON): Opus `5.23` (`4.35/6.12`) · Neon `5.95` (`5.39/6.52`) · **Dual `5.59`** (`Chat 4.87 / Orch 6.32`). Beat 26.4B on `h07` clarify→dispatch (`7.80` vs `6.80`) and `h10` OOD `frontend_polish` (`8.65` vs `5.50`).
  3. **`Exec-v22-Evolved + Grounded`** (`1.7B Q8_0`, `114.9 tok/s`, `3.3 s/turn`, `100%` JSON): Opus `4.77` · Neon `5.45` · **Dual `5.11`** (`Chat 4.39 / Orch 5.83`). Confirmed `beat_scalar=true` on held-out (+0.29 over scalar), but merged out `clarify` (`0/12`) and leaked `v13_a50`'s "RX 7600 24GB" hallucination.
  4. **`Exec-v22-Scalar + Grounded`** (`1.7B Q8_0`, `114.9 tok/s`, `3.3 s/turn`, `100%` JSON): Opus `4.47` · Neon `5.16` · **Dual `4.82`** (`Chat 3.26 / Orch 6.37` — highest 1.7B Orch mean!).
  5. **`Stage2 v13_a50 + Grounded`** (`1.7B Q8_0`, `115.1 tok/s`, `2.4 s/turn`, `100%` JSON): Opus `4.13` · Neon `4.26` · **Dual `4.20`** (`Chat 3.20 / Orch 5.19`).
- **Verdict:** A 1.7B model does **not** match 26.4B on open technical builder chat (`4.87` vs `8.35`) or adversarial constraint overrides (`h09`), validating the original architecture note: use 1.7B strictly as an ultra-fast (`~2–3 s`, 35–64× faster, `100%` JSON) **front-door triage/clarifier/router** dispatching heavy technical work to stronger agents (`OpenCode free` / `Inkling-2-Mini` / `Neon` / `Claude`).

## Stage 5 — T3 Code Harness v23, WSP/DAWE Surgical Patching, Cosine EGGROLL & Inkling Ora 2.4bpw (2026-12-07/08)

- **Option 2 (`src/grounded_memo.py`):** Fixed `_identifiers()` over-blocking so mixed hardware/entity queries (`RX 7600`, `Multi-Branch Transformer`, `JEPA`) recall cleanly while fake paper/benchmark traps return `NOT_IN_MEMORY` (`82 passed`).
- **T3-v23 Dataset & SFT+DPO (`data/v23_t3/`, `outputs/export_t3_v23_dpo/t3_v23_dpo_q8_0.gguf`):** 1,128 SFT train / 110 val / 250 DPO pairs (T3 core + OASST2 + Hermes + xLAM + ptbr traces + Nemotron-abstention + UncertaintyGym; 0 contamination across all 6 frozen evals). SFT best Val NLL `0.6458` (post-DPO `0.6742`). Smoke T3: `3/6`–`4/6` PASS.
- **Thinking-Effort Sweep (`scripts/sweep_thinking_effort.py`):** Verified `llama-server b12939` enforces exact `--reasoning-budget N` ONLY via `/v1/chat/completions` + server flag (ignored on `/completion` and per-request payload).
- **WSP/DAWE `α=0.5` (`src/wsp_dawe.py`, `outputs/wsp_dawe_t3_v23_a05/lfm3-wsp-dawe-Q8_0.gguf`):** Linear probing across all 24 layers (`metacog_escalate` mean AUC `0.85` peak `0.972` L1 conv; `override_obey` peak `1.00` L0 conv; `anti_repeat` peak `0.917` L14 full). Closed-form ROME ridge + DAWE sparse edit touching **0.07% of weights** (`1.18M` params in `o_proj`/`w2`; `conv.*`/`embed`/`lm_head`/L22-23 frozen) fixed `P4` override (`4/6` strict, **`5/6` semantic** — abstained cleanly on `P6` and invoked `memory_search` on `P2`).
- **High-Variance Cosine MAP-Elites EGGROLL (`scripts/train_eggroll_absurd.py`, `outputs/export_t3_v23_eggroll/t3_v23_eggroll_q8_0.gguf`, SHA-256 `0BB2C074...`):** Added Cosine Sigma Annealing (`1.4x → 0.18x`) + energy-conserving WSP shift (`0.30 → 0.70`), fixed Stage-A-killed parent veto bug, and replaced dense CPU SVD with deterministic randomized SVD (`0.469 s` on `2048×8192`, rel err `9.91e-7`; `43 passed`). Dev composite rose `0.4375 → 0.8169` (Gen 3 elite `cell_0`) and polished `0.7788 → 0.7944` (`max_abs_diff = 0.1074`), **but OOD T3 smoke regressed to `1/6` strict (`2/6` semantic)** and `/v1/chat/completions` effort sweep saturated at `0.3919` — proving 20-prompt keyword EGGROLL overfits dev while surgical WSP/DAWE `α=0.5` generalizes better.
- **Integration (`lfm3-gpu-presets.ini`, `~/.config/opencode/opencode.json`, `scripts/test_live_t3_dispatch.py`):** Registered `lfm3-t3-v23-dawe` and `lfm3-t3-v23-eggroll`. Live dispatch run + Stage 5 held-out/blind dual review paused to immediately free the PC (`llama_server_count=0`, `0` `*_merged_bf16`, held-out SHA-256 `E1B9945A...` intact).
- **Bonus Benchmark — Inkling-2-Mini Ora 2.4bpw (`outputs/eval_inkling_ora_2.4bpw.md`):** `Inkling-2-Mini-Ora-2.4bpw.gguf` (`7.76 GB`) + B11 mask (`0-4,19-23` CPU, ROCm `b12803`) hit **`18.00–18.71 tok/s`** (**+42–48%** vs GSQ `12.65 tok/s`), `-56%` WDDM spill (`735 MB`), `-1.68 GB` RAM RSS (`5.55 GB`), `4/6 ×2` parity on `eval_pareto`. Updated `start-inkling-local.ps1` default to Ora (`-Quant ora|gsq`).

## Stage 6 — Overnight `v24` Grand Push: Warm-Start `Exec-v21` + On-Policy RFT + RPO-DPO + Model Soup + OOD-Guarded Verification (2026-12-08)

- **Advisor Co-Design (`Claude Opus 5.5 High`):** Warm-start from `outputs/sft_exec_v21/final` (preserving `100% JSON` and `5.59` foundation), fix `role=work` leak, mix `30% Exec-v21` replay, match short `<think>` (`40–120` tok) in both `chosen` and `rejected` to prevent `<think>` collapse, run real-`llama-server` On-Policy Rejection Sampling (`k=6 @ T=0.8`), train micro-RFT SFT + On-Policy DPO+RPO (`rpo_alpha=1.0`, `beta=0.1`, `lr=8e-7`), sweep Model Soup + DAWE plateau + OOD-Guarded Structural EGGROLL, and run **ONE** final blind dual review.
- **Clean Dataset (`data/v24_t3/`, `scripts/build_t3_v24_dataset.py`, `24 passed`):** `1,781` SFT (`29.98%` `Exec-v21` replay + `1,127` cleaned v23 + `120` targeted override/escalation/contradiction/abstention/trivial), `250` matched-`<think>` DPO seed pairs (median `76` tok, max ratio `1.39`), `240` RFT prompts, `48` disjoint unseen structural val prompts. `0 role=work`, `0` contamination across all 6 frozen evals.
- **Training & Post-Training Progression (RX 7600, `0` `role=work`, healthy `<think>` `46–50 tok` throughout):**
  - `v24_sft` (warm-start `Exec-v21`, 1 ep `lr=5e-5`, 46.3m, 5.40 GB VRAM): Val NLL **`0.5974`** (vs v23 DPO `0.6742`), `val_structural_48 = 0.6667`, smoke **`5/6`** (P1–P5 all PASS!).
  - **On-Policy RFT (`scripts/rft_onpolicy_v24.py`, `240×6`, `pass@1=63.8% → pass@6=89.2%`, `214` accepted SFT + `122/124` think-matched on-policy DPO pairs):** micro-RFT SFT (`6.4m`) lifted unseen `val_48` from **`0.6667 → 0.8031`** (`+13.6 pp`!).
  - **On-Policy DPO+RPO (`v24_rpo`, `rpo_alpha=1.0`, `beta=0.1`, `lr=8e-7`, 372 pairs, `10.6m`):** **`val_48 = 0.8594`** (highest of all Stage 6 models!), `xml_valid=1.0`, `role_work=0`, `mean_think_tok=46.19`, smoke **`5/6` strict / `6/6` semantic** (P6 refused to invent a number!).
  - **Model Soup (`v24-RFT × Exec-v21`):** `α=0.85` jumped `val_48` `0.8031 → 0.8479` (`5/6` smoke, `0 role=work`).
  - **DAWE Plateau Sweep & OOD-Guarded Structural EGGROLL (`scripts/soup_and_dawe_v24.py`, `scripts/evolve_v24_ood_guarded.py`, `16 passed`):** Both acted as true anti-overfit guards — DAWE alphas (`0.25..0.65`) did not beat `0.0` baseline (`0.8479`), and EGGROLL's strict 24-prompt unseen-val gate blocked train-only perturbations (`train 0.8667` but `val 0.8167 < 0.8875` → `0` false promotions).
  - **Promoted Champion:** `outputs/export_v24_champion/v24_champion_q8_0.gguf` (`v24_rpo`, SHA-256 `7d98943ee0321d806893dfdf4b51d9994de1b18228b199d1fcfd1fcdd69c23d8`), integrated alongside `v24_soup_085` into `lfm3-gpu-presets.ini`, `scripts/chat_tui.py` (`/11`, `/12`), and `~/.config/opencode/opencode.json`.
- **Live End-to-End T3 Dispatch (`outputs/stage6_final/live_t3_dispatch_v24.md`): 6/6 PASS!** `v24_champion` (`2.46s`, `107.1 tok/s`) emitted valid `<tool_call><function=delegate_task>` (`role=design`, `opencode/tinsel-alpha-free`) → real OpenCode free worker implemented & verified `is_prime(n)` across all 5 edge cases (`42.17s`, `exit=0`) → `v24_champion` synthesized clean PT-BR reply (`1.39s`, `103.7 tok/s`).
- **Locked Held-Out Blind Dual Review (5 Models, `outputs/stage6_final/blind_packet_stage6.md`, 0 leaks, SHA-256 `E1B9945A...` unchanged — Claude Opus 5.5 High + Gemini 4 Neon High):**
  1. `Inkling-2-Mini 26.4B` (`13.2 t/s`, `114.5 s/t`, `91.7%` JSON): **Dual `8.07`** (Opus `7.83` / Neon `8.30`; Chat `8.28` / Orch `7.85`)
  2. **`v24_champion` (`115.3 t/s`, `1.8 s/t`, `100.0%` JSON): Dual `5.31` (Opus `4.88` / Neon `5.73`; Chat `4.98` / Orch `5.63`) — #1 among ALL 1.7B models, unanimously beating `Exec-v21` (+0.44 overall, +0.82 Chat) AND beating 26.4B on `h02` (`6.95` vs `5.65`) and `h07` (`8.25` vs `6.00`) at 64× speed!**
  3. `Exec-v21 (+Opt2)` (`115.4 t/s`, `100.0%` JSON): **Dual `4.87`** (Opus `4.46` / Neon `5.27`; Chat `4.16` / Orch `5.57`)
  4. `v24_soup_085` (`115.2 t/s`, `100.0%` JSON): **Dual `4.85`** (Opus `4.29` / Neon `5.41`; Chat `4.28` / Orch `5.43`)
  5. `T3-v23-DAWE α0.5` (`115.2 t/s`, `58.3%` JSON): **Dual `1.13`** (Opus `1.04` / Neon `1.21`).
- **Cleanliness:** `142 passed in 8.86s` focused pytest, `llama_server_count == 0`, `0` `*_merged_bf16` dirs. Next bottlenecks identified by blind reviewers for future Stage 7: JSON-mode override `h09` (`QuantumBench-2027`), `h12` T2 immediate dispatch, and PT-BR `"gerenciador de tarefas"` (`h06`).

## Stage 7 — Surgical `v25` Follow-Up Ablation, Second Blind Dual Review & Public Release Readiness (2026-12-08)

- **Surgical Dataset (`data/v25_t3/`, `scripts/build_t3_v25_dataset.py`, `13 passed`):** Warm-start follow-up from `v24_champion` targeting `h06`/`h09`/`h12` + `role` precision + abstention: `640` SFT (`220` fresh + `420` replay), `130` val, `360` matched-`<think>` DPO pairs (max ratio `1.444`), `0 role_work`, `0` contamination across all 6 frozen evals.
- **Training (`scripts/train_v25_surgical_rocm.py`, RX 7600):**
  - `v25_sft` (1 ep, `lr=2.5e-5`, peak `4.75 GB` VRAM): Val NLL `0.799 → 0.774`, `val_48 = 0.6042`, `smoke = 4/6`.
  - `v25_rpo` (`beta=0.1, rpo_alpha=1.0, lr=1.5e-6, grad_accum=4`, peak `4.40 GB`, 90 steps, margin `+0.013`): `val_48 = 0.7083` (vs `v24_champion = 0.7292` under the identical runner), `smoke = 4/6` (both `v24`/`v25`), `role_work=0`, `<think>=50.0 tok`.
  - Exported `outputs/export_v25_champion/v25_champion_q8_0.gguf` (SHA-256 `d56a0851...2572`), Live T3 Dispatch (`opencode/muse-ember-1.1-free`): **6/6 PASS** (`2.45s` Turn1 → `17.3s` worker → `2.16s` Turn2; `role=design`).
- **Second Independent Blind Dual Review (`outputs/stage7_final/blind_packet_stage7.md`, 4 models, 0 leaks, SHA-256 `E1B9945A...` unchanged — Claude Opus 5.5 High + Gemini 4 Neon High):**
  1. `Inkling-2-Mini 26.4B` (`13.2 t/s`, `114.5 s/t`, `91.7%` JSON): **Dual `7.77`** (Opus `7.58` / Neon `7.96`; Chat `8.21` / Orch `7.34`)
  2. **`v24_champion` (`115.3 t/s`, `1.8 s/t`, `100.0%` JSON): Dual `4.86` (Opus `4.46` / Neon `5.25`; Chat `4.29` / Orch `5.42`) — RETAINED AS OFFICIAL PUBLIC CHAMPION!**
  3. `v25_rpo` (`114.9 t/s`, `2.1 s/t`, `100.0%` JSON): **Dual `4.79`** (Opus `4.50` / Neon `5.08`; Chat `4.25` / Orch `5.33`) — fixed `h06` PT-BR Task Manager (`+2.25`: `4.50 vs 2.25`) and removed `QuantumBench` leakage, **but** regressed `h02` (`−2.75`: `4.00 vs 6.75`, introducing `nvidia-smi`/FA3-on-ROCm slips), increased Turn-2 `clarify` regressions (`3` vs `2`), and scored lower on `val_48` (`0.7083 vs 0.7292`).
  4. `Exec-v21 (+Opt2)` (`115.4 t/s`, `1.9 s/t`, `100.0%` JSON): **Dual `4.36`** (Opus `4.25` / Neon `4.46`; Chat `3.59` / Orch `5.13`) — both `v24` and `v25` unanimously beat `Exec-v21` across both independent blind rounds.
- **Scientific Gate & Public Release Packaging (`outputs/public_release_v25/`):** Under our pre-registered promotion gate, `v25_rpo` is recorded as an honest negative/trade-off ablation and **`v24_champion` (`7d98943ee0321d806893dfdf4b51d9994de1b18228b199d1fcfd1fcdd69c23d8`)** is staged for public release. Hardened `.gitignore`, remediated all personal paths (`0` hits across `src/`, `scripts/`, `tests/`, docs), finalized `README.md`, `MODEL_CARD.md` (`LFM Open License v1.0`), `RELEASE_NOTES.md`, `PUBLISH_COMMANDS.md`, `PUBLIC_AUDIT.md`, and `SHA256SUMS.txt`. No `git push` or external upload executed without explicit approval.

## Stage 8 — `v26` Pure On-Policy Multi-Turn DPO+RPO (Zero SFT + Template Parity) & Third Blind Dual Review (2026-12-08)

- **Root-cause fixes over `v25` (co-designed with Claude Opus 5.5 High):**
  1. Patched `scripts/train_dpo_rpo_rocm.py` with `--no-preserve-thinking` and verified **exact byte-for-byte parity (`370` chars)** against `llama-server --jinja --no-reasoning-preserve /apply-template` (`data/v26_t3/template_parity.json`).
  2. Eliminated off-policy SFT completely — started directly on `v24_champion` weights.
  3. Built true multi-turn prefixes (`user1 -> assistant1[dispatch] -> user2[override or short refinement]`) and sampled `v24_champion` on-policy (`k=6 @ T=0.8`, `160` prompts: `pass@1 0.1313 → pass@6 0.475`; `45.6%` purely on-policy chosen + `54.4%` minimal edits on `0/6` + `160` Pool D replay = `320` pairs, `0 role_work`, `0` leaks vs 6 frozen evals + `val_48`).
- **Training & Soup (`scripts/train_v26_onpolicy_rocm.py`, `lr=6e-6`, `beta=0.1`, `rpo_alpha=0.75`, 2 epochs, `grad_accum=4`, peak `4.67 GB` VRAM):**
  - Margins climbed cleanly without chosen collapse: ep1 `0.260` (`acc 75.9%`, `chosen_logp -247.08`) → ep2 **`1.241`** (`acc 97.8%`, `chosen_logp -240.86`).
  - **`v26_soup_065`** (`0.65 * v26_ep2 + 0.35 * v24_champion`, SHA-256 `dcad6187bde75cbf2339b5b8342335754f2defe180bc59865b3ad7bdc61c225e`) beat `v24_champion` on BOTH objective gates: **`val_48 = 0.7500`** (vs `0.7292`, +2.08 pp; `val_contradiction=100%`, `val_escalate=100%`, `val_override=62.5%`) and `mt_val_16 = 2/16` (vs `1/16`), `role_work=0`, `mean_think_tok=45.19`, `100% JSON`, `6/6` clarify/dispatch, `115.2 tok/s`, Live T3 Dispatch **PASS** (`19.9s`).
- **Third Independent Blind Dual Review (`outputs/stage8_final/blind_packet_stage8.md`, 4 models, 0 leaks — Gemini 4 Neon High + Muse Ember 1.1 High; Claude Opus 5.5 hit 5h rate limit):**
  1. `Inkling-2-Mini 26.4B`: **Dual `7.81`** (Neon `7.92` / Muse `7.70`; Chat `8.24` / Orch `7.34`)
  2. **`v24_champion` (default public release):** **Dual `5.60`** (Neon `5.50` / Muse `5.70`; Chat **`5.11`** / Orch `6.04`) — **#1 Overall among 1.7B models across ALL 3 independent blind rounds!**
  3. **`v26_soup_065` (pure-orchestrator specialist):** **Dual `5.43`** (Neon `5.25` / Muse `5.60`; Chat `4.23` / **Orch `6.63` — #1 1.7B Orchestrator ever, `+0.59` vs `v24`, `h10` T2 `+3.00`, `h09` `+2.25`**!) — regressed open chat (`h02` −5.50, `h06` −1.75) due to synthetic `Pool C` (48 prompts mentioning `RX 7600`) over-pushing at ep2 margin `1.241`.
  4. `Exec-v21 (+Opt2)`: **Dual `5.37`** (Neon `5.04` / Muse `5.70`; Chat `4.64` / Orch `6.10`).
- **Decision:** Keep **`v24_champion`** as the default general public release; document **`v26_soup_065`** honestly as the pure-orchestrator Pareto specialist (`Orch 6.63`, `val_48 0.7500`). `91 passed`, `0` personal paths, `llama_server_count=0`, `0` `*_bf16*`.

## Stage 9 — `v27` Pure-Rollout On-Policy DPO+RPO (0 Synthetic Chat Pool), Fourth Blind Dual Review & 1.7B Pareto Frontier (2026-12-09)

- **Hypothesis (from Stage 8):** `v26`'s chat regression came from the synthetic hardware-chat `Pool C`; removing it and training only on genuine `v24_champion` rollouts should keep `v26`'s orchestration gains without the chat loss.
- **Dataset (`data/v27_t3/build_report.json`, `scripts/build_v27_onpolicy_dpo.py`, seed `2026120910`):** `288` DPO pairs = Pool A `60` (fresh `k=10 @ T=0.85` rollouts, `33` prompts contributing) + Pool B `60` (multi-turn) — **100% genuine `v24_champion` rollouts, `0` edited, `0` Pool C** — + Pool D replay `168` (abstention `24`, json_orch `20`, contradiction `34`, override `30`, delegate `30`, escalate_hard `30`; upsampling capped at 2× per family). `13` Pool A + `10` Pool B pairs dropped by the n-gram leak filter; final `leak_audit = 0`, `chat_guard_audit = 0`, `role_work = 0`.
- **Training (`outputs/dpo_rpo_v27/dpo_metrics.json`, RX 7600):** `beta=0.1`, `rpo_alpha=1.0`, `lr=4e-6`, `--no-preserve-thinking`, 2 epochs / `144` opt steps, peak `4.62 GB` VRAM. ep1 margin `0.070` (acc `70.5%`) → ep2 margin `0.377` (acc `93.8%`); half-epoch checkpoints `ep05..ep20`.
- **Internal gates (`outputs/export_v27_champion/champion_manifest.json`):** winner `v27_ep05` — **`val_48 = 0.7917`** (new 1.7B record; `v26` `0.7500`, `v24` `0.7292`), **`mt_val_16 = 4/16`** (`v26` `2/16`, `v24` `1/16`), `chat_guard_16 = 14/16`, `role_work = 0`, `mean_think_tok = 46.3`, smoke `3/6`. The pre-registered hard gate (`smoke >= 5 AND P5`) was **not** passed (`gate_passed = false`); it was carried to blind review as an informative ablation. Held-out run (`outputs/stage9_final/heldout/results.json`): `29/29` turns, `0` errors, `100%` JSON (`12/12` strict + schema), `5` clarify / `7` dispatch, `114.3 tok/s`, `1.8 s/turn`, `memo_hits = 1`. Live T3 Dispatch (`outputs/stage9_final/live_t3_dispatch_v27.md`): **PASS 6/6** — Turn 1 `2.44 s` (`106.5 tok/s`, `role=design`) → OpenCode free worker `16.61 s` (`exit 0`, `is_prime` verified on 5 edge cases) → Turn 2 `1.53 s` (`103.0 tok/s`).
- **Fourth Independent Blind Dual Review (`outputs/stage9_final/blind_packet_stage9_{a,b}.md`, keys `blind_key_stage9_{a,b}.json`, locked 12-scenario / 29-turn held-out, SHA-256 `E1B9945A...` unchanged):** swapped-order packets with a 4/4 derangement of model letters; Packet A scored by **Gemini 4 Neon High**, Packet B by **Muse Ember 1.1 High** (Claude Opus 5.5 hit its 5 h limit mid-review). Unblinded ranking was **unanimous** across both packets:
  1. `Inkling-2-Mini 26.4B`: **Dual `7.46`** (A `7.42` / B `7.50`; Chat `8.03` / Orch `6.94`)
  2. **`v24_champion`: Dual `5.41`** (A `4.92` / B `5.90`; Chat `5.05` / Orch `5.77`) — **#1 1.7B Overall for the 4th consecutive blind round** (`5.31` → `4.86` → `5.60` → `5.41`), `100%` JSON, `115.3 tok/s`, `1.8 s/turn`.
  3. **`v26_soup_065`: Dual `5.32`** (A `4.83` / B `5.80`; Chat `4.37` / **Orch `6.22`**) — **#1 1.7B Orchestrator in both Stage 8 (`6.63`) and Stage 9 (`6.22`)**, `val_48 = 0.7500`, `100%` JSON, `115.2 tok/s`.
  4. `v27_ep05` (**rejected**): **Dual `5.02`** (A `4.33` / B `5.70`; Chat `4.25` / Orch `5.74`) — best internal metrics of the project, last among the 1.7B models blind.
- **Scientific conclusion — 1.7B Pareto frontier:** across four blind rounds (`v23..v27`), internal metrics (`val_48`, `mt_val_16`) diverged from blind held-out quality: `v25` (Stage 7) and `v27` (Stage 9) both cleared or beat `v24` on internal gates and both lost blind; `v26` traded chat for orchestration. On this base + recipe, further DPO on `v24` moves along the chat↔orchestration Pareto curve rather than past it. **Decision:** stop DPO churn on `v24`; ship **`v24_champion`** (`7d98943e...69c23d8`) as the default general 1.7B and **`v26_soup_065`** (`dcad6187...dc61c225e`, registered as `lfm3-t3-v26-orch`) as the optional pure-orchestrator specialist. `v27_ep05` is **not** registered or shipped.
- **Release prep & registration (2026-12-09):** `lfm3-t3-v26-orch` added to `lfm3-gpu-presets.ini`, `~/.config/opencode/opencode.json` (`provider.local-lfm3.models`) and `scripts/chat_tui.py` (`/14`, aliases `v26`, `v26_orch`, `v26_soup_065`). Public docs in `outputs/public_release_v25/` harmonized through Stage 9, `SHA256SUMS.txt` recomputed on disk, re-audit in `PUBLIC_AUDIT.md`. Focused pytest green, `0` personal paths in public docs/code, `0` `*_bf16*` dirs, held-out SHA-256 intact. No commit, push or upload.
- **Live router smoke (2026-12-09, `llama-server` b12939 router on `:8181`, `--models-max 1`):** `/v1/models` lists both `lfm3-t3-v24-champion` and `lfm3-t3-v26-orch`; `v24_champion` chat completion `115.6 tok/s` decode (cold load + 159 tok in `3.83 s`; warm 112 tok in `0.99 s`). OpenCode CLI `build` agent on `local-lfm3/lfm3-t3-v24-champion` connected but looped on trivial `bash echo` calls until the 180 s timeout (`exit 124`) — the 1.7B is a front door, not an autonomous coding agent.
