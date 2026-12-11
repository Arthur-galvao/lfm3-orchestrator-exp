#!/usr/bin/env bash
set -euo pipefail

# Bulletproof overnight L4 runner for LFM3-1.7B Orchestrator Experiment
# Teacher & X/Y/Z Judge: thinkingmachines/Inkling-2-Mini (ISTA-DASLab GSQ-RCO Q2_K_XL via llama-server)
# Methods compared on immutable ID + OOD evals:
#   1) Baseline Few-Shot
#   2) SFT LoRA BF16 (seed only)
#   3) SFT LoRA BF16 (Inkling-2-Mini expanded)
#   4) GRPO RL (backprop, deterministic reward)
#   5) EGGROLL (backprop-free low-rank evolution + Inkling-2-Mini X/Y/Z Hybrid Judge)
#
# Usage:
#   bash scripts/run_overnight.sh            # foreground
#   nohup bash scripts/run_overnight.sh > logs/overnight.log 2>&1 &

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p logs outputs data

export HF_HOME="/tmp/hf_cache"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

INKLING_REPO="${INKLING_REPO:-ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF}"
INKLING_FILE="${INKLING_FILE:-Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf}"
INKLING_DIR="/tmp/inkling"
INKLING_GGUF="${INKLING_DIR}/${INKLING_FILE}"
LLAMA_DIR="/tmp/llama-cpp"
LLAMA_SERVER="${LLAMA_DIR}/build/bin/llama-server"
INKLING_PORT="8081"
INKLING_URL="http://127.0.0.1:${INKLING_PORT}/v1"
INKLING_PID=""

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
}

stop_inkling_server() {
  if [[ -n "${INKLING_PID}" ]] && kill -0 "${INKLING_PID}" 2>/dev/null; then
    log "Stopping Inkling-2-Mini llama-server (PID ${INKLING_PID}) to free VRAM..."
    kill "${INKLING_PID}" || true
    wait "${INKLING_PID}" 2>/dev/null || true
  fi
  INKLING_PID=""
}
trap stop_inkling_server EXIT

has_run() {
  local run_id="$1"
  local split="$2"
  [[ -f results.tsv ]] && grep -qE $'\t'"${run_id}"$'\t'"${split}"$'\t' results.tsv
}

setup_inkling_server() {
  mkdir -p "${INKLING_DIR}"
  if [[ ! -f "${INKLING_GGUF}" ]]; then
    log "Downloading ${INKLING_REPO}/${INKLING_FILE} into /tmp (keeps workspace <10 GB)..."
    python3 - <<PY
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id="${INKLING_REPO}", filename="${INKLING_FILE}", local_dir="${INKLING_DIR}")
print("Downloaded Inkling GGUF to:", p)
PY
  fi

  if [[ ! -x "${LLAMA_SERVER}" ]]; then
    log "Building llama-server with CUDA (sm_89 for L4) in /tmp/llama-cpp..."
    if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
      git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
    fi
    cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="89;80;75" \
      -DLLAMA_CURL=OFF \
      -DBUILD_SHARED_LIBS=OFF
    cmake --build "${LLAMA_DIR}/build" --target llama-server -j"$(nproc)"
  fi
}

start_inkling_server() {
  local ctx="${1:-8192}"
  stop_inkling_server
  setup_inkling_server
  log "Starting Inkling-2-Mini llama-server on port ${INKLING_PORT} (ctx=${ctx})..."
  "${LLAMA_SERVER}" \
    -m "${INKLING_GGUF}" \
    -ngl 99 \
    -c "${ctx}" \
    -np 1 \
    -fa on \
    -ctk q4_0 \
    -ctv q4_0 \
    --jinja \
    --no-reasoning-preserve \
    --temp 1.0 \
    --host 127.0.0.1 \
    --port "${INKLING_PORT}" \
    > logs/inkling_server.log 2>&1 &
  INKLING_PID=$!

  for i in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${INKLING_PORT}/health" >/dev/null 2>&1; then
      log "Inkling-2-Mini llama-server ready (PID ${INKLING_PID})."
      return 0
    fi
    if ! kill -0 "${INKLING_PID}" 2>/dev/null; then
      log "ERROR: llama-server exited early! Last 20 lines of logs/inkling_server.log:"
      tail -n 20 logs/inkling_server.log || true
      return 1
    fi
    sleep 2
  done
  log "ERROR: llama-server timed out waiting for /health"
  return 1
}

log "=== STAGE 0: Environment & GPU check ==="
nvidia-smi || true
df -h . /tmp || true
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print('CUDA GPU:', torch.cuda.get_device_name(0))"

if ! python3 -c "import transformers, peft, trl, datasets, accelerate, huggingface_hub" 2>/dev/null; then
  log "Installing Python dependencies..."
  pip install -q --upgrade -r requirements.txt
fi

log "Verifying seed dataset splits..."
python3 scripts/build_seed_dataset.py --verify

log "=== STAGE 0b: Fast 5-sample smoke test (verifies LFM3-1.7B loads & parses) ==="
if ! has_run "smoke_base" "id"; then
  python3 scripts/evaluate.py --run-id smoke_base --few-shot --splits id --max-samples 5
fi

log "=== STAGE 1: Open-weights dataset expansion via Inkling-2-Mini (26.4B MoE, Apache-2.0) ==="
if [[ ! -f data/train_expanded.jsonl ]]; then
  if start_inkling_server 8192; then
    python3 scripts/expand_dataset_openweights.py \
      --input data/train_seed.jsonl \
      --output data/train_expanded.jsonl \
      --teacher-url "${INKLING_URL}" \
      --multiplier 3
    stop_inkling_server
  else
    log "WARN: Inkling llama-server unavailable; falling back to Qwen3.5-4B HF teacher..."
    python3 scripts/expand_dataset_openweights.py \
      --input data/train_seed.jsonl \
      --output data/train_expanded.jsonl \
      --teacher-url "" \
      --model Qwen/Qwen3.5-4B \
      --multiplier 3
    rm -rf /tmp/hf_cache/hub/models--Qwen--Qwen3.5-4B || true
  fi
else
  log "data/train_expanded.jsonl already exists, skipping Stage 1."
fi

# Build expanded GRPO/EGGROLL prompt file from train_expanded.jsonl
python3 - <<'PY'
import json
from pathlib import Path
src = Path("data/train_expanded.jsonl")
dst = Path("data/train_grpo_expanded.jsonl")
if src.exists() and not dst.exists():
    rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["id"],
                "family_id": r["family_id"],
                "archetype": r["archetype"],
                "lang": r["lang"],
                "roster_name": r.get("roster_name", "id"),
                "messages": r["messages"],
                "gold": r["gold"],
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} prompts to {dst}")
PY

log "=== STAGE 2: Baseline 0 — Untuned LFM3-1.7B + Few-Shot (ID + OOD) ==="
if ! has_run "base_fewshot" "ood"; then
  python3 scripts/evaluate.py --run-id base_fewshot --few-shot --splits id ood
fi

log "=== STAGE 3: Run A1 — SFT LoRA BF16 on seed-only (360) ==="
if [[ ! -d outputs/sft_seed/final ]]; then
  python3 scripts/train_sft.py \
    --train-file data/train_seed.jsonl \
    --val-file data/val.jsonl \
    --output-dir outputs/sft_seed \
    --epochs 3 --lr 2e-4 --lora-r 16
  rm -rf outputs/sft_seed/checkpoint-* || true
fi
if ! has_run "sft_seed_r16" "ood"; then
  python3 scripts/evaluate.py --run-id sft_seed_r16 --adapter outputs/sft_seed/final --splits id ood
fi

log "=== STAGE 4: Run A2 — SFT LoRA BF16 on Inkling-expanded (~1.4k) ==="
if [[ ! -d outputs/sft_expanded/final ]]; then
  python3 scripts/train_sft.py \
    --train-file data/train_expanded.jsonl \
    --val-file data/val.jsonl \
    --output-dir outputs/sft_expanded \
    --epochs 3 --lr 2e-4 --lora-r 16
  rm -rf outputs/sft_expanded/checkpoint-* || true
fi
if ! has_run "sft_expanded_r16" "ood"; then
  python3 scripts/evaluate.py --run-id sft_expanded_r16 --adapter outputs/sft_expanded/final --splits id ood
fi

log "=== STAGE 5: Run B1 — GRPO RL (300 steps, G=4) from SFT expanded ==="
if [[ ! -d outputs/grpo_300/final ]]; then
  python3 scripts/train_grpo.py \
    --sft-adapter outputs/sft_expanded/final \
    --train-file data/train_grpo_expanded.jsonl \
    --output-dir outputs/grpo_300 \
    --max-steps 300 --num-generations 4 --lr 1e-5 --beta 0.04
  rm -rf outputs/grpo_300/checkpoint-* || true
fi
if ! has_run "sft_grpo_300" "ood"; then
  python3 scripts/evaluate.py --run-id sft_grpo_300 --adapter outputs/grpo_300/final --splits id ood
fi

log "=== STAGE 6: Run C1 — EGGROLL Low-Rank Evolution + Inkling-2-Mini X/Y/Z Judge ==="
if [[ ! -d outputs/eggroll_judge_xyz/final ]]; then
  JUDGE_ARG=""
  if start_inkling_server 4096; then
    JUDGE_ARG="${INKLING_URL}"
  else
    log "WARN: Inkling judge server unavailable; running EGGROLL with deterministic fitness only."
  fi
  python3 scripts/train_eggroll.py \
    --init-adapter outputs/sft_expanded/final \
    --train-file data/train_grpo_expanded.jsonl \
    --val-file data/val.jsonl \
    --output-dir outputs/eggroll_judge_xyz \
    --judge-url "${JUDGE_ARG}" \
    --generations 60 \
    --pop-size 12 \
    --batch-prompts 4 \
    --rank 4 \
    --sigma 0.015 \
    --lr 0.04 \
    --val-every 15
  stop_inkling_server
fi

# Evaluate best EGGROLL checkpoint if saved, else final
EGGROLL_EVAL_ADAPTER="outputs/eggroll_judge_xyz/final"
if [[ -d outputs/eggroll_judge_xyz/best ]]; then
  EGGROLL_EVAL_ADAPTER="outputs/eggroll_judge_xyz/best"
fi
if ! has_run "sft_eggroll_xyz" "ood"; then
  python3 scripts/evaluate.py --run-id sft_eggroll_xyz --adapter "${EGGROLL_EVAL_ADAPTER}" --splits id ood
fi

log "=== ALL OVERNIGHT STAGES COMPLETE! ==="
cat results.tsv
