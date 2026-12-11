#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/qenv.sh"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
[ -f "$M/config.json" ] || $PY -c "from huggingface_hub import snapshot_download as d; d('LiquidAI/LFM3-1.7B', revision='$REV')"
SEED=outputs/sft_seed_20261202/final
V2=outputs/sft_v2_partial/final
ev() {
  for s in id ood; do
    A=(scripts/evaluate_sft_v2_a100.py --model-id "$M" --adapter "$2" --run-id "$1" --splits $s)
    $PY "${A[@]}" || $PY "${A[@]}" --resume || say FAIL_eval_$1_$s
  done
}
st() {
  $PY scripts/a100_hook.py scripts/evaluate_stress_l4.py --run-id "$1" --model-id "$M" --adapter "$2" &&
  $PY scripts/stress_to_tsv.py "outputs/stress_$1.scores.jsonl" results.tsv "$1" "$2" || say FAIL_stress_$1
}
say STAGE1_SOUP
for a in 25 50 75; do $PY scripts/make_lora_soup.py $SEED $V2 0.$a outputs/soup_a$a || say SOUP_SKIP_$a; done
for a in 25 50 75; do
  if [ -f outputs/soup_a$a/adapter_model.safetensors ]; then ev soup_a$a outputs/soup_a$a > logs/eval_soup_a$a.log 2>&1 & sleep 60; fi
done
wait
say STAGE2_GRPO
BEST=$($PY scripts/pick_best.py); say GRPO_INIT=$BEST
timeout 12600 $PY scripts/train_grpo_v2_partial.py --model-id "$M" --sft-adapter "$BEST" --train-file data/train_grpo.jsonl --checkpoint-dir /tmp/grpo_ck --adapter-dir outputs/grpo_a100 --run-name grpo_a100_20261202 --max-steps 300 --save-steps 20 || say GRPO_STOPPED
G=outputs/grpo_a100/final
if [ ! -f $G/adapter_model.safetensors ]; then
  ck=$(ls -d outputs/grpo_a100/checkpoint-* | sort -V | tail -n1 || true)
  [ -n "$ck" ] && cp -rT "$ck" $G && say GRPO_PARTIAL=$ck || say NO_GRPO_ADAPTER
fi
if [ -f $G/adapter_model.safetensors ]; then
  ev grpo_a100 $G > logs/eval_grpo.log 2>&1 &
  st grpo_a100 $G > logs/stress_grpo.log 2>&1 &
  wait
fi
say STAGE3_EGGROLL
BEST=$($PY scripts/pick_best.py); say EGG_INIT=$BEST
E=outputs/eggroll_a100
timeout 5400 $PY scripts/train_eggroll_a100.py --model-id "$M" --init-adapter "$BEST" --output-dir $E --checkpoint-dir $E/ck --fitness-mode deterministic --judge-url "" --run-name eggroll_a100_20261202 --generations 40 --pop-size 16 --val-every 3 || say EGGROLL_STOPPED
g=$(ls -d $E/best_gen_* | sort | tail -n1 || true)
if [ -n "$g" ] && [[ $g != *best_gen_000 ]]; then
  cp -rT "$g" $E/best
  ev eggroll_a100 $E/best > logs/eval_egg.log 2>&1 &
  st eggroll_a100 $E/best > logs/stress_egg.log 2>&1 &
  wait
else
  say EGG_NO_VAL_IMPROVEMENT
fi
say STAGE4_EXPORT
CH=$($PY scripts/pick_best.py); echo "$CH" > outputs/CHAMPION.txt; say CHAMPION=$CH
if $PY scripts/merge_and_export.py --model-id "$M" --adapter "$CH" --output-dir /tmp/champion_merged; then
  ( cd /tmp && { [ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp; } &&
    export PYTHONPATH=/tmp/llama.cpp/gguf-py &&
    timeout 600 $PY llama.cpp/convert_hf_to_gguf.py champion_merged --outtype q8_0 --outfile champion_q8_0.gguf &&
    timeout 600 $PY llama.cpp/convert_hf_to_gguf.py champion_merged --outtype f16 --outfile champion_f16.gguf &&
    cmake -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF &&
    timeout 900 cmake --build llama.cpp/build --target llama-quantize -j 8 &&
    llama.cpp/build/bin/llama-quantize champion_f16.gguf champion_q4_k_m.gguf Q4_K_M ) || say GGUF_FAIL
  used=$(du -s -BG . | cut -f1 | tr -d G)
  if [ -f /tmp/champion_q4_k_m.gguf ] && [ "$used" -lt 8 ]; then
    cp /tmp/champion_q4_k_m.gguf outputs/champion_q4_k_m.gguf
  else
    say Q4_NOT_COPIED_workspace_used=${used}G
  fi
else
  say MERGE_FAIL
fi
echo DONE_A100_FINAL
