#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/qenv.sh
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
T=scripts/bonus_tools.py
V3=outputs/sft_v3_balanced/final
ev() { $PY scripts/evaluate_sft_v2_a100.py --model-id "$M" --adapter "$2" --run-id "$1" --splits "$3" > logs/bonus_eval_$1_$3.log 2>&1 || say FAIL_eval_$1_$3; }
st() { { $PY scripts/a100_hook.py scripts/evaluate_stress_l4.py --run-id "$1" --model-id "$M" --adapter "$2" && $PY scripts/stress_to_tsv.py outputs/stress_$1.scores.jsonl results.tsv "$1" "$2"; } > logs/bonus_stress_$1.log 2>&1 || say FAIL_stress_$1; }
[ -f "$M/config.json" ] || $PY -c "from huggingface_hub import snapshot_download as d; d('LiquidAI/LFM3-1.7B', revision='$REV')"
say STAGE_A_TRAIN
for a in 35 60; do $PY scripts/make_lora_soup.py outputs/sft_seed_20261202/final outputs/sft_v2_partial/final 0.$a outputs/soup_a$a && { st soup_a$a outputs/soup_a$a & sleep 40; }; done
say WAIT_L4_V3; for i in $(seq 75); do [ -f logs/v3_train.done ] || [ -f logs/v3_train.fail ] && break; sleep 60; done
if [ -f logs/v3_train.done ]; then
say STAGE_B_SOUP_AND_EVAL
$PY $T soup
ev sft_v3_balanced $V3 id & sleep 40
ev sft_v3_balanced $V3 ood & sleep 40
st sft_v3_balanced $V3 & sleep 40
for n in soup3_a soup3_b soup3_c; do st $n outputs/$n & sleep 40; done
else say NO_V3_SKIP_SOUP3; fi
wait
say STAGE_B2_TOP_SOUPS
TOP=$($PY $T top2); say TOP=$TOP
for n in $TOP; do for s in id ood; do ev $n outputs/$n $s & sleep 40; done; done
wait
say STAGE_D_EXPORT
CH=$($PY $T champion) && echo "$CH" > outputs/CHAMPION.txt
CH=$(cat outputs/CHAMPION.txt); say CHAMPION=$CH
X=$PWD/outputs/export_champion; mkdir -p "$X"; df -h . | tail -n1
gguf() { timeout 600 $PY llama.cpp/convert_hf_to_gguf.py champion_merged --outtype $1 --outfile champion_$1.gguf; }
getcmake() { command -v cmake && return 0; curl -sL https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz | tar xz && export PATH=/tmp/cmake-3.31.6-linux-x86_64/bin:$PATH; }
q4() { getcmake && cmake -S llama.cpp -B llama.cpp/build -DLLAMA_CURL=OFF && timeout 900 cmake --build llama.cpp/build --target llama-quantize -j 8 && llama.cpp/build/bin/llama-quantize champion_f16.gguf champion_q4_k_m.gguf Q4_K_M; }
if $PY scripts/merge_and_export.py --model-id "$M" --adapter "$CH" --output-dir /tmp/champion_merged; then
( cd /tmp && { [ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp; } &&
  export PYTHONPATH=/tmp/llama.cpp/gguf-py &&
  gguf q8_0 && cp champion_q8_0.gguf "$X/" && echo Q8_SAVED &&
  gguf f16 && q4 && cp champion_q4_k_m.gguf "$X/" && echo Q4_SAVED ) || say GGUF_FAIL
else say MERGE_FAIL; fi
ls -la "$X"
say DONE_A100_BONUS
