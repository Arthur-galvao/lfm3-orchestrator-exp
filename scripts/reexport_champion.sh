#!/usr/bin/env bash
# usage: bash scripts/reexport_champion.sh <adapter_dir>
set -uo pipefail
cd "$(dirname "$0")/.."; source scripts/qenv.sh
A=${1:?adapter}; X=$PWD/outputs/export_champion; W=/tmp/reexport; rm -rf $W; mkdir -p "$X" $W
$PY scripts/merge_and_export.py --model-id "$M" --adapter "$A" --output-dir $W/merged || exit 1
[ -d /tmp/llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp || exit 1
PYTHONPATH=/tmp/llama.cpp/gguf-py $PY /tmp/llama.cpp/convert_hf_to_gguf.py $W/merged --outtype q8_0 --outfile $W/q8.gguf || exit 1
cp $W/q8.gguf "$X/q8.part" && mv "$X/q8.part" "$X/champion_q8_0.gguf" || exit 1
echo "$A" > outputs/CHAMPION.txt; echo "$A $(date -u +%FT%TZ)" > "$X/SOURCE.txt"; echo REEXPORT_OK
