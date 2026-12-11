cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export HF_HOME=/tmp/hf_cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=/opt/userenv/.venv/bin/python
REV=1da06bec6a819da10b54c67e5c90972b46d81871
M=$HF_HOME/hub/models--LiquidAI--LFM3-1.7B/snapshots/$REV
mkdir -p /tmp/qstub logs
cat > /tmp/qstub/qualia.py << 'PY'
class _T:
    async def write(self, *a, **k):
        return {'table_id': 'local-stub'}
def table(*a, **k):
    return _T()
PY
export PYTHONPATH=/tmp/qstub:$PWD
stress() {
  $PY scripts/evaluate_stress_l4.py --run-id "$1" --model-id "$M" --adapter "$2" --max-new-tokens 768 --seed 42 &&
  $PY scripts/stress_to_tsv.py "outputs/stress_$1.scores.jsonl" "$3" "$1" "$2"
}
