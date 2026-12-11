"""Compare the captured GRPO batch with and without explicit position IDs."""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MODEL = "/tmp/hf_cache/hub/models--LiquidAI--LFM3-1.7B/snapshots/1da06bec6a819da10b54c67e5c90972b46d81871"
BATCH = "/tmp/lfm3-grpo-step10-input.pt"
ADAPTER = "outputs/grpo_seed_20261202/checkpoint-9"


async def main():
    table = qualia.table('lfm3-a100-position-diagnostic-20261202', title='A100 position IDs diagnostic')
    env = dict(os.environ, HF_HOME='/tmp/hf_cache', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1')
    for mode in tqdm(['mask', 'drop_pos'], desc='Position diagnostic'):
        args = [sys.executable, 'scripts/diagnose_a100_step.py', MODEL, '4', '2', '685', ADAPTER, 'train', BATCH, mode]
        result = subprocess.run(args, cwd=ROOT, env=env, timeout=300, check=False)
        row = {'mode': mode, 'returncode': int(result.returncode), 'input': 'checkpoint-9 next batch', 'batch_size': 4}
        receipt = await table.write([row], row_ids=[mode])
        print(f"Diagnostic mode={mode}, returncode={result.returncode}, table={receipt['table_id']}", flush=True)
    print(await table.read(), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
