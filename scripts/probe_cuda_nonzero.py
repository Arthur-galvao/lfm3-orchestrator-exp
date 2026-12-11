"""Diagnose nonzero on actual captured label masks with bounded subprocesses."""
import asyncio
import subprocess
import sys
import time

import qualia
from tqdm import tqdm


async def main():
    table = qualia.table('lfm3-a100-nonzero-20261202', title='CUDA nonzero diagnostic')
    source = "import torch,sys; d=torch.load('/tmp/lfm3-grpo-scoring-input.pt',weights_only=True); x=(d['labels'].reshape(-1)[:int(sys.argv[2])]!=-100).to(sys.argv[1]); print('before nonzero',flush=True); y=x.nonzero(); print('count',len(y),flush=True)"
    for device, length in tqdm([('cpu', 901), ('cuda', 3), ('cuda', 128), ('cuda', 901)], desc='CUDA nonzero probes'):
        start = time.monotonic()
        try:
            run = subprocess.run([sys.executable, '-c', source, device, str(length)], timeout=20, check=False)
            code = int(run.returncode)
        except subprocess.TimeoutExpired:
            code = -124
        row = {'device': device, 'length': length, 'returncode': code, 'elapsed_seconds': float(time.monotonic()-start)}
        receipt = await table.write([row], row_ids=[f'{device}:{length}'])
        print(f"probe {device}:{length} returncode={code} table={receipt['table_id']}", flush=True)
    print(await table.read(), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
