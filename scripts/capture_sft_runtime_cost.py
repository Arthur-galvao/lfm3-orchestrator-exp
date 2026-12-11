"""Estimate GPU-only training cost from the trainer's logged elapsed time."""
import asyncio
import re
from decimal import Decimal
from pathlib import Path

import qualia

LOG = Path('.bg-logs/bg-2ab317fd-0b77-5464-9be4-244ee3f8c567.log')


async def main():
    text = LOG.read_text()
    matches = re.findall(r"'train_runtime':\s*'([0-9.]+)'", text)
    if len(matches) != 1 or 'SFT completed: step=186' not in text:
        raise ValueError('Expected one completed training runtime')
    seconds = Decimal(matches[0])
    hourly = Decimal('2.84')
    cost = seconds * hourly / Decimal(3600)
    record = {'run': 'sft_v2_partial_630_b1', 'hardware': 'A100 80GB', 'seconds': float(seconds),
              'hourly_usd': float(hourly), 'cost_usd': float(cost), 'scope': 'trainer runtime only; excludes setup and evaluation'}
    table = qualia.table('lfm3-gpu-run-cost-20261202', title='Training GPU runtime cost estimates')
    receipt = await table.write([record], row_ids=[record['run']])
    print(f'Training cost: {record}; table={receipt["table_id"]}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
