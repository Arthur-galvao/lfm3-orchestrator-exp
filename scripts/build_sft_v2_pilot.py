"""Select a balanced real-data smoke sample from the frozen partial snapshot."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (ROOT / 'data/train_v2_partial_snapshot.jsonl').read_text().splitlines() if line.strip()]
base = [row for row in rows if 'source_id' not in row]
expanded = [row for row in rows if 'source_id' in row]
rng = random.Random(42)
pilot = []
for language in ('pt', 'en'):
    for mode in ('clarify', 'dispatch'):
        pool = [row for row in base if row['lang'] == language and row['gold']['expected_mode'] == mode]
        pilot.extend(rng.sample(pool, 4))
    pool = [row for row in expanded if row['lang'] == language]
    pilot.extend(rng.sample(pool, 8))
rng.shuffle(pilot)
path = Path('/tmp/train_v2_partial_pilot.jsonl')
with path.open('x', encoding='utf-8') as handle:
    for row in pilot:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
print(f'Pilot rows={len(pilot)}, seed=16, expanded=16, file={path}', flush=True)
