"""Persist only the best LoRA adapter, excluding optimizer and RNG state."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

state_path = Path(sys.argv[1])
destination_root = Path(sys.argv[2])
state = json.loads(state_path.read_text())
source = Path(state['best_model_checkpoint'])
if not source.name.startswith('checkpoint-'):
    raise ValueError('Unexpected selected checkpoint')
destination = destination_root / f'best-{source.name}'
staging = destination_root / f'.staging-{source.name}'
if destination.exists() or staging.exists():
    raise FileExistsError(f'Existing destination: {destination} or {staging}')
staging.mkdir(parents=True)
for name in ('adapter_model.safetensors', 'adapter_config.json'):
    shutil.copy2(source / name, staging / name)
    if hashlib.sha256((source / name).read_bytes()).digest() != hashlib.sha256((staging / name).read_bytes()).digest():
        raise RuntimeError(f'Copy verification failed for {name}')
(staging / 'selection.json').write_text(json.dumps({'best_metric': state['best_metric'], 'source': str(source),
                                                    'selection': 'validation loss'}, indent=2) + '\n')
staging.rename(destination)
print(f'Durable validation-selected adapter: {destination}', flush=True)
