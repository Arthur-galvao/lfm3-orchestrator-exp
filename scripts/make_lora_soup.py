import json, shutil, sys
from pathlib import Path
from safetensors.torch import load_file, save_file
a, b, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[4])
al = float(sys.argv[3])
ca, cb = (json.loads((p / 'adapter_config.json').read_text()) for p in (a, b))
wa, wb = (load_file(p / 'adapter_model.safetensors') for p in (a, b))
same = all(ca.get(f) == cb.get(f) for f in ('r', 'lora_alpha', 'use_rslora', 'use_dora'))
same = same and set(ca['target_modules']) == set(cb['target_modules'])
if not (same and wa.keys() == wb.keys() and all(wa[k].shape == wb[k].shape for k in wa)):
    sys.exit('SOUP_SKIP incompatible adapters')
shutil.copytree(a, out, dirs_exist_ok=True)
mix = {k: (al * wa[k].float() + (1 - al) * wb[k].float()).to(wa[k].dtype) for k in wa}
save_file(mix, out / 'adapter_model.safetensors', metadata={'format': 'pt'})
print('SOUP_OK', out, al, len(mix))
