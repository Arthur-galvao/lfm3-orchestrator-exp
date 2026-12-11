"""Exercise the real EGGROLL generation path on one training row."""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_eggroll import generate_batch
from scripts.train_eggroll_a100 import safe_positions

model_id = sys.argv[1]
row = json.loads((ROOT / 'data/train_grpo.jsonl').read_text().splitlines()[0])
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
base.config.use_cache = False
model = PeftModel.from_pretrained(base, str(ROOT / 'outputs/sft_seed_20261202/final'), is_trainable=True)
model.eval()
model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
print('EGGROLL generation smoke starting', flush=True)
outputs = generate_batch(model, tokenizer, [row], max_new_tokens=4)
print(f'EGGROLL generation smoke passed: outputs={len(outputs)}, characters={len(outputs[0])}', flush=True)
