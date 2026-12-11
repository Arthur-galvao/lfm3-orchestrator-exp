"""Check selected SFT weights and reload them on the GPU."""
import asyncio
import json
import math
import sys
from pathlib import Path

import qualia
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_eggroll_a100 import safe_positions
from scripts.train_sft import build_tokenized_dataset


async def main():
    model_id, adapter_dir, state_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    state = json.loads(state_path.read_text())
    selected = Path(state['best_model_checkpoint'])
    trained = load_file(str(adapter_dir / 'adapter_model.safetensors'))
    best = load_file(str(selected / 'adapter_model.safetensors'))
    exact = trained.keys() == best.keys() and all(torch.equal(trained[k], best[k]) for k in trained)
    b_tensors = [v for key, v in trained.items() if 'lora_B' in key]
    trained_nonzero = bool(b_tensors) and any(torch.count_nonzero(v).item() > 0 for v in b_tensors)
    all_finite = all(bool(torch.isfinite(v).all()) for v in trained.values())
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
    row = json.loads((ROOT / 'data/val.jsonl').read_text().splitlines()[0])
    sample = build_tokenized_dataset([row], tokenizer, max_len=2048)[0]
    tensors = {key: torch.tensor([value], device=model.device) for key, value in sample.items()}
    with torch.inference_mode():
        loss = float(model(**tensors, use_cache=False).loss.item())
        generated = model.generate(input_ids=tensors['input_ids'], attention_mask=tensors['attention_mask'],
                                   max_new_tokens=4, use_cache=False, do_sample=False,
                                   pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    checks = {'matches_selected_checkpoint': exact, 'lora_b_nonzero': trained_nonzero,
              'weights_finite': all_finite, 'reload_loss_finite': math.isfinite(loss),
              'generation_appends_tokens': generated.shape[1] > tensors['input_ids'].shape[1]}
    records = [{'check': name, 'passed': bool(value)} for name, value in checks.items()]
    table_name = sys.argv[4] if len(sys.argv) > 4 else 'lfm3-sft-v2-pilot-checks-20261202'
    table = qualia.table(table_name, title='SFT checkpoint checks')
    receipt = await table.write(records, row_ids=list(checks))
    print(f'SFT checkpoint checks: {checks}; loss={loss:.6f}; table={receipt["table_id"]}', flush=True)
    if not all(checks.values()):
        raise RuntimeError('SFT checkpoint check failed')


if __name__ == '__main__':
    asyncio.run(main())
