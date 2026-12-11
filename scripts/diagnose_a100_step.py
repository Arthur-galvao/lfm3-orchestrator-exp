"""Isolate an A100 LFM3 generation and backward pass with a real training prompt."""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


class MemoryProbe(StoppingCriteria):
    def __init__(self, input_length):
        self.input_length = input_length

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.input_length
        if n % 16 == 0:
            print(f"DIAGNOSTIC generated={n} gpu_allocated_GiB={torch.cuda.memory_allocated() / 2**30:.2f} gpu_reserved_GiB={torch.cuda.memory_reserved() / 2**30:.2f}", flush=True)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

MODEL = sys.argv[1]
ROOT = Path(__file__).resolve().parents[1]
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
row = json.loads((ROOT / "data/train_grpo.jsonl").read_text().splitlines()[0])
text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 1
max_new_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 2
pad_length = int(sys.argv[4]) if len(sys.argv) > 4 else None
tokenizer.padding_side = "left"
encoded = tokenizer([text] * batch_size, return_tensors="pt", padding="max_length" if pad_length else True,
                    max_length=pad_length).to("cuda")
if len(sys.argv) > 7:
    encoded = {k: v.to('cuda') for k, v in torch.load(sys.argv[7], weights_only=True).items()}
    if len(sys.argv) > 8 and sys.argv[8] in ('mask', 'drop_pos'):
        encoded['attention_mask'] = torch.ones_like(encoded['input_ids'])
    if len(sys.argv) > 8 and sys.argv[8] == 'drop_pos':
        encoded.pop('position_ids', None)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model.config.use_cache = False
adapter = Path(sys.argv[5]) if len(sys.argv) > 5 else ROOT / "outputs/sft_seed_20261202/final"
model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
if (adapter / 'ref').is_dir():
    model.load_adapter(str(adapter / 'ref'), 'ref', is_trainable=False)
print(f"DIAGNOSTIC input tokens={encoded['input_ids'].shape[1]}", flush=True)
if len(sys.argv) > 8 and sys.argv[8] in ('score', 'score_fused', 'score_ref'):
    model.train()
    if sys.argv[8] == 'score_ref':
        model.set_adapter('ref')
    fused = sys.argv[8] in ('score_fused', 'score_ref')
    if fused:
        from trl.trainer.utils import add_fused_lm_head
        add_fused_lm_head(model.get_base_model(), temperature=0.7, outputs=('log_probs', 'entropy'))
    print(f'DIAGNOSTIC scoring forward starting, fused={fused}', flush=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        scoring_output = model(**encoded, use_cache=False, fused_lm_head=True) if fused else model(**encoded, use_cache=False)
    scoring_output.loss.backward()
    torch.cuda.synchronize()
    print(f'DIAGNOSTIC scoring passed, loss={scoring_output.loss.item()}', flush=True)
    sys.exit(0)
print("DIAGNOSTIC generate starting", flush=True)
if len(sys.argv) > 6 and sys.argv[6] == 'train':
    model.train()
    model.gradient_checkpointing_enable()
else:
    model.eval()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    if len(sys.argv) > 7:
        out = model(**encoded, use_cache=False, logits_to_keep=1)
        generated = out.logits
    else:
        generated = model.generate(**encoded, max_new_tokens=max_new_tokens, use_cache=False, do_sample=False,
                                   stopping_criteria=StoppingCriteriaList([MemoryProbe(encoded['input_ids'].shape[1])]))
torch.cuda.synchronize()
print(f"DIAGNOSTIC generate passed, output shape={tuple(generated.shape)}", flush=True)
print("DIAGNOSTIC backward starting", flush=True)
model.train()
model.gradient_checkpointing_enable()
loss = model(**encoded, labels=encoded["input_ids"], use_cache=False).loss
loss.backward()
torch.cuda.synchronize()
print(f"DIAGNOSTIC backward passed, loss={loss.item()}", flush=True)
