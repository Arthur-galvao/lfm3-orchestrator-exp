"""Compare explicit and implicit position IDs on checkpoint-9 LoRA gradients."""
import asyncio
import json
from pathlib import Path

import qualia
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = '/tmp/hf_cache/hub/models--LiquidAI--LFM3-1.7B/snapshots/1da06bec6a819da10b54c67e5c90972b46d81871'


def main():
    with (ROOT / 'data/train_seed.jsonl').open() as handle:
        row = json.loads(next(handle))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(row['messages'] + [{'role': 'assistant', 'content': row['target']}], tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    inputs = tokenizer(full, add_special_tokens=False, return_tensors='pt').to('cuda')
    assert inputs['input_ids'][0, :len(prompt_ids)].tolist() == prompt_ids
    labels = inputs['input_ids'].clone()
    labels[:, :len(prompt_ids)] = -100
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(ROOT / 'outputs/grpo_seed_20261202/checkpoint-9'), is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    gradients = []
    losses = []
    for use_explicit in (False, False, True):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        kwargs = {}
        if use_explicit:
            kwargs['position_ids'] = torch.arange(inputs['input_ids'].shape[1], device='cuda').unsqueeze(0)
        loss = model(**inputs, labels=labels, use_cache=False, **kwargs).loss
        loss.backward()
        losses.append(float(loss.detach().cpu()))
        gradients.append({name: parameter.grad.detach().cpu().float().clone()
                          for name, parameter in model.named_parameters()
                          if parameter.requires_grad and parameter.grad is not None})
        print('explicit', use_explicit, 'loss', losses[-1], 'gradient tensors', len(gradients[-1]), flush=True)
    assert gradients[0].keys() == gradients[1].keys() == gradients[2].keys() and gradients[0]
    grad_norm = sum(float((value.double() ** 2).sum()) for value in gradients[0].values()) ** 0.5
    records = []
    for name, index in [('implicit_repeat', 1), ('explicit_vs_implicit', 2)]:
        max_diff = max(float((gradients[0][key] - gradients[index][key]).abs().max()) for key in gradients[0])
        diff_norm = sum(float(((gradients[0][key] - gradients[index][key]).double() ** 2).sum()) for key in gradients[0]) ** 0.5
        records.append({'case': name, 'seq_len': int(inputs['input_ids'].shape[1]),
                        'loss_implicit': losses[0], 'loss_explicit': losses[index], 'gradient_tensors': len(gradients[0]),
                        'grad_l2': grad_norm, 'grad_max_abs_diff': max_diff,
                        'exact_gradients': all(torch.equal(gradients[0][key], gradients[index][key]) for key in gradients[0]),
                        'grad_diff_l2': diff_norm, 'grad_diff_relative_l2': diff_norm / grad_norm})
    receipt = asyncio.run(qualia.table('lfm3-position-gradient-control-20261202', title='Position ID gradient repeatability on L4').write(records, row_ids=[record['case'] for record in records]))
    print('Position gradient results', records, 'table', receipt['table_id'], flush=True)


if __name__ == '__main__':
    main()
