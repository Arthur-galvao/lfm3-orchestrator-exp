"""Compare cached and uncached generation on the same model and prompt."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import MODEL_ID, OFFICIAL_SAMPLING


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    ).eval()
    messages = [{"role": "user", "content": "What is C. elegans?"}]
    cases = [("cached", messages, True), ("uncached", messages, False)]
    for name, messages, use_cache in cases:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        torch.manual_seed(42)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=32, use_cache=use_cache,
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                                    **OFFICIAL_SAMPLING)
        tokens = result[0][inputs['input_ids'].shape[-1]:]
        print(f"{name}: {tokenizer.decode(tokens, skip_special_tokens=False)!r}", flush=True)


if __name__ == "__main__":
    main()
