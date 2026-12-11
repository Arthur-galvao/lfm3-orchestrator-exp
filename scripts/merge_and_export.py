"""Merge winning LoRA adapter into BF16 LFM3-1.7B weights and print llama.cpp GGUF commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "merged_bf16")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model {args.model_id} + adapter {args.adapter}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(args.adapter))
    merged = model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Merged BF16 model saved to {args.output_dir}")
    print("\nNext step (local RX 7600 8GB via llama.cpp b11960+):")
    print(f"  python convert_hf_to_gguf.py {args.output_dir} --outfile lfm3-orch-f16.gguf --outtype f16")
    print("  llama-quantize lfm3-orch-f16.gguf lfm3-orch-Q8_0.gguf Q8_0")
    print("  llama-quantize lfm3-orch-f16.gguf lfm3-orch-Q4_K_M.gguf Q4_K_M")


if __name__ == "__main__":
    main()
