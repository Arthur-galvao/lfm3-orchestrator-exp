"""Merge base + soup_a25 + lambda * dpo_lora and export Q8_0 (and optionally Q4_K_M) GGUF."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-adapter", type=Path, default=ROOT / "outputs/soup_a25")
    parser.add_argument("--delta-adapter", type=Path, default=ROOT / "outputs/dpo_rpo_v4/final")
    parser.add_argument("--lam", type=float, required=True, help="Scaling factor for delta adapter")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--also-q4", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Merging {MODEL_ID} + {args.base_adapter} + {args.lam} * {args.delta_adapter}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True, use_kernels=False
    )
    model = PeftModel.from_pretrained(model, str(args.base_adapter)).merge_and_unload()

    delta_model = PeftModel.from_pretrained(model, str(args.delta_adapter))
    # Scale every lora_B tensor by lam (linearly equivalent to scaling ΔW = B @ A by lam)
    n_scaled = 0
    with torch.no_grad():
        for name, param in delta_model.named_parameters():
            if "lora_B" in name:
                param.mul_(args.lam)
                n_scaled += 1
    print(f"Scaled {n_scaled} lora_B tensors by lam={args.lam}", flush=True)
    merged = delta_model.merge_and_unload()

    tmp_hf = args.out_dir / f"_tmp_hf_{args.name}"
    if tmp_hf.exists():
        shutil.rmtree(tmp_hf)
    tmp_hf.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp_hf), safe_serialization=True)
    tok.save_pretrained(str(tmp_hf))

    conv_dir = ROOT / ".tools" / "llama.cpp-convert"
    vk_dir = ROOT / ".tools" / "llama-vulkan-b12939"
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(conv_dir / "gguf-py")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    q8_path = args.out_dir / f"{args.name}_q8_0.gguf"

    if args.also_q4:
        f16_path = args.out_dir / f"_tmp_{args.name}_f16.gguf"
        q4_path = args.out_dir / f"{args.name}_q4_k_m.gguf"
        subprocess.run(
            [py, str(conv_dir / "convert_hf_to_gguf.py"), str(tmp_hf), "--outtype", "f16", "--outfile", str(f16_path)],
            env=env, check=True,
        )
        subprocess.run([str(vk_dir / "llama-quantize.exe"), str(f16_path), str(q8_path), "Q8_0"], check=True)
        subprocess.run([str(vk_dir / "llama-quantize.exe"), str(f16_path), str(q4_path), "Q4_K_M"], check=True)
        f16_path.unlink(missing_ok=True)
        print(f"Exported {q8_path} ({q8_path.stat().st_size/1e6:.1f} MB) and {q4_path} ({q4_path.stat().st_size/1e6:.1f} MB)")
    else:
        subprocess.run(
            [py, str(conv_dir / "convert_hf_to_gguf.py"), str(tmp_hf), "--outtype", "q8_0", "--outfile", str(q8_path)],
            env=env, check=True,
        )
        print(f"Exported {q8_path} ({q8_path.stat().st_size/1e6:.1f} MB)")

    shutil.rmtree(tmp_hf, ignore_errors=True)


if __name__ == "__main__":
    main()
