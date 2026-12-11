"""CLI runner: probe LFM3 layers, apply DAWE rank-1 edits, export WSP subspace.

Examples (run from repo root with .venv-rocm python):
  Dry-run (CPU-only verification, no model load):
    .\\.venv-rocm\\Scripts\\python.exe scripts\\run_wsp_dawe_lfm3.py --dry-run --out-dir outputs\\wsp_dawe_dry
  Full CPU probe+edit (small --max-prompts for a smoke run):
    .\\.venv-rocm\\Scripts\\python.exe scripts\\run_wsp_dawe_lfm3.py --out-dir outputs\\wsp_dawe_v1 --max-prompts 6
  RX 7600 ROCm patched export:
    .\\.venv-rocm\\Scripts\\python.exe scripts\\run_wsp_dawe_lfm3.py --device rocm --out-dir outputs\\wsp_dawe_rocm --export-gguf

Verified LFM3 targets: attention output = ``self_attn.o_proj``,
MLP down-projection = ``feed_forward.w2``. Conv operators, embeddings,
lm_head and the final 2 layers are never edited.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.wsp_dawe import (  # noqa: E402
    AXIS_LAYER_PRESETS,
    CONTRASTIVE_PAIRS,
    REAL_LFM3_LAYER_TYPES,
    LeakChecker,
    apply_dawe_patches,
    compute_dawe_patch,
    default_frozen_eval_paths,
    export_wsp_subspace,
    is_protected_layer,
    probe_layers_auc,
    resolve_target_modules,
)


def _find_convert_script() -> Path | None:
    candidates = [
        ROOT / ".tools" / "llama.cpp-convert" / "convert_hf_to_gguf.py",
        ROOT / ".tools" / "llama.cpp" / "convert_hf_to_gguf.py",
        ROOT / "llama.cpp" / "convert_hf_to_gguf.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _dry_run(out_dir: Path, axes: list[str]) -> dict:
    """CPU-only verification: presets, leak check, closed-form self-check."""
    import torch

    from src.wsp_dawe import compute_covariance

    report: dict = {"dry_run": True, "axes": axes}
    # 1) preset sanity against the real 24-layer pattern
    for axis in axes:
        preset = AXIS_LAYER_PRESETS[axis]
        for idx in preset["layers"]:
            assert REAL_LFM3_LAYER_TYPES[idx] in preset["layer_types"], (axis, idx)
            assert not is_protected_layer(idx, 24), (axis, idx)
    report["presets"] = {
        a: {"module_attr": AXIS_LAYER_PRESETS[a]["module_attr"],
            "layers": AXIS_LAYER_PRESETS[a]["layers"]}
        for a in axes
    }
    # 2) leak check against frozen evals
    report["leak_check"] = LeakChecker(default_frozen_eval_paths(ROOT)).assert_clean(
        {a: CONTRASTIVE_PAIRS[a] for a in axes}
    )
    # 3) closed-form self-check on synthetic tensors
    gen = torch.Generator().manual_seed(0)
    K_neutral = torch.randn(128, 32, generator=gen)
    k = torch.randn(32, generator=gen)
    d = torch.randn(16, generator=gen)
    W = torch.randn(16, 32, generator=gen)
    delta = compute_dawe_patch(K_neutral, k, d, alpha=2.0, ridge_lambda=0.7)
    err = float(((W + delta) @ k - (W @ k + 2.0 * d)).abs().max().item())
    assert err < 1e-4, err
    report["self_check_max_err"] = err
    report["covariance_shape"] = list(compute_covariance(K_neutral).shape)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dry_run_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"dry-run OK (self-check max err {err:.2e}) -> {out_dir / 'dry_run_report.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None,
                        help="HF dir or repo id (required unless --dry-run)")
    parser.add_argument("--adapter", default=None,
                        help="optional PEFT LoRA dir merged in-memory (fp32/bf16) before probing")
    parser.add_argument("--axes", nargs="+", default=list(AXIS_LAYER_PRESETS),
                        choices=sorted(AXIS_LAYER_PRESETS))
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="strength as multiple of the contrastive value diff (default 1.0)")
    parser.add_argument("--ridge", type=float, default=1.0, dest="ridge_lambda",
                        help="ridge lambda for probe + (C + lambda I) solve (default 1.0)")
    parser.add_argument("--keep-frac", type=float, default=None,
                        help="DAWE pruning: keep top fraction by |dW| (e.g. 0.005)")
    parser.add_argument("--keep-energy", type=float, default=None,
                        help="DAWE pruning: keep smallest set with this fraction of ||dW||_F^2 (e.g. 0.90)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "wsp_dawe")
    parser.add_argument("--device", choices=["cpu", "rocm", "auto"], default="cpu",
                        help="cpu (verify), rocm (RX 7600 torch.cuda), auto")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--top-k", type=int, default=8, help="SVD rank exported per module")
    parser.add_argument("--max-prompts", type=int, default=None,
                        help="optional cap per split (smoke runs)")
    parser.add_argument("--export-gguf", action="store_true",
                        help="also export Q8_0 GGUF via convert_hf_to_gguf.py into --out-dir")
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU-only verification; does not load the 1.7B model")
    args = parser.parse_args()

    if args.keep_frac is not None and args.keep_energy is not None:
        parser.error("--keep-frac and --keep-energy are mutually exclusive")

    if args.dry_run:
        _dry_run(args.out_dir, args.axes)
        return
    if not args.model_path:
        parser.error("--model-path is required unless --dry-run")

    # Automatic leak guard over the selected axes' built-in pairs.
    leak_report = LeakChecker(default_frozen_eval_paths(ROOT)).assert_clean(
        {a: CONTRASTIVE_PAIRS[a] for a in args.axes}
    )
    print(f"leak check clean ({len(leak_report['checked_files'])} frozen files checked)")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "rocm":
        if not torch.cuda.is_available():
            raise RuntimeError("--device rocm requested but torch.cuda (ROCm) is unavailable")
        device = torch.device("cuda:0")
    elif args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=dtype, trust_remote_code=True,
    ).to(device).eval()
    if args.adapter:
        from peft import PeftModel

        print(f"merging adapter {args.adapter} ...")
        model = PeftModel.from_pretrained(model, str(args.adapter))
        model = model.merge_and_unload()
        model = model.to(device).eval()

    def encode(text: str) -> list[int]:
        return list(tokenizer(text, return_tensors="pt")["input_ids"][0].tolist())

    def take(seq: list[str]) -> list[str]:
        return seq[: args.max_prompts] if args.max_prompts else seq

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_deltas: dict[str, torch.Tensor] = {}
    combined_map: dict[str, list] = {}

    # Shared neutral prompts (from the first axis) for covariance estimation.
    neutral_prompts = take(CONTRASTIVE_PAIRS[args.axes[0]]["neutral"])

    for axis in args.axes:
        pairs = CONTRASTIVE_PAIRS[axis]
        targets = resolve_target_modules(model, axis=axis)
        result = probe_layers_auc(
            model, take(pairs["pos"]), take(pairs["neg"]), neutral_prompts,
            encode_fn=encode, axis=axis, target_modules=targets,
            ridge_lambda=args.ridge_lambda, device=device,
        )
        combined_map[axis] = result.entries
        (args.out_dir / f"layer_map_{axis}.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        acts = result.activations
        deltas: dict[str, torch.Tensor] = {}
        for name in targets:
            K_neutral = acts.k_neutral.get(name)
            if K_neutral is None or K_neutral.shape[0] < 2:
                K_neutral = torch.cat([acts.k_pos[name], acts.k_neg[name]], dim=0)
            k_trig = acts.mean_key(name, "pos")
            d = acts.value_diff(name)
            deltas[name] = compute_dawe_patch(
                K_neutral, k_trig, d, alpha=args.alpha,
                ridge_lambda=args.ridge_lambda,
                keep_frac=args.keep_frac, keep_energy=args.keep_energy,
            )
        apply_dawe_patches(model, deltas)
        all_deltas.update(deltas)
        print(f"[{axis}] edited {len(deltas)} modules: {sorted(deltas)}")

    (args.out_dir / "layer_map_all.json").write_text(
        json.dumps(combined_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    export_wsp_subspace(all_deltas, k=args.top_k, out_path=args.out_dir / "wsp_subspace.pt")

    hf_dir = args.out_dir / "hf"
    model.save_pretrained(str(hf_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(hf_dir))
    print(f"patched HF model -> {hf_dir} (wsp_subspace.pt alongside)")

    if args.export_gguf:
        script = _find_convert_script()
        if script is None:
            raise FileNotFoundError(
                "convert_hf_to_gguf.py not found under .tools/llama.cpp-convert "
                "(set up llama.cpp there or drop --export-gguf)"
            )
        gguf_path = args.out_dir / "lfm3-wsp-dawe-Q8_0.gguf"
        cmd = [sys.executable, str(script), str(hf_dir),
               "--outfile", str(gguf_path), "--outtype", "q8_0"]
        print("+", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        print(f"GGUF (Q8_0) -> {gguf_path}")


if __name__ == "__main__":
    main()
