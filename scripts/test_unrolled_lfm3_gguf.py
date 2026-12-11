"""End-to-end smoke test: real LFM3-1.7B -> 32-layer unrolled -> folded HF -> Q8_0 GGUF -> llama-server.

Three servers run one at a time on the GPU: the stock 24-layer Q8_0 (reference), the 32-layer export
with gate=0 (must reproduce the base) and with gate=0.3 (pass 2 is live, so llama.cpp has to compute
it; checked against HF logprobs). Everything lives in outputs/_tmp_loop32_smoke and is deleted at exit.

    .venv-rocm/Scripts/python.exe scripts/test_unrolled_lfm3_gguf.py
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID  # noqa: E402
from src.hw_guard import count_llama_servers, read_ram_stats, read_vram_stats  # noqa: E402
from src.looped_lfm3 import build_unrolled_looped_model, fold_and_save_unrolled_hf, loop_gates  # noqa: E402

TMP = ROOT / "outputs" / "_tmp_loop32_smoke"
CONVERT_DIR = ROOT / ".tools" / "llama.cpp-convert"
SERVER_BIN = ROOT / ".tools" / "llama-vulkan-b12939" / "llama-server.exe"
BASE_GGUF = ROOT / "outputs" / "export_base" / "lfm3_base_q8_0.gguf"
LIVE_GATE = 0.3  # not a power of two, so bf16 fold rounding shows up
PARITY_TOKENS = 48

PROMPT = (
    "The water cycle describes how water moves between the oceans, the atmosphere and the land. "
    "Heat from the sun evaporates water from the surface; the vapour rises, cools and condenses into clouds; "
    "precipitation returns it to the ground, where rivers carry it back to the sea. "
) * 5 + "\nQuestion: What is the capital of France?\nAnswer: The capital of France is"


def log(message: str) -> None:
    print(message, flush=True)


def load_base():
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True, use_kernels=False
    ).eval()


def export_ggufs(tokenizer) -> dict[str, Path]:
    base = load_base()
    model = build_unrolled_looped_model(base, init_gate=0.0, share_with_base=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CONVERT_DIR / "gguf-py")
    ggufs = {}
    for name, gate in (("loop32_gate0", 0.0), ("loop32_live", LIVE_GATE)):
        with torch.no_grad():
            for param in loop_gates(model).values():
                param.fill_(float(torch.atanh(torch.tensor(gate))))
        hf_dir = TMP / f"hf_{name}"
        fold_and_save_unrolled_hf(model, hf_dir)
        tokenizer.save_pretrained(str(hf_dir))
        out = TMP / f"{name}_q8_0.gguf"
        log(f"[convert] {name}: HF files = {sorted(p.name for p in hf_dir.iterdir())}")
        proc = subprocess.run(
            [sys.executable, str(CONVERT_DIR / "convert_hf_to_gguf.py"), str(hf_dir), "--outtype", "q8_0", "--outfile", str(out)],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if proc.returncode:
            raise RuntimeError(f"convert_hf_to_gguf failed:\n{proc.stderr[-4000:]}")
        log(f"[convert] {out.name}: {out.stat().st_size / 2**20:.0f} MiB")
        ggufs[name] = out
        if name == "loop32_gate0":
            shutil.rmtree(hf_dir)
    del base, model
    gc.collect()
    return ggufs


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_server(name: str, gguf: Path, prompt_ids: list[int]) -> dict:
    """Load one GGUF fully on GPU, run a logprob completion and a speed completion, shut down."""
    port, log_path = free_port(), TMP / f"server_{name}.log"
    vram_before = read_vram_stats()["vram_dedicated_mb"]
    cmd = [str(SERVER_BIN), "-m", str(gguf), "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on",
           "--host", "127.0.0.1", "--port", str(port), "-lv", "4"]
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=handle, cwd=str(SERVER_BIN.parent))
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.time() + 120
            while True:
                if proc.poll() is not None or time.time() > deadline:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"llama-server did not become healthy ({name}):\n{tail}")
                try:
                    if httpx.get(f"{url}/health", timeout=1.0).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.3)
            request = {"prompt": prompt_ids, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True,
                       "repeat_penalty": 1.0, "return_tokens": True}
            parity = httpx.post(f"{url}/completion", json={**request, "n_predict": PARITY_TOKENS, "n_probs": 5}, timeout=180).json()
            speed = httpx.post(f"{url}/completion", json={**request, "n_predict": 200}, timeout=180).json()
            vram_loaded = read_vram_stats()["vram_dedicated_mb"]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    keys = ("offloaded", "n_layer ", "block_count", "model buffer size", "KV buffer size", "RS buffer size", "compute buffer size")
    for line in lines:
        if any(key in line for key in keys):
            log(f"[{name} log] {line.strip()}")
    probs = parity["completion_probabilities"]
    result = {
        "tokens": [p["id"] for p in probs],
        "logprobs": [p["logprob"] for p in probs],
        "text": parity["content"],
        "decode_tok_s": round(speed["timings"]["predicted_per_second"], 1),
        "prefill_tok_s": round(speed["timings"]["prompt_per_second"], 1),
        "vram_delta_mb": round(vram_loaded - vram_before, 1),
        "vram_total_mb": vram_loaded,
    }
    log(f"[{name}] decode {result['decode_tok_s']} tok/s | prefill {result['prefill_tok_s']} tok/s | "
        f"VRAM +{result['vram_delta_mb']} MB (total {vram_loaded}) | text: {result['text'][:90]!r}")
    return result


def all_logprobs(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits[0].float().log_softmax(-1).cpu()


def parity(logprobs: torch.Tensor, prompt_len: int, run: dict) -> dict:
    """Teacher-force llama.cpp's tokens through HF and compare next-token predictions."""
    rows = logprobs[prompt_len - 1 : prompt_len - 1 + len(run["tokens"])]
    tokens = torch.tensor(run["tokens"])
    picked = rows.gather(1, tokens[:, None])[:, 0]
    return {
        "argmax_agree": f"{int((rows.argmax(-1) == tokens).sum())}/{len(tokens)}",
        "mean_abs_logprob_diff": round(float((picked - torch.tensor(run["logprobs"])).abs().mean()), 4),
    }


def hf_checks(runs: dict, prompt_ids: list[int], live_dir: Path) -> None:
    """Real-weight identity, GGUF parity and fold exactness in HF bf16 on the GPU."""
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[hf] device={device}")
    base = load_base().to(device)
    model = build_unrolled_looped_model(base, share_with_base=True).eval()
    prompt_len = len(prompt_ids)
    sequences = {name: torch.tensor([prompt_ids + run["tokens"]], device=device) for name, run in runs.items()}

    def set_gate(value: float) -> None:
        with torch.no_grad():
            for param in loop_gates(model).values():
                param.fill_(float(torch.atanh(torch.tensor(value, dtype=torch.float64))))

    random_ids = torch.randint(0, 120_000, (1, 384), generator=torch.Generator().manual_seed(0)).to(device)
    with torch.no_grad():
        reference = base(input_ids=random_ids, use_cache=False).logits.float()
        for gate in (0.0, 1e-6, 1e-4, 1e-3, 1e-2):
            set_gate(gate)
            logits = model(input_ids=random_ids, use_cache=False).logits.float()
            diff = (logits - reference).abs()
            kl = (reference.log_softmax(-1).exp() * (reference.log_softmax(-1) - logits.log_softmax(-1))).sum(-1)
            log(f"[identity bf16, 384 random tokens] gate={gate:g}: max|logit diff|={diff.max():.4g} mean={diff.mean():.3g} "
                f"top1_agree={(logits.argmax(-1) == reference.argmax(-1)).float().mean():.4f} mean_KL={kl.mean():.2e} "
                f"(max |logit| {reference.abs().max():.1f})")
    del reference

    set_gate(0.0)
    log(f"[parity] llama base24  vs HF base24      : {parity(all_logprobs(base, sequences['base24']), prompt_len, runs['base24'])}")
    log(f"[parity] llama gate0   vs HF loop32 g=0  : {parity(all_logprobs(model, sequences['loop32_gate0']), prompt_len, runs['loop32_gate0'])}")
    set_gate(LIVE_GATE)
    live_lp = all_logprobs(model, sequences["loop32_live"])
    log(f"[parity] llama live    vs HF loop32 g={LIVE_GATE}: {parity(live_lp, prompt_len, runs['loop32_live'])}")
    log(f"[parity] llama live    vs HF base24 (negative control): "
        f"{parity(all_logprobs(base, sequences['loop32_live']), prompt_len, runs['loop32_live'])}")

    # Cached HF generate() against uncached argmax on the stock model.
    ids = torch.tensor([prompt_ids], device=device)
    with torch.no_grad():
        outs = [
            base.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False,
                          use_cache=flag, pad_token_id=base.config.pad_token_id)[0, prompt_len:].tolist()
            for flag in (False, True)
        ]
    log(f"[hf generate, remote code, 24-layer base] use_cache False={outs[0]} True={outs[1]} equal={outs[0] == outs[1]}")

    del base, model
    gc.collect()
    torch.cuda.empty_cache()
    folded, info = AutoModelForCausalLM.from_pretrained(
        str(live_dir), dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False, output_loading_info=True
    )
    folded = folded.to(device).eval()
    diff = (all_logprobs(folded, sequences["loop32_live"]) - live_lp)[live_lp > -15].abs()
    log(f"[fold, real weights] bf16 reload vs in-memory gated model: layers={folded.config.num_hidden_layers} "
        f"missing={len(info['missing_keys'])} unexpected={len(info['unexpected_keys'])} "
        f"|logprob diff| max={diff.max():.4g} mean={diff.mean():.3g}")


def main() -> None:
    if TMP.exists():
        raise SystemExit(f"{TMP} already exists; refusing to reuse or delete it")
    for path in (SERVER_BIN, BASE_GGUF, CONVERT_DIR / "convert_hf_to_gguf.py"):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    if count_llama_servers():
        raise SystemExit("another llama-server is running; VRAM numbers would be wrong")
    log(f"[start] ram={read_ram_stats()} vram={read_vram_stats()}")

    from transformers import AutoTokenizer

    TMP.mkdir(parents=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        prompt_ids = tokenizer(PROMPT)["input_ids"]
        if prompt_ids[0] != tokenizer.bos_token_id:
            prompt_ids = [tokenizer.bos_token_id] + prompt_ids
        log(f"[prompt] {len(prompt_ids)} tokens (sliding window is 256)")
        ggufs = {"base24": BASE_GGUF, **export_ggufs(tokenizer)}
        runs = {name: run_server(name, path, prompt_ids) for name, path in ggufs.items()}
        same = runs["base24"]["tokens"] == runs["loop32_gate0"]["tokens"]
        max_lp = max(abs(a - b) for a, b in zip(runs["base24"]["logprobs"], runs["loop32_gate0"]["logprobs"]))
        log(f"[gguf identity] gate0 vs base24: same {PARITY_TOKENS} tokens={same}, max|logprob diff|={max_lp:.4g}")
        log(f"[gguf live] gate={LIVE_GATE} differs from base24: {runs['loop32_live']['tokens'] != runs['base24']['tokens']}")
        hf_checks(runs, prompt_ids, TMP / "hf_loop32_live")
        summary = {n: {k: r[k] for k in ("decode_tok_s", "prefill_tok_s", "vram_delta_mb", "vram_total_mb")} for n, r in runs.items()}
        log("[summary] " + json.dumps(summary))
    finally:
        gc.collect()
        shutil.rmtree(TMP, ignore_errors=True)
        log(f"[cleanup] llama_server_count={count_llama_servers()} tmp_exists={TMP.exists()}")


if __name__ == "__main__":
    main()
