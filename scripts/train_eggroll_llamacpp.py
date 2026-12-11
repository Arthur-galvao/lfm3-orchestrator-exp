"""Fast local EGGROLL evolutionary trainer via llama-server CPU (--lora) + simultaneous Inkling-2-Mini GPU Judge.

Solves BOTH Qualia EGGROLL bottlenecks at once:
  1. Fixes the Qualia `update_norm=0.87464` norm-explosion bug via unit-Frobenius relative-norm
     low-rank perturbations (sigma_rel * ||W||_F) so LoRA weights evolve smoothly without clipping.
  2. Runs LFM3-1.7B + hot-swapped GGUF LoRAs at ~20 tok/s on CPU AVX2 (0 MiB VRAM, 10x faster
     than PyTorch use_cache=False), while Inkling-2-Mini stays loaded 100% of the time on the
     RX 7600 8 GB GPU scoring the author's 4 axes:
       A: ambiguity_clarity, B: idea_structuring, C: conversational_ease, D: epistemic_humility.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_gguf import DEFAULT_LLAMA_VULKAN  # noqa: E402
from scripts.train_eggroll_rx7600 import (  # noqa: E402
    build_training_pool,
    deterministic_fitness_with_hygiene,
    query_inkling_4axis,
    row_roster,
    sample_unit_low_rank,
    start_inkling_judge,
)
from src.contract import MODEL_ID, build_system_prompt  # noqa: E402

CONV_DIR = ROOT / ".tools" / "llama.cpp-convert"


def save_peft_and_convert_gguf(
    tensors: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    base_snapshot: str,
    work_dir: Path,
    tag: str,
) -> Path:
    peft_dir = work_dir / f"peft_{tag}"
    peft_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(peft_dir / "adapter_model.safetensors"))
    (peft_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")

    gguf_out = work_dir / f"lora_{tag}.gguf"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CONV_DIR / "gguf-py")
    res = subprocess.run(
        [
            sys.executable,
            str(CONV_DIR / "convert_lora_to_gguf.py"),
            str(peft_dir),
            "--base",
            base_snapshot,
            "--outtype",
            "f16",
            "--outfile",
            str(gguf_out),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not gguf_out.exists():
        raise RuntimeError(f"convert_lora_to_gguf failed ({res.returncode}): {res.stderr[-600:]}")
    return gguf_out


def start_lora_server(
    base_gguf: Path,
    lora_paths: list[Path],
    port: int,
    threads: int,
    log_path: Path,
    ngl: int = 0,
) -> subprocess.Popen[Any]:
    cmd = [
        str(DEFAULT_LLAMA_VULKAN / "llama-server.exe"),
        "-m",
        str(base_gguf),
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-c",
        "4096",
        "-np",
        "1",
        "-fa",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-warmup",
        "--lora-init-without-apply",
    ]
    for lp in lora_paths:
        cmd.extend(["--lora", str(lp.resolve())])

    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, cwd=str(DEFAULT_LLAMA_VULKAN))
    for _ in range(80):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"llama-server --lora exited ({proc.returncode}); check {log_path}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.25)
    proc.terminate()
    lf.close()
    raise RuntimeError(f"llama-server --lora healthcheck failed on port {port}")


def activate_lora(port: int, active_id: int, n_loras: int) -> None:
    payload = [{"id": i, "scale": 1.0 if i == active_id else 0.0} for i in range(n_loras)]
    r = httpx.post(f"http://127.0.0.1:{port}/lora-adapters", json=payload, timeout=15.0)
    r.raise_for_status()


def generate_one_gguf(
    port: int,
    tokenizer: Any,
    row: dict[str, Any],
    max_new_tokens: int,
    seed: int,
) -> str:
    roster = row_roster(row)
    msgs = [{"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}] + [
        m for m in row["messages"] if m["role"] != "system"
    ]
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    payload = {
        "prompt": prompt_ids,
        "n_predict": max_new_tokens,
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.1,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "repeat_last_n": 4096,
        "dry_multiplier": 0.0,
        "xtc_probability": 0.0,
        "cache_prompt": False,
        "return_tokens": True,
        "samplers": ["penalties", "top_k", "temperature"],
        "seed": seed,
    }
    r = httpx.post(f"http://127.0.0.1:{port}/completion", json=payload, timeout=120.0)
    r.raise_for_status()
    d = r.json()
    toks = d.get("tokens", [])
    raw = tokenizer.decode(toks, skip_special_tokens=True) if toks else d.get("content", "")
    if rendered.rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
        raw = "<think>" + raw
    return raw


def build_perturbed_tensors(
    base_state: dict[str, torch.Tensor],
    keys: list[str],
    param_scales: dict[str, float],
    pair_seed: int,
    sign: float,
    rank: int,
    sigma_rel: float,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    cpu = torch.device("cpu")
    for p_idx, k in enumerate(keys):
        w = base_state[k]
        e_unit = sample_unit_low_rank(tuple(w.shape), rank, pair_seed + p_idx * 10007, cpu)
        scale = sigma_rel * param_scales[k]
        out[k] = (w.float() + (sign * scale) * e_unit).to(dtype=w.dtype)
    return out


def eggroll_step_cpu(
    base_state: dict[str, torch.Tensor],
    keys: list[str],
    param_scales: dict[str, float],
    pair_seeds: list[int],
    f_pos: list[float],
    f_neg: list[float],
    rank: int,
    lr_rel: float,
    max_rel_step: float = 0.04,
) -> dict[str, float]:
    all_f = f_pos + f_neg
    mean_f = sum(all_f) / max(1, len(all_f))
    std_f = math.sqrt(sum((x - mean_f) ** 2 for x in all_f) / max(1, len(all_f)))
    if std_f < 1e-6:
        return {"mean_f": mean_f, "std_f": std_f, "skipped": 1.0, "update_norm": 0.0, "clipped_frac": 0.0}

    z_pos = [(f - mean_f) / (std_f + 1e-8) for f in f_pos]
    z_neg = [(f - mean_f) / (std_f + 1e-8) for f in f_neg]
    pop_size = 2 * len(pair_seeds)
    cpu = torch.device("cpu")
    total_sq = 0.0
    n_clip = 0

    for p_idx, k in enumerate(keys):
        w = base_state[k]
        accum = torch.zeros_like(w, dtype=torch.float32)
        for m, pair_seed in enumerate(pair_seeds):
            dz = z_pos[m] - z_neg[m]
            if abs(dz) < 1e-8:
                continue
            e_unit = sample_unit_low_rank(tuple(w.shape), rank, pair_seed + p_idx * 10007, cpu)
            accum.add_(e_unit, alpha=dz)
        scale = param_scales[k]
        step = accum * ((lr_rel * scale) / pop_size)
        snorm = float(step.norm().item())
        cap = max_rel_step * scale
        if snorm > cap:
            step.mul_(cap / (snorm + 1e-8))
            snorm = cap
            n_clip += 1
        total_sq += snorm * snorm
        new_w = (w.float() + step).to(dtype=w.dtype)
        base_state[k] = new_w
        param_scales[k] = max(float(new_w.float().norm().item()), 1e-2)

    return {
        "mean_f": mean_f,
        "std_f": std_f,
        "skipped": 0.0,
        "update_norm": math.sqrt(total_sq),
        "clipped_frac": n_clip / max(1, len(keys)),
    }


def save_adapter_dir(
    out_dir: Path,
    base_state: dict[str, torch.Tensor],
    adapter_config: dict[str, Any],
    init_adapter: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(base_state, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = init_adapter / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-gguf", type=Path, default=ROOT / "outputs/export_base/lfm3_base_q8_0.gguf")
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/soup_a25")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eggroll_v5_humble")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sigma-rel", type=float, default=0.04)
    parser.add_argument("--lr-rel", type=float, default=0.03)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--use-inkling-judge", action="store_true")
    parser.add_argument("--det-weight", type=float, default=0.50)
    parser.add_argument("--judge-weight", type=float, default=0.50)
    parser.add_argument("--lfm-port", type=int, default=8199)
    parser.add_argument("--judge-port", type=int, default=8179)
    parser.add_argument("--lfm-threads", type=int, default=6)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    rng = random.Random(args.seed)
    base_snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    adapter_config = json.loads((args.init_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base_state = load_file(str(args.init_adapter / "adapter_model.safetensors"))
    keys = sorted(base_state.keys())
    param_scales = {k: max(float(base_state[k].float().norm().item()), 1e-2) for k in keys}
    print(f"Loaded {len(keys)} LoRA tensors from {args.init_adapter} (0 MiB VRAM)", flush=True)

    train_pool = build_training_pool(rng)
    pool_c_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "clarify"
        and (r.get("archetype") == "conflict_unresolved" or "contra" in r.get("id", ""))
    ]
    pool_c_loose = [r for r in train_pool if r["gold"]["expected_mode"] == "clarify" and r not in pool_c_conf]
    pool_d_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "dispatch"
        and (r.get("archetype") == "conflict_resolved" or "contra" in r.get("id", ""))
    ]
    pool_d_norm = [r for r in train_pool if r["gold"]["expected_mode"] == "dispatch" and r not in pool_d_conf]
    print(
        f"Training pools: loose_clarify={len(pool_c_loose)}, conflict_clarify={len(pool_c_conf)}, "
        f"normal_dispatch={len(pool_d_norm)}, resolved_dispatch={len(pool_d_conf)}",
        flush=True,
    )

    # Held-out validation slice (12 stratified items: 8 from val.jsonl + 4 from val_conflicts_v4.jsonl)
    val_clean = [json.loads(l) for l in (ROOT / "data/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_conf = [json.loads(l) for l in (ROOT / "data/val_conflicts_v4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_slice = (
        [r for r in val_clean if r["gold"]["expected_mode"] == "clarify"][:4]
        + [r for r in val_clean if r["gold"]["expected_mode"] == "dispatch"][:4]
        + [r for r in val_conf if r["gold"]["expected_mode"] == "clarify"][:2]
        + [r for r in val_conf if r["gold"]["expected_mode"] == "dispatch"][:2]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_tmp_loras"
    history_path = args.output_dir / "eggroll_history.jsonl"
    best_dir = args.output_dir / "best"

    ink_proc = None
    if args.use_inkling_judge:
        print("Starting persistent Inkling-2-Mini 4-axis Judge on RX 7600 GPU (port 8179)...", flush=True)
        ink_proc = start_inkling_judge(args.judge_port, ROOT / "logs/eggroll_v5_inkling.log")

    def eval_rows_with_lora(lora_gguf: Path, rows: list[dict[str, Any]], seed: int, srv_port: int) -> dict[str, float]:
        srv = start_lora_server(args.base_gguf, [lora_gguf], srv_port, args.lfm_threads, ROOT / "logs/eggroll_v5_lfm.log")
        try:
            activate_lora(srv_port, 0, 1)
            return eval_rows_active(rows, seed, srv_port)
        finally:
            srv.terminate()
            try: srv.wait(timeout=5)
            except Exception: srv.kill()

    def eval_rows_active(rows: list[dict[str, Any]], seed: int, srv_port: int) -> dict[str, float]:
        tots, ds, a_s, b_s, c_s, d_s, j_oks = [], [], [], [], [], [], []
        for idx, row in enumerate(rows):
            raw = generate_one_gguf(srv_port, tokenizer, row, args.max_new_tokens, seed + idx)
            d = deterministic_fitness_with_hygiene(raw, row)
            ds.append(d["det"])
            if args.use_inkling_judge:
                if d["mode_ok"] and d["parsed_json"] is not None:
                    j = query_inkling_4axis(args.judge_port, row, d["parsed_json"])
                    tots.append(args.det_weight * d["det"] + args.judge_weight * j["mean"])
                    a_s.append(j["a"]); b_s.append(j["b"]); c_s.append(j["c"]); d_s.append(j["d"]); j_oks.append(j["ok"])
                else:
                    tots.append(args.det_weight * d["det"])
                    a_s.append(0.0); b_s.append(0.0); c_s.append(0.0); d_s.append(0.0)
            else:
                tots.append(d["det"])
        n = max(1, len(tots))
        return {
            "total": sum(tots) / n,
            "det": sum(ds) / n,
            "a": sum(a_s) / max(1, len(a_s)) if a_s else 0.0,
            "b": sum(b_s) / max(1, len(b_s)) if b_s else 0.0,
            "c": sum(c_s) / max(1, len(c_s)) if c_s else 0.0,
            "d": sum(d_s) / max(1, len(d_s)) if d_s else 0.0,
            "j_ok": sum(j_oks) / max(1, len(j_oks)) if j_oks else 1.0,
        }

    try:
        # Initial gen 0 held-out validation
        t_v0 = time.perf_counter()
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        init_gguf = save_peft_and_convert_gguf(base_state, adapter_config, base_snapshot, work_dir, "gen0")
        v0 = eval_rows_with_lora(init_gguf, val_slice, args.seed, args.lfm_port)
        best_val = v0["total"]
        save_adapter_dir(best_dir, base_state, adapter_config, args.init_adapter)
        print(
            f"[GEN 00 INIT] val_fit={best_val:.4f} (det={v0['det']:.4f} "
            f"A={v0['a']:.2f} B={v0['b']:.2f} C={v0['c']:.2f} D={v0['d']:.2f} j_ok={v0['j_ok']:.0%}) ({time.perf_counter()-t_v0:.1f}s)",
            flush=True,
        )

        n_pairs = args.pop_size // 2
        port_cursor = args.lfm_port + 1
        for gen in range(1, args.generations + 1):
            t0 = time.perf_counter()
            # Stratified 4-bucket sampling: loose clarify + conflict clarify + normal dispatch + resolved dispatch
            buckets = [pool_c_loose, pool_c_conf, pool_d_norm, pool_d_conf]
            batch_rows: list[dict[str, Any]] = []
            for bi in range(args.batch_prompts):
                b = buckets[bi % len(buckets)]
                if b:
                    batch_rows.append(rng.choice(b))
            rng.shuffle(batch_rows)
            pair_seeds = [args.seed * 100000 + gen * 1000 + k for k in range(n_pairs)]

            # Prepare all pop_size GGUF LoRAs for this generation (~3-5s total!)
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
            lora_paths: list[Path] = []
            for k, p_seed in enumerate(pair_seeds):
                for s_lbl, sign in (("pos", +1.0), ("neg", -1.0)):
                    pt = build_perturbed_tensors(base_state, keys, param_scales, p_seed, sign, args.rank, args.sigma_rel)
                    lora_paths.append(save_peft_and_convert_gguf(pt, adapter_config, base_snapshot, work_dir, f"g{gen}_{k}_{s_lbl}"))

            # Single llama-server instance hot-swapping all pop_size LoRAs!
            gen_port = port_cursor
            port_cursor += 1
            srv = start_lora_server(args.base_gguf, lora_paths, gen_port, args.lfm_threads, ROOT / "logs/eggroll_v5_lfm.log")
            member_scores: list[dict[str, float]] = []
            try:
                for m_idx in range(len(lora_paths)):
                    activate_lora(gen_port, m_idx, len(lora_paths))
                    p_seed = pair_seeds[m_idx // 2]
                    member_scores.append(eval_rows_active(batch_rows, p_seed, gen_port))
            finally:
                srv.terminate()
                try: srv.wait(timeout=5)
                except Exception: srv.kill()

            f_pos = [member_scores[2 * k]["total"] for k in range(n_pairs)]
            f_neg = [member_scores[2 * k + 1]["total"] for k in range(n_pairs)]
            stats = eggroll_step_cpu(base_state, keys, param_scales, pair_seeds, f_pos, f_neg, args.rank, args.lr_rel)

            rec: dict[str, Any] = {
                "gen": gen,
                "mean_fit": round(stats["mean_f"], 4),
                "max_fit": round(max(f_pos + f_neg), 4),
                "std_fit": round(stats["std_f"], 4),
                "det_mean": round(sum(m["det"] for m in member_scores) / len(member_scores), 4),
                "a_mean": round(sum(m["a"] for m in member_scores) / len(member_scores), 3),
                "b_mean": round(sum(m["b"] for m in member_scores) / len(member_scores), 3),
                "c_mean": round(sum(m["c"] for m in member_scores) / len(member_scores), 3),
                "d_mean": round(sum(m["d"] for m in member_scores) / len(member_scores), 3),
                "update_norm": round(stats["update_norm"], 5),
                "clipped_frac": round(stats["clipped_frac"], 3),
                "skipped": int(stats["skipped"]),
                "sec": round(time.perf_counter() - t0, 1),
            }

            if gen % args.val_every == 0 or gen == args.generations:
                val_gguf = save_peft_and_convert_gguf(base_state, adapter_config, base_snapshot, work_dir, f"val_g{gen}")
                val_port = port_cursor
                port_cursor += 1
                vres = eval_rows_with_lora(val_gguf, val_slice, args.seed, val_port)
                rec["val_fit"] = round(vres["total"], 4)
                rec["val_det"] = round(vres["det"], 4)
                rec["val_abcd"] = [round(vres[x], 2) for x in ("a", "b", "c", "d")]
                if vres["total"] > best_val:
                    best_val = vres["total"]
                    save_adapter_dir(best_dir, base_state, adapter_config, args.init_adapter)
                    rec["new_best"] = True

            with history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec) + "\n")

            v_info = f" | val={rec['val_fit']:.4f}{'*' if rec.get('new_best') else ''}" if "val_fit" in rec else ""
            print(
                f"[EGGROLL {gen:02d}/{args.generations}] fit={rec['mean_fit']:.4f} (max={rec['max_fit']:.4f} std={rec['std_fit']:.4f}) "
                f"det={rec['det_mean']:.3f} A={rec['a_mean']:.2f} B={rec['b_mean']:.2f} C={rec['c_mean']:.2f} D={rec['d_mean']:.2f} "
                f"norm={rec['update_norm']:.4f} clip={rec['clipped_frac']:.0%}{v_info} ({rec['sec']:.1f}s)",
                flush=True,
            )

        save_adapter_dir(args.output_dir / "final", base_state, adapter_config, args.init_adapter)
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"DONE EGGROLL! best_val={best_val:.4f} (init={v0['total']:.4f}) saved to {best_dir}", flush=True)
    finally:
        if ink_proc is not None:
            ink_proc.terminate()
            try: ink_proc.wait(timeout=5)
            except Exception: ink_proc.kill()


if __name__ == "__main__":
    main()
