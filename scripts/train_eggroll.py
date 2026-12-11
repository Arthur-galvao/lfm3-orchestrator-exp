"""EGGROLL (Evolution Guided General Optimization via Low-rank Learning) trainer for LFM3-1.7B.

Backprop-free evolution over SFT LoRA weights using antithetic low-rank perturbations
E_k = (sigma / sqrt(r)) * A_k @ B_k^T, guided by Hybrid Fitness:
  - 55% immutable deterministic reward (src/rewards.py: JSON, calibration, OOD routing)
  - 45% Inkling-2-Mini LLM-as-a-Judge scoring X (question precision), Y (intent preservation),
    and Z (handoff clarity) via local llama-server.

Reference: Sarkar et al., "Evolution Strategies at the Hyperscale" (EGGROLL).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID, OFFICIAL_SAMPLING, build_system_prompt  # noqa: E402
from src.generation_text import restore_prefilled_think  # noqa: E402
from src.teacher_judge import LlamaServerClient, hybrid_fitness, resolve_roster  # noqa: E402


def sample_low_rank_perturbation(
    shape: tuple[int, ...],
    rank: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic unit-variance low-rank perturbation (1/sqrt(r)) * A @ B^T."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if len(shape) == 2:
        m, n = shape
        r = max(1, min(rank, m, n))
        a = torch.randn((m, r), generator=gen, dtype=torch.float32)
        b = torch.randn((n, r), generator=gen, dtype=torch.float32)
        mat = (a @ b.T) / math.sqrt(r)
        return mat.to(device=device, dtype=dtype)
    vec = torch.randn(shape, generator=gen, dtype=torch.float32)
    return vec.to(device=device, dtype=dtype)


def eggroll_step_on_params(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_state: dict[str, torch.Tensor],
    pair_seeds: list[int],
    fitness_pos: list[float],
    fitness_neg: list[float],
    rank: int,
    sigma: float,
    lr: float,
    max_update_norm: float = 0.05,
) -> dict[str, float]:
    """Apply one antithetic EGGROLL update in-place and refresh base_state."""
    all_f = fitness_pos + fitness_neg
    mean_f = sum(all_f) / max(len(all_f), 1)
    var_f = sum((x - mean_f) ** 2 for x in all_f) / max(len(all_f), 1)
    std_f = math.sqrt(var_f)

    if std_f < 1e-6:
        # Flat fitness across population: restore base weights and skip update
        for name, p in named_params:
            p.data.copy_(base_state[name])
        return {"mean_f": mean_f, "std_f": std_f, "skipped": 1.0, "update_norm": 0.0}

    z_pos = [(f - mean_f) / (std_f + 1e-8) for f in fitness_pos]
    z_neg = [(f - mean_f) / (std_f + 1e-8) for f in fitness_neg]
    pop_size = 2 * len(pair_seeds)
    total_sq_norm = 0.0

    with torch.no_grad():
        for p_idx, (name, p) in enumerate(named_params):
            accum = torch.zeros_like(base_state[name], dtype=torch.float32)
            for k, pair_seed in enumerate(pair_seeds):
                diff_z = z_pos[k] - z_neg[k]
                if abs(diff_z) < 1e-8:
                    continue
                e_k = sample_low_rank_perturbation(
                    tuple(p.shape),
                    rank=rank,
                    seed=pair_seed + p_idx * 10007,
                    device=p.device,
                    dtype=torch.float32,
                )
                accum.add_(e_k, alpha=diff_z)

            step = accum * (lr / pop_size)
            step_norm = float(step.norm().item())
            if step_norm > max_update_norm:
                step.mul_(max_update_norm / (step_norm + 1e-8))
                step_norm = max_update_norm
            total_sq_norm += step_norm * step_norm

            new_w = base_state[name].float() + step
            base_state[name].copy_(new_w.to(dtype=p.dtype))
            p.data.copy_(base_state[name])

    return {
        "mean_f": mean_f,
        "std_f": std_f,
        "skipped": 0.0,
        "update_norm": math.sqrt(total_sq_norm),
    }


def apply_antithetic_perturbation(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_state: dict[str, torch.Tensor],
    pair_seed: int,
    sign: float,
    rank: int,
    sigma: float,
) -> None:
    """Set each parameter to base_state + sign * sigma * E_k (exact, zero BF16 drift)."""
    with torch.no_grad():
        for p_idx, (name, p) in enumerate(named_params):
            e_k = sample_low_rank_perturbation(
                tuple(p.shape),
                rank=rank,
                seed=pair_seed + p_idx * 10007,
                device=p.device,
                dtype=torch.float32,
            )
            perturbed = base_state[name].float() + (sign * sigma) * e_k
            p.data.copy_(perturbed.to(dtype=p.dtype))


def generate_batch(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
) -> list[str]:
    prompts = []
    for row in rows:
        roster = resolve_roster(row.get("roster_name", "id"))
        msgs = [{"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}] + [
            message for message in row["messages"] if message["role"] != "system"
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
    tokenizer.padding_side = orig_padding_side

    input_len = enc["input_ids"].shape[1]
    if input_len > 2048:
        raise ValueError("EGGROLL prompt exceeds 2048 tokens; refusing silent truncation")
    with torch.inference_mode():
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            use_cache=False,
            do_sample=OFFICIAL_SAMPLING["do_sample"],
            temperature=OFFICIAL_SAMPLING["temperature"],
            top_k=OFFICIAL_SAMPLING["top_k"],
            repetition_penalty=OFFICIAL_SAMPLING["repetition_penalty"],
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    texts = []
    for i in range(len(rows)):
        gen_ids = out_ids[i][input_len:]
        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        texts.append(restore_prefilled_think(prompts[i], generated_text))
    return texts


def evaluate_population_member(
    model: Any,
    tokenizer: Any,
    batch_rows: list[dict[str, Any]],
    judge_client: LlamaServerClient | None,
    max_new_tokens: int,
    det_weight: float,
    judge_weight: float,
) -> dict[str, float]:
    outputs = generate_batch(model, tokenizer, batch_rows, max_new_tokens=max_new_tokens)
    totals, dets, xs, ys, zs = [], [], [], [], []
    for row, raw in zip(batch_rows, outputs):
        res = hybrid_fitness(
            raw_output=raw,
            user_messages=row["messages"],
            gold=row["gold"],
            roster_name=row.get("roster_name", "id"),
            judge_client=judge_client,
            det_weight=det_weight,
            judge_weight=judge_weight,
        )
        totals.append(res["total"])
        dets.append(res["det"])
        xs.append(res["x"])
        ys.append(res["y"])
        zs.append(res["z"])
    n = max(len(totals), 1)
    return {
        "total": sum(totals) / n,
        "det": sum(dets) / n,
        "x": sum(xs) / n,
        "y": sum(ys) / n,
        "z": sum(zs) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-adapter", type=Path, required=True, help="SFT LoRA adapter to evolve")
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "train_grpo_expanded.jsonl")
    parser.add_argument("--val-file", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "eggroll_judge_xyz")
    parser.add_argument("--judge-url", default="http://127.0.0.1:8081/v1", help="Inkling-2-Mini llama-server URL ('' to disable LLM judge)")
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--pop-size", type=int, default=12, help="Must be even (antithetic pairs)")
    parser.add_argument("--batch-prompts", type=int, default=4, help="Prompts evaluated per generation")
    parser.add_argument("--rank", type=int, default=4, help="EGGROLL low-rank perturbation rank r")
    parser.add_argument("--sigma", type=float, default=0.015, help="Perturbation scale")
    parser.add_argument("--lr", type=float, default=0.04, help="Evolution step size alpha")
    parser.add_argument("--det-weight", type=float, default=0.55)
    parser.add_argument("--judge-weight", type=float, default=0.45)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--val-every", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.pop_size % 2 != 0:
        raise ValueError("--pop-size must be even for antithetic sampling")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    train_rows = [json.loads(l) for l in args.train_file.open(encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in args.val_file.open(encoding="utf-8") if l.strip()]

    judge_client: LlamaServerClient | None = None
    if args.judge_url:
        judge_client = LlamaServerClient(base_url=args.judge_url, model="inkling-2-mini", timeout=120)
        if not judge_client.healthcheck():
            print(f"[warn] Judge at {args.judge_url} unreachable; falling back to deterministic-only EGGROLL!", flush=True)
            judge_client = None
        else:
            print(f"Connected to Inkling-2-Mini X/Y/Z Judge at {args.judge_url}", flush=True)

    print(f"Loading base {MODEL_ID} + SFT adapter {args.init_adapter} for EGGROLL...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
    model.eval()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not named_params:
        raise RuntimeError("No trainable LoRA parameters found in adapter!")
    base_state = {n: p.data.detach().clone() for n, p in named_params}
    total_params = sum(p.numel() for _, p in named_params)
    print(f"EGGROLL evolving {len(named_params)} LoRA tensors ({total_params:,} params) | pop={args.pop_size}, r={args.rank}, sigma={args.sigma}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "eggroll_history.jsonl"
    best_val_score = -1.0
    n_pairs = args.pop_size // 2

    for gen in range(1, args.generations + 1):
        t0 = time.perf_counter()
        batch_rows = rng.sample(train_rows, k=min(args.batch_prompts, len(train_rows)))
        pair_seeds = [args.seed * 100000 + gen * 1000 + k for k in range(n_pairs)]

        f_pos, f_neg = [], []
        dets, xs, ys, zs = [], [], [], []

        for k, p_seed in enumerate(pair_seeds):
            # +E_k
            apply_antithetic_perturbation(named_params, base_state, p_seed, +1.0, args.rank, args.sigma)
            res_p = evaluate_population_member(
                model, tokenizer, batch_rows, judge_client, args.max_new_tokens, args.det_weight, args.judge_weight
            )
            f_pos.append(res_p["total"])
            dets.append(res_p["det"])
            xs.append(res_p["x"])
            ys.append(res_p["y"])
            zs.append(res_p["z"])

            # -E_k
            apply_antithetic_perturbation(named_params, base_state, p_seed, -1.0, args.rank, args.sigma)
            res_n = evaluate_population_member(
                model, tokenizer, batch_rows, judge_client, args.max_new_tokens, args.det_weight, args.judge_weight
            )
            f_neg.append(res_n["total"])
            dets.append(res_n["det"])
            xs.append(res_n["x"])
            ys.append(res_n["y"])
            zs.append(res_n["z"])

        stats = eggroll_step_on_params(
            named_params=named_params,
            base_state=base_state,
            pair_seeds=pair_seeds,
            fitness_pos=f_pos,
            fitness_neg=f_neg,
            rank=args.rank,
            sigma=args.sigma,
            lr=args.lr,
        )
        elapsed = time.perf_counter() - t0
        all_f = f_pos + f_neg
        rec = {
            "gen": gen,
            "mean_fit": round(stats["mean_f"], 4),
            "max_fit": round(max(all_f), 4),
            "std_fit": round(stats["std_f"], 4),
            "det_mean": round(sum(dets) / len(dets), 4),
            "x_mean": round(sum(xs) / len(xs), 4),
            "y_mean": round(sum(ys) / len(ys), 4),
            "z_mean": round(sum(zs) / len(zs), 4),
            "update_norm": round(stats["update_norm"], 5),
            "skipped": int(stats["skipped"]),
            "sec": round(elapsed, 2),
        }

        if gen % args.val_every == 0 or gen == args.generations:
            val_subset = val_rows[:16]
            val_res = evaluate_population_member(
                model, tokenizer, val_subset, judge_client, args.max_new_tokens, args.det_weight, args.judge_weight
            )
            rec["val_fit"] = round(val_res["total"], 4)
            rec["val_det"] = round(val_res["det"], 4)
            if val_res["total"] > best_val_score:
                best_val_score = val_res["total"]
                best_dir = args.output_dir / "best"
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                rec["new_best"] = True

        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec) + "\n")

        print(
            f"[EGGROLL gen {gen:03d}/{args.generations}] fit={rec['mean_fit']:.4f} (max={rec['max_fit']:.4f}) "
            f"det={rec['det_mean']:.3f} X={rec['x_mean']:.2f} Y={rec['y_mean']:.2f} Z={rec['z_mean']:.2f} "
            f"norm={rec['update_norm']:.4f} ({rec['sec']:.1f}s)",
            flush=True,
        )

    # Save final (or copy best if best beat final)
    final_dir = args.output_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved EGGROLL adapter to {final_dir} (best val_fit={best_val_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
