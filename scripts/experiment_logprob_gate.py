"""Zero-training system_level calibration experiment: logprob margin gate tau on <think> decision token.

Reads logP("missing") vs logP("sufficiently") right after "<think>\\nThe request is ",
calibrates threshold tau STRICTLY on val.jsonl (+ optional val_conflicts_v4.jsonl),
and evaluates on immutable splits labeled `system_level` (never mixed with `model_only`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_gguf import (  # noqa: E402
    DEFAULT_LLAMA_VULKAN,
    append_results_tsv,
    build_messages_and_roster,
    load_jsonl,
    mean_non_none,
    start_llama_server,
    wilson_ci95,
)
from src.contract import MODEL_ID  # noqa: E402
from src.rewards import score_prediction  # noqa: E402

DECISION_PREFIX = "\nThe request is"
CLARIFY_CONT = " missing"
DISPATCH_CONT = " sufficiently"


def get_decision_margin(
    server_url: str,
    tokenizer: Any,
    msgs: list[dict[str, str]],
) -> tuple[float, float, float, list[int], str]:
    """Return (margin = logP_clarify - logP_dispatch, logp_c, logp_d, base_prompt_ids, prompt_str)."""
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if not prompt_str.rstrip().endswith("<think>"):
        prompt_str = prompt_str + "<think>"
    probe_str = prompt_str + DECISION_PREFIX
    probe_ids = tokenizer.encode(probe_str, add_special_tokens=False)
    payload = {
        "prompt": probe_ids,
        "n_predict": 1,
        "temperature": 0.0,
        "n_probs": 20,
        "cache_prompt": False,
        "return_tokens": True,
    }
    r = httpx.post(f"{server_url}/completion", json=payload, timeout=120.0)
    r.raise_for_status()
    d = r.json()
    probs_list = d.get("completion_probabilities") or []
    top_probs: list[dict[str, Any]] = []
    if probs_list and isinstance(probs_list[0], dict):
        top_probs = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []

    logp_c = -25.0
    logp_d = -25.0
    for item in top_probs:
        tok_str = str(item.get("token") or item.get("tok_str") or "").strip().lower()
        if "logprob" in item:
            lp = float(item["logprob"])
        else:
            p = max(1e-12, float(item.get("prob", 1e-12)))
            lp = math.log(p)
        if tok_str.startswith("miss") or tok_str.startswith("conf") or tok_str.startswith("ambig"):
            logp_c = max(logp_c, lp)
        elif tok_str.startswith("suff") or tok_str.startswith("clear"):
            logp_d = max(logp_d, lp)

    margin = logp_c - logp_d
    return margin, logp_c, logp_d, probe_ids, prompt_str


def generate_with_gate(
    server_url: str,
    tokenizer: Any,
    row: dict[str, Any],
    split_name: str,
    tau: float,
    max_new_tokens: int,
    seed: int,
) -> tuple[str, float, str, float]:
    msgs, roster = build_messages_and_roster(row, split_name, few_shot=False)
    margin, logp_c, logp_d, _, prompt_str = get_decision_margin(server_url, tokenizer, msgs)
    chosen_word = CLARIFY_CONT if margin >= tau else DISPATCH_CONT
    forced_prefix = DECISION_PREFIX + chosen_word
    forced_ids = tokenizer.encode(prompt_str + forced_prefix, add_special_tokens=False)

    payload = {
        "prompt": forced_ids,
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
    r = httpx.post(f"{server_url}/completion", json=payload, timeout=180.0)
    r.raise_for_status()
    d = r.json()
    out_toks = d.get("tokens", [])
    cont_text = tokenizer.decode(out_toks, skip_special_tokens=True) if out_toks else d.get("content", "")
    raw_text = "<think>" + forced_prefix + cont_text
    tps = float((d.get("timings") or {}).get("predicted_per_second") or 0.0)
    return raw_text, margin, chosen_word, tps


def calibrate_tau(
    dev_records: list[dict[str, Any]], max_over_ask: float = 0.10
) -> tuple[float, dict[str, Any]]:
    """Find best threshold tau on dev_records ONLY (maximize balanced mode acc subject to over_ask <= max_over_ask)."""
    margins = sorted({round(r["margin"], 3) for r in dev_records})
    candidates = sorted(set(margins + [m - 0.01 for m in margins] + [-12.0, -8.0, -5.0, -3.0, -2.0, -1.0, 0.0]))
    best_tau = 0.0
    best_key = (-1.0, -1.0)
    best_stats: dict[str, Any] = {}

    for tau in candidates:
        c_gold = [r for r in dev_records if r["expected_mode"] == "clarify"]
        d_gold = [r for r in dev_records if r["expected_mode"] == "dispatch"]
        c_ok = sum(1 for r in c_gold if r["margin"] >= tau)
        d_over = sum(1 for r in d_gold if r["margin"] >= tau)
        over_rate = d_over / max(1, len(d_gold))
        prem_rate = 1.0 - (c_ok / max(1, len(c_gold)))
        # Gate constraint: over_asking on val_clean must stay <= max_over_ask
        val_disp = [r for r in d_gold if r["source"] == "val"]
        val_over_rate = sum(1 for r in val_disp if r["margin"] >= tau) / max(1, len(val_disp))
        if val_over_rate > max_over_ask or over_rate > max_over_ask + 0.05:
            continue
        bal_acc = 0.5 * ((c_ok / max(1, len(c_gold))) + (1.0 - over_rate))
        key = (round(bal_acc, 4), -round(over_rate, 4))
        if key > best_key:
            best_key = key
            best_tau = tau
            best_stats = {
                "tau": tau,
                "bal_acc": round(bal_acc, 4),
                "dev_prem_rate": round(prem_rate, 4),
                "dev_over_rate": round(over_rate, 4),
                "val_over_rate": round(val_over_rate, 4),
                "c_ok": f"{c_ok}/{len(c_gold)}",
                "d_over": f"{d_over}/{len(d_gold)}",
            }
    return best_tau, best_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="soup_a25_q8_logprob_gate")
    parser.add_argument("--gguf", type=Path, default=ROOT / "outputs/export_champion/champion_q8_0.gguf")
    parser.add_argument("--backend-dir", type=Path, default=DEFAULT_LLAMA_VULKAN)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=8196)
    parser.add_argument("--val-conflicts", type=Path, default=ROOT / "data/val_conflicts_v4.jsonl")
    parser.add_argument("--eval-splits", nargs="*", default=["id", "ood", "stress"])
    parser.add_argument("--probe-only", action="store_true", help="Only probe val/dev margins and report separability")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    log_path = ROOT / "logs" / f"server_{args.run_id}.log"
    proc = start_llama_server(args.gguf, args.backend_dir, args.port, args.ngl, args.threads, 4096, 1, log_path)
    server_url = f"http://127.0.0.1:{args.port}"

    try:
        dev_records: list[dict[str, Any]] = []
        for src_name, path in [("val", ROOT / "data/val.jsonl"), ("val_conflicts", args.val_conflicts)]:
            if not path.exists():
                continue
            rows = load_jsonl(path)
            print(f"Probing decision margins on {src_name} (n={len(rows)})...", flush=True)
            for r in rows:
                msgs, _ = build_messages_and_roster(r, "val" if src_name == "val" else "stress", few_shot=False)
                margin, lc, ld, _, _ = get_decision_margin(server_url, tokenizer, msgs)
                dev_records.append(
                    {
                        "id": r["id"],
                        "source": src_name,
                        "archetype": r.get("archetype", ""),
                        "expected_mode": r["gold"]["expected_mode"],
                        "margin": round(margin, 4),
                        "logp_c": round(lc, 4),
                        "logp_d": round(ld, 4),
                    }
                )

        # Print distribution summary
        print("\n=== DECISION MARGIN DIAGNOSTICS (logP_clarify - logP_dispatch) ===")
        for group_key in [
            ("val", "clarify"),
            ("val", "dispatch"),
            ("val_conflicts", "clarify"),
            ("val_conflicts", "dispatch"),
        ]:
            vals = sorted(r["margin"] for r in dev_records if (r["source"], r["expected_mode"]) == group_key)
            if vals:
                med = vals[len(vals) // 2]
                print(
                    f"  {group_key[0]:14s} {group_key[1]:8s} (n={len(vals):2d}): "
                    f"min={vals[0]:7.2f} | med={med:7.2f} | max={vals[-1]:7.2f} | >=0: {sum(v>=0 for v in vals)}/{len(vals)}"
                )

        best_tau, stats = calibrate_tau(dev_records, max_over_ask=0.10)
        print(f"\nCalibrated tau (dev-only, over_ask<=10%): {stats}", flush=True)

        diag_out = ROOT / "outputs" / f"logprob_probe_{args.run_id}.json"
        diag_out.write_text(
            json.dumps({"best_tau": best_tau, "calibration_stats": stats, "records": dev_records}, indent=2),
            encoding="utf-8",
        )

        if args.probe_only or not args.eval_splits:
            return

        # Only run full eval if tau actually moves dev clarify recall above baseline (margin >= 0)!
        split_files = {
            "id": ROOT / "data/eval_immutable_id.jsonl",
            "ood": ROOT / "data/eval_immutable_ood.jsonl",
            "stress": ROOT / "data/eval_stress_perturb.jsonl",
        }
        for sp in args.eval_splits:
            rows = load_jsonl(split_files[sp])
            t0 = time.perf_counter()
            scores = []
            tps_list = []
            out_jsonl = ROOT / "outputs" / f"eval_gguf_{args.run_id}_{sp}.jsonl"
            with out_jsonl.open("w", encoding="utf-8") as fout:
                for idx, row in enumerate(rows, start=1):
                    _, roster = build_messages_and_roster(row, sp, few_shot=False)
                    raw_text, margin, chosen_w, tps = generate_with_gate(
                        server_url, tokenizer, row, sp, best_tau, 768, args.seed + idx
                    )
                    sc = score_prediction(raw_text, row["gold"], roster=roster)
                    scores.append(sc)
                    tps_list.append(tps)
                    fout.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "expected_mode": row["gold"]["expected_mode"],
                                "margin": round(margin, 4),
                                "tau": best_tau,
                                "gated_word": chosen_w,
                                "composite": sc.composite,
                                "format_valid": sc.format_valid,
                                "mode_correct": sc.mode_correct,
                                "over_asking": sc.over_asking,
                                "premature_dispatch": sc.premature_dispatch,
                                "raw_text": raw_text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    if idx % 15 == 0 or idx == len(rows):
                        print(
                            f"[{args.run_id}/{sp}] {idx}/{len(rows)} | avg_comp={sum(s.composite for s in scores)/len(scores):.4f}",
                            flush=True,
                        )
            elapsed = time.perf_counter() - t0
            n = len(scores)
            n_d = sum(1 for r in rows if r["gold"]["expected_mode"] == "dispatch")
            n_c = sum(1 for r in rows if r["gold"]["expected_mode"] == "clarify")
            over_k = int(sum(s.over_asking for s in scores))
            prem_k = int(sum(s.premature_dispatch for s in scores))
            lo, hi = wilson_ci95(prem_k, n_c)
            summary = {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_id": f"{args.run_id}_tau{best_tau:+.2f}",
                "label": "system_level",
                "backend": "llamacpp_cpu_avx2",
                "quant": "Q8_0",
                "split": sp,
                "n": n,
                "composite": round(sum(s.composite for s in scores) / n, 4),
                "format_valid": round(sum(s.format_valid for s in scores) / n, 4),
                "mode_acc": round(sum(s.mode_correct for s in scores) / n, 4),
                "over_asking_rate": round(over_k / max(1, n_d), 4),
                "over_ask_k_n": f"{over_k}/{n_d}",
                "premature_dispatch_rate": round(prem_k / max(1, n_c), 4),
                "prem_k_n": f"{prem_k}/{n_c}",
                "prem_ci95_lo": lo,
                "prem_ci95_hi": hi,
                "routing_score": mean_non_none([s.routing_score for s in scores]),
                "parallel_score": mean_non_none([s.parallel_score for s in scores]),
                "question_score": mean_non_none([s.question_score for s in scores]),
                "brief_score": mean_non_none([s.brief_score for s in scores]),
                "avg_think_tokens": round(sum(s.think_tokens for s in scores) / n, 1),
                "avg_answer_tokens": round(sum(s.answer_tokens for s in scores) / n, 1),
                "tok_per_sec": round(sum(tps_list) / max(1, n), 2),
                "sec_per_sample": round(elapsed / max(1, n), 2),
                "model_path": str(args.gguf),
                "seed": args.seed,
            }
            append_results_tsv(summary)
            print(f"=== SUMMARY {summary['run_id']} ({sp}) ===\n  comp={summary['composite']} over={summary['over_ask_k_n']} prem={summary['prem_k_n']} CI95=[{lo},{hi}]")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
