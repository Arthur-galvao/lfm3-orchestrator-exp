"""Immutable evaluation harness for LFM3-1.7B orchestrator runs + atomic results.tsv logger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import (  # noqa: E402
    MODEL_ID,
    OFFICIAL_SAMPLING,
    ROSTER_ID,
    ROSTER_OOD,
    build_system_prompt,
)
from src.rewards import score_prediction  # noqa: E402

RESULTS_TSV = ROOT / "results.tsv"
TSV_HEADER = [
    "timestamp_utc",
    "run_id",
    "split",
    "n",
    "composite",
    "format_valid",
    "mode_acc",
    "over_asking_rate",
    "premature_dispatch_rate",
    "routing_score",
    "parallel_score",
    "question_score",
    "brief_score",
    "avg_think_tokens",
    "avg_answer_tokens",
    "sec_per_sample",
    "adapter",
    "few_shot",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_results_tsv(row: dict[str, Any]) -> None:
    exists = RESULTS_TSV.exists()
    with RESULTS_TSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TSV_HEADER, delimiter="\t")
        if not exists:
            w.writeheader()
        w.writerow(row)


def mean_non_none(vals: list[float | None]) -> float:
    clean = [v for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else 0.0


def evaluate_split(
    model: Any,
    tokenizer: Any,
    split_name: str,
    rows: list[dict[str, Any]],
    few_shot: bool,
    max_new_tokens: int,
    out_jsonl: Path,
    run_id: str,
    adapter_label: str,
    use_cache: bool = True,
    seed: int = 42,
    resume: bool = False,
) -> dict[str, Any]:
    import torch

    roster = ROSTER_OOD if split_name == "ood" else ROSTER_ID
    sys_prompt = build_system_prompt(roster=roster, few_shot=few_shot)

    previous = load_jsonl(out_jsonl) if resume else []
    if len(previous) > len(rows) or any(item['id'] != row['id'] for item, row in zip(previous, rows)):
        raise ValueError('Saved outputs do not match the evaluation input order')
    scores = [score_prediction(item['raw_text'], row['gold'], roster=roster)
              for item, row in zip(previous, rows)]
    previous_seconds = sum(item['generation_seconds'] for item in previous)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with out_jsonl.open('a' if resume else 'w', encoding='utf-8') as fout:
        for idx, row in enumerate(rows[len(previous):], start=len(previous) + 1):
            sample_start = time.perf_counter()
            torch.manual_seed(seed + idx - 1)
            msgs = [{"role": "system", "content": sys_prompt}] + [
                m for m in row["messages"] if m["role"] != "system"
            ]
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    use_cache=use_cache,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    **OFFICIAL_SAMPLING,
                )
            new_tokens = gen_ids[0][inputs["input_ids"].shape[-1] :]
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            if prompt_text.rstrip().endswith("<think>") and not raw_text.lstrip().startswith("<think>"):
                raw_text = "<think>" + raw_text

            sc = score_prediction(raw_text, row["gold"], roster=roster)
            scores.append(sc)

            fout.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "archetype": row["archetype"],
                        "lang": row["lang"],
                        "expected_mode": row["gold"]["expected_mode"],
                        "composite": sc.composite,
                        "format_valid": sc.format_valid,
                        "mode_correct": sc.mode_correct,
                        "over_asking": sc.over_asking,
                        "premature_dispatch": sc.premature_dispatch,
                        "routing_score": sc.routing_score,
                        "question_score": sc.question_score,
                        "brief_score": sc.brief_score,
                        "think_tokens": sc.think_tokens,
                        "schema_errors": sc.parsed.schema_errors,
                        "generation_seconds": time.perf_counter() - sample_start,
                        "raw_text": raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fout.flush()
            if idx % 20 == 0 or idx == len(rows):
                avg_c = sum(s.composite for s in scores) / len(scores)
                print(f"[{run_id}/{split_name}] {idx}/{len(rows)} | avg_composite={avg_c:.4f}", flush=True)

    elapsed = previous_seconds + time.perf_counter() - t0
    n = len(scores)
    n_dispatch_gold = sum(1 for r in rows if r["gold"]["expected_mode"] == "dispatch")
    n_clarify_gold = sum(1 for r in rows if r["gold"]["expected_mode"] == "clarify")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "split": split_name,
        "n": n,
        "composite": round(sum(s.composite for s in scores) / n, 4),
        "format_valid": round(sum(s.format_valid for s in scores) / n, 4),
        "mode_acc": round(sum(s.mode_correct for s in scores) / n, 4),
        "over_asking_rate": round(sum(s.over_asking for s in scores) / max(1, n_dispatch_gold), 4),
        "premature_dispatch_rate": round(sum(s.premature_dispatch for s in scores) / max(1, n_clarify_gold), 4),
        "routing_score": mean_non_none([s.routing_score for s in scores]),
        "parallel_score": mean_non_none([s.parallel_score for s in scores]),
        "question_score": mean_non_none([s.question_score for s in scores]),
        "brief_score": mean_non_none([s.brief_score for s in scores]),
        "avg_think_tokens": round(sum(s.think_tokens for s in scores) / n, 1),
        "avg_answer_tokens": round(sum(s.answer_tokens for s in scores) / n, 1),
        "sec_per_sample": round(elapsed / max(1, n), 2),
        "adapter": adapter_label,
        "few_shot": str(few_shot),
    }
    append_results_tsv(summary)
    print(f"=== SUMMARY {run_id} ({split_name}) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--adapter", default=None, help="Path to PEFT LoRA adapter dir")
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["id", "ood"], choices=["val", "id", "ood"])
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full split")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--disable-cache", action="store_true", help="Disable generation cache for compatibility diagnostics")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--metrics-table", default=None, help="Optional Qualia comparison table name")
    parser.add_argument("--resume", action="store_true", help="Resume matching, previously interrupted outputs")
    args = parser.parse_args()

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    print(f"Loading {args.model_id} in bfloat16 (trust_remote_code=True)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter:
        print(f"Loading LoRA adapter from {args.adapter}...")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    split_files = {
        "val": ROOT / "data" / "val.jsonl",
        "id": ROOT / "data" / "eval_immutable_id.jsonl",
        "ood": ROOT / "data" / "eval_immutable_ood.jsonl",
    }

    for sp in args.splits:
        rows = load_jsonl(split_files[sp])
        if args.max_samples > 0:
            rows = rows[: args.max_samples]
        out_jsonl = ROOT / "outputs" / f"eval_{args.run_id}_{sp}.jsonl"
        meta_path = out_jsonl.with_suffix('.meta.json')
        sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        manifest = {
            'model_id': args.model_id, 'model_revision': getattr(model.config, '_commit_hash', None),
            'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
            'adapter': args.adapter, 'adapter_sha256': sha(Path(args.adapter) / 'adapter_model.safetensors') if args.adapter else None,
            'input_sha256': sha(split_files[sp]), 'n': len(rows), 'run_id': args.run_id, 'split': sp,
            'few_shot': args.few_shot, 'seed': args.seed, 'max_new_tokens': args.max_new_tokens,
            'use_cache': not args.disable_cache, 'evaluator_sha256': sha(__file__),
            'contract_sha256': sha(ROOT / 'src' / 'contract.py'), 'rewards_sha256': sha(ROOT / 'src' / 'rewards.py'),
        }
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            if not out_jsonl.exists() or not meta_path.exists() or json.loads(meta_path.read_text()) != manifest:
                raise ValueError('Cannot resume: saved outputs or matching evaluation manifest are missing')
        else:
            if out_jsonl.exists() or meta_path.exists():
                raise FileExistsError(f'Output already exists: {out_jsonl}; use a new run ID or --resume')
            meta_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        summary = evaluate_split(
            model=model,
            tokenizer=tokenizer,
            split_name=sp,
            rows=rows,
            few_shot=args.few_shot,
            max_new_tokens=args.max_new_tokens,
            out_jsonl=out_jsonl,
            run_id=args.run_id,
            adapter_label=args.adapter or "none",
            use_cache=not args.disable_cache,
            seed=args.seed,
            resume=args.resume,
        )
        if args.metrics_table:
            import asyncio
            import qualia
            record = {
                "run": args.run_id, "split": sp, "n": int(summary["n"]),
                "composite": float(summary["composite"]), "format_valid": float(summary["format_valid"]),
                "mode_acc": float(summary["mode_acc"]), "over_asking_rate": float(summary["over_asking_rate"]),
                "seed": args.seed, "max_new_tokens": args.max_new_tokens,
                "few_shot": args.few_shot, "use_cache": not args.disable_cache,
            }
            table = qualia.table(args.metrics_table, title="Orchestrator evaluation")
            receipt = asyncio.run(table.write([record], row_ids=[f"{args.run_id}:{sp}"]))
            print(f"Evaluation table: {receipt['table_id']}", flush=True)


if __name__ == "__main__":
    main()
