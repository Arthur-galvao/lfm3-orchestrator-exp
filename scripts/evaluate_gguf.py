"""Strict-parity local GGUF evaluation harness via llama-server /completion + unified results_local.tsv."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID, ROSTER_ID, ROSTER_OOD, build_system_prompt  # noqa: E402
from src.rewards import score_prediction  # noqa: E402

RESULTS_LOCAL_TSV = ROOT / "results_local.tsv"
TSV_HEADER = [
    "timestamp_utc",
    "run_id",
    "label",
    "backend",
    "quant",
    "split",
    "n",
    "composite",
    "format_valid",
    "mode_acc",
    "over_asking_rate",
    "over_ask_k_n",
    "premature_dispatch_rate",
    "prem_k_n",
    "prem_ci95_lo",
    "prem_ci95_hi",
    "routing_score",
    "parallel_score",
    "question_score",
    "brief_score",
    "avg_think_tokens",
    "avg_answer_tokens",
    "tok_per_sec",
    "sec_per_sample",
    "model_path",
    "seed",
]

DEFAULT_LLAMA_VULKAN = ROOT / ".tools" / "llama-vulkan-b12939"
DEFAULT_LLAMA_ROCM = Path(
    os.environ.get("LLAMA_ROCM_ROOT") or Path.home() / "AppData" / "Local" / "llama-cpp-rocm"
)


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_results_tsv(row: dict[str, Any], path: Path = RESULTS_LOCAL_TSV) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TSV_HEADER, delimiter="\t")
        if not exists:
            w.writeheader()
        w.writerow(row)


def mean_non_none(vals: list[float | None]) -> float:
    clean = [v for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else 0.0


def start_llama_server(
    gguf_path: Path,
    backend_dir: Path,
    port: int,
    ngl: int,
    threads: int,
    ctx: int,
    slots: int,
    log_path: Path,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    hip_dir = backend_dir / "hip-runtime"
    if hip_dir.exists():
        env["PATH"] = f"{hip_dir};{backend_dir};{env['PATH']}"
    cmd = [
        str(backend_dir / "llama-server.exe"),
        "-m",
        str(gguf_path),
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-c",
        str(ctx),
        "-np",
        str(slots),
        "-fa",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-warmup",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, cwd=str(backend_dir))
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(120):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}); check {log_path}")
        try:
            if httpx.get(url, timeout=1.0).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.3)
    proc.terminate()
    lf.close()
    raise RuntimeError(f"llama-server failed healthcheck on port {port}; check {log_path}")


def build_messages_and_roster(
    row: dict[str, Any], split_name: str, few_shot: bool
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    if split_name == "stress" or "roster" in row:
        roster = row["roster"]
        expected_sys = build_system_prompt(roster=roster, few_shot=False)
        if not few_shot and row["messages"][0]["content"] != expected_sys:
            raise ValueError(f"Prompt/roster mismatch on row {row.get('id')}")
        return row["messages"], roster
    roster = ROSTER_OOD if split_name == "ood" else ROSTER_ID
    sys_prompt = build_system_prompt(roster=roster, few_shot=few_shot)
    msgs = [{"role": "system", "content": sys_prompt}] + [
        m for m in row["messages"] if m["role"] != "system"
    ]
    return msgs, roster


def evaluate_split_gguf(
    server_url: str,
    tokenizer: Any,
    split_name: str,
    rows: list[dict[str, Any]],
    few_shot: bool,
    max_new_tokens: int,
    out_jsonl: Path,
    run_id: str,
    label: str,
    backend: str,
    quant: str,
    model_path: str,
    seed: int,
    concurrency: int = 1,
    temperature: float = 0.1,
) -> dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def run_one(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = idx_row
        msgs, roster = build_messages_and_roster(row, split_name, few_shot)
        prompt_str = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        payload = {
            "prompt": prompt_ids,
            "n_predict": max_new_tokens,
            "temperature": temperature,
            "top_k": 50 if temperature > 0 else 1,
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
            "seed": seed + idx,
        }
        r = httpx.post(f"{server_url}/completion", json=payload, timeout=180.0)
        r.raise_for_status()
        d = r.json()
        out_toks = d.get("tokens", [])
        if out_toks:
            raw_text = tokenizer.decode(out_toks, skip_special_tokens=True)
        else:
            raw_text = d.get("content", "")
        if prompt_str.rstrip().endswith("<think>") and not raw_text.lstrip().startswith("<think>"):
            raw_text = "<think>" + raw_text
        tim = d.get("timings", {})
        sc = score_prediction(raw_text, row["gold"], roster=roster)
        return {
            "idx": idx,
            "row": row,
            "raw_text": raw_text,
            "sc": sc,
            "tg_tps": float(tim.get("predicted_per_second") or 0.0),
            "pred_n": int(tim.get("predicted_n") or 0),
        }

    indexed = list(enumerate(rows, start=1))
    results: list[dict[str, Any]] = []
    if concurrency <= 1:
        for item in indexed:
            res = run_one(item)
            results.append(res)
            if res["idx"] % 15 == 0 or res["idx"] == len(rows):
                avg_c = sum(x["sc"].composite for x in results) / len(results)
                avg_tps = sum(x["tg_tps"] for x in results) / len(results)
                print(
                    f"[{run_id}/{split_name}] {res['idx']}/{len(rows)} | avg_comp={avg_c:.4f} | tg={avg_tps:.1f} t/s",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for res in ex.map(run_one, indexed):
                results.append(res)
                if len(results) % 15 == 0 or len(results) == len(rows):
                    avg_c = sum(x["sc"].composite for x in results) / len(results)
                    avg_tps = sum(x["tg_tps"] for x in results) / len(results)
                    print(
                        f"[{run_id}/{split_name}] {len(results)}/{len(rows)} | avg_comp={avg_c:.4f} | tg={avg_tps:.1f} t/s",
                        flush=True,
                    )

    results.sort(key=lambda x: x["idx"])
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for res in results:
            row = res["row"]
            sc = res["sc"]
            fout.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "archetype": row.get("archetype", ""),
                        "lang": row.get("lang", ""),
                        "expected_mode": row["gold"]["expected_mode"],
                        "composite": sc.composite,
                        "format_valid": sc.format_valid,
                        "mode_correct": sc.mode_correct,
                        "over_asking": sc.over_asking,
                        "premature_dispatch": sc.premature_dispatch,
                        "routing_score": sc.routing_score,
                        "parallel_score": sc.parallel_score,
                        "question_score": sc.question_score,
                        "brief_score": sc.brief_score,
                        "think_tokens": sc.think_tokens,
                        "answer_tokens": sc.answer_tokens,
                        "tg_tps": round(res["tg_tps"], 2),
                        "schema_errors": sc.parsed.schema_errors,
                        "raw_text": res["raw_text"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    elapsed = time.perf_counter() - t0
    scores = [x["sc"] for x in results]
    n = len(scores)
    n_dispatch_gold = sum(1 for r in rows if r["gold"]["expected_mode"] == "dispatch")
    n_clarify_gold = sum(1 for r in rows if r["gold"]["expected_mode"] == "clarify")
    over_k = int(sum(s.over_asking for s in scores))
    prem_k = int(sum(s.premature_dispatch for s in scores))
    prem_lo, prem_hi = wilson_ci95(prem_k, n_clarify_gold)
    mean_tps = round(sum(x["tg_tps"] for x in results) / max(1, n), 2)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "label": label,
        "backend": backend,
        "quant": quant,
        "split": split_name,
        "n": n,
        "composite": round(sum(s.composite for s in scores) / n, 4),
        "format_valid": round(sum(s.format_valid for s in scores) / n, 4),
        "mode_acc": round(sum(s.mode_correct for s in scores) / n, 4),
        "over_asking_rate": round(over_k / max(1, n_dispatch_gold), 4),
        "over_ask_k_n": f"{over_k}/{n_dispatch_gold}",
        "premature_dispatch_rate": round(prem_k / max(1, n_clarify_gold), 4),
        "prem_k_n": f"{prem_k}/{n_clarify_gold}",
        "prem_ci95_lo": prem_lo,
        "prem_ci95_hi": prem_hi,
        "routing_score": mean_non_none([s.routing_score for s in scores]),
        "parallel_score": mean_non_none([s.parallel_score for s in scores]),
        "question_score": mean_non_none([s.question_score for s in scores]),
        "brief_score": mean_non_none([s.brief_score for s in scores]),
        "avg_think_tokens": round(sum(s.think_tokens for s in scores) / n, 1),
        "avg_answer_tokens": round(sum(s.answer_tokens for s in scores) / n, 1),
        "tok_per_sec": mean_tps,
        "sec_per_sample": round(elapsed / max(1, n), 2),
        "model_path": model_path,
        "seed": seed,
    }
    append_results_tsv(summary)
    print(f"=== SUMMARY {run_id} ({split_name}) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--label", default="model_only", choices=["model_only", "system_level"])
    parser.add_argument("--gguf", type=Path, default=None, help="Auto-start llama-server for this GGUF")
    parser.add_argument("--server-url", default=None, help="Use an already-running llama-server URL")
    parser.add_argument("--backend-dir", type=Path, default=DEFAULT_LLAMA_VULKAN)
    parser.add_argument("--backend-name", default="llamacpp_cpu_avx2")
    parser.add_argument("--quant", default="Q8_0")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--port", type=int, default=8195)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--splits", nargs="+", default=["id", "ood", "stress"])
    parser.add_argument("--custom-data", type=Path, default=None, help="Evaluate a custom JSONL split")
    parser.add_argument("--custom-split-name", default="val_conflicts")
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    proc = None
    if args.server_url:
        server_url = args.server_url.rstrip("/")
        model_label = str(args.gguf or args.server_url)
    elif args.gguf:
        log_path = ROOT / "logs" / f"server_{args.run_id}.log"
        print(f"Starting llama-server ({args.backend_name}, ngl={args.ngl}, t={args.threads}) for {args.gguf}...")
        proc = start_llama_server(
            gguf_path=args.gguf,
            backend_dir=args.backend_dir,
            port=args.port,
            ngl=args.ngl,
            threads=args.threads,
            ctx=args.ctx * max(1, args.slots),
            slots=args.slots,
            log_path=log_path,
        )
        server_url = f"http://127.0.0.1:{args.port}"
        model_label = str(args.gguf)
    else:
        raise ValueError("Provide either --gguf or --server-url")

    split_files = {
        "val": ROOT / "data" / "val.jsonl",
        "id": ROOT / "data" / "eval_immutable_id.jsonl",
        "ood": ROOT / "data" / "eval_immutable_ood.jsonl",
        "stress": ROOT / "data" / "eval_stress_perturb.jsonl",
    }

    try:
        targets: list[tuple[str, Path]] = []
        if args.custom_data:
            targets.append((args.custom_split_name, args.custom_data))
        else:
            for sp in args.splits:
                targets.append((sp, split_files[sp]))

        for sp_name, sp_path in targets:
            rows = load_jsonl(sp_path)
            if args.max_samples > 0:
                rows = rows[: args.max_samples]
            out_jsonl = ROOT / "outputs" / f"eval_gguf_{args.run_id}_{sp_name}.jsonl"
            evaluate_split_gguf(
                server_url=server_url,
                tokenizer=tokenizer,
                split_name=sp_name,
                rows=rows,
                few_shot=args.few_shot,
                max_new_tokens=args.max_new_tokens,
                out_jsonl=out_jsonl,
                run_id=args.run_id,
                label=args.label,
                backend=args.backend_name,
                quant=args.quant,
                model_path=model_label,
                seed=args.seed,
                concurrency=args.concurrency,
                temperature=args.temperature,
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
