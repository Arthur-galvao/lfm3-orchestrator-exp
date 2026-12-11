"""Daily-driver local CLI orchestrator powered by LFM3-1.7B via llama-server.

Usage:
  python scripts/orch.py "acha todos os callers de parse_config em src/ e adiciona teste"
  python scripts/orch.py --json "quero fazer um bot mas n sei se uso python ou rust"
  python scripts/orch.py --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import (  # noqa: E402
    MODEL_ID,
    ROSTER_ID,
    build_system_prompt,
    parse_model_output,
)


def query_orchestrator(
    prompt_text: str,
    server_url: str,
    tokenizer: Any,
    roster: dict[str, dict[str, Any]] = ROSTER_ID,
    max_new_tokens: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    sys_prompt = build_system_prompt(roster=roster, few_shot=False)
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": prompt_text},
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
    t0 = time.perf_counter()
    r = httpx.post(f"{server_url.rstrip('/')}/completion", json=payload, timeout=180.0)
    r.raise_for_status()
    elapsed = time.perf_counter() - t0
    d = r.json()
    toks = d.get("tokens", [])
    raw = tokenizer.decode(toks, skip_special_tokens=True) if toks else d.get("content", "")
    if rendered.rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
        raw = "<think>" + raw
    parsed = parse_model_output(raw, roster=roster)
    tim = d.get("timings", {})
    return {
        "parsed": parsed,
        "raw_text": raw,
        "elapsed_s": round(elapsed, 2),
        "tg_tps": round(float(tim.get("predicted_per_second") or 0.0), 1),
        "predicted_n": int(tim.get("predicted_n") or 0),
    }


def render_pretty(res: dict[str, Any], show_think: bool = False) -> None:
    parsed = res["parsed"]
    meta = f"[{res['elapsed_s']}s | {res['tg_tps']} tok/s | {res['predicted_n']} tok]"
    if not parsed.json_valid or parsed.parsed_json is None:
        print(f"ERRO DE CONTRATO {meta}: {parsed.schema_errors}")
        print(res["raw_text"])
        return

    obj = parsed.parsed_json
    mode = obj.get("mode", "?")
    print(f"\n=== MODE: {mode.upper()} {meta} ===")
    if show_think and parsed.think_text:
        print(f"  <think> {parsed.think_text}")

    if mode == "clarify":
        print(f"Entendimento: {obj.get('draft_understanding', '')}")
        print("Perguntas:")
        for i, q in enumerate(obj.get("questions", []), start=1):
            if isinstance(q, dict):
                print(f"  {i}. [{q.get('slot', '?')}] {q.get('question', '')}")
            else:
                print(f"  {i}. {q}")
    else:
        b = obj.get("structured_brief", {})
        print(f"Objetivo: {b.get('goal', '')}")
        print(f"Escopo:   {b.get('scope', '')}")
        if b.get("constraints"):
            print("Restricoes: " + "; ".join(str(c) for c in b["constraints"]))
        print(f"Criterio de pronto: {b.get('done_criteria', '')}")
        print("Plano:")
        for step in obj.get("plan", []):
            deps = step.get("depends_on") or []
            dep_str = f" (deps={deps})" if deps else ""
            print(
                f"  {step.get('step_id')}. [grp {step.get('parallel_group')} | {step.get('agent_role')}]{dep_str} "
                f"{step.get('task')}"
            )
    if parsed.schema_errors:
        print(f"Avisos de schema: {parsed.schema_errors}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="*", help="User request to orchestrate")
    parser.add_argument("--server-url", default="http://127.0.0.1:8181")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print strict JSON output")
    parser.add_argument("--show-think", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    # Check server health quickly
    try:
        hr = httpx.get(f"{args.server_url.rstrip('/')}/health", timeout=3.0)
        if hr.status_code != 200:
            raise RuntimeError(f"HTTP {hr.status_code}")
    except Exception as exc:
        print(
            f"Servidor LFM3 nao respondeu em {args.server_url} ({exc}).\n"
            r"Suba antes com: .\start-lfm3-orchestrator.ps1",
            file=sys.stderr,
        )
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    def handle_one(text: str) -> None:
        res = query_orchestrator(text, args.server_url, tokenizer, seed=args.seed)
        if args.as_json:
            out = {
                "valid": res["parsed"].schema_valid,
                "errors": res["parsed"].schema_errors,
                "result": res["parsed"].parsed_json,
                "metrics": {
                    "elapsed_s": res["elapsed_s"],
                    "tg_tps": res["tg_tps"],
                    "predicted_n": res["predicted_n"],
                },
            }
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            render_pretty(res, show_think=args.show_think)

    if args.interactive or not args.prompt:
        print("LFM3-1.7B Orchestrator CLI (Ctrl+C ou 'sair' para encerrar)")
        while True:
            try:
                line = input("\nPedido> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line.lower() in {"sair", "exit", "quit"}:
                break
            handle_one(line)
    else:
        handle_one(" ".join(args.prompt))


if __name__ == "__main__":
    main()
