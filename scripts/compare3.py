"""Send the same prompt to lfm3-base, lfm3-soup-a25, and lfm3-v6-gen5 via the GPU router."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import ROSTER_ID, build_system_prompt  # noqa: E402

SYSTEM_PROMPT = build_system_prompt(ROSTER_ID)
MODELS = ["lfm3-base", "lfm3-soup-a25", "lfm3-v6-gen5"]


def query_model(
    base_url: str,
    model: str,
    user_prompt: str,
    *,
    use_orchestrator_prompt: bool,
    max_tokens: int,
) -> dict:
    messages = []
    if use_orchestrator_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_prompt})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.1,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    timings = data.get("timings") or {}
    return {
        "model": model,
        "wall_s": dt,
        "tok_s": float(timings.get("predicted_per_second") or 0.0),
        "pred_n": int(timings.get("predicted_n") or 0),
        "reasoning": (msg.get("reasoning_content") or "").strip(),
        "content": (msg.get("content") or "").strip(),
    }


def run_once(args: argparse.Namespace, prompt: str) -> None:
    print(f"\nPROMPT: {prompt}")
    print("=" * 78)
    for model in MODELS:
        res = query_model(
            args.url,
            model,
            prompt,
            use_orchestrator_prompt=not args.raw,
            max_tokens=args.max_tokens,
        )
        print(
            f"\n[{model}]  {res['wall_s']:.2f}s | {res['tok_s']:.1f} tok/s | {res['pred_n']} tok"
        )
        print("-" * 78)
        if args.show_think and res["reasoning"]:
            think_preview = res["reasoning"]
            if len(think_preview) > 500:
                think_preview = think_preview[:500] + " ..."
            print(f"<think> {think_preview} </think>")
        print(res["content"] or "(sem content — esgotou max_tokens no <think>)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="*", help="Prompt to compare across all 3 models")
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1")
    parser.add_argument("--raw", action="store_true", help="Do not inject the orchestrator SYSTEM_PROMPT")
    parser.add_argument("--show-think", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if args.interactive or not args.prompt:
        print("Modo interativo 3-way (lfm3-base vs lfm3-soup-a25 vs lfm3-v6-gen5). Ctrl+C ou 'sair' para encerrar.")
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in {"sair", "exit", "quit"}:
                break
            run_once(args, line)
    else:
        run_once(args, " ".join(args.prompt))


if __name__ == "__main__":
    main()
