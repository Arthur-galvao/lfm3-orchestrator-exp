"""Build balanced, on-policy contrastive DPO+RPO pairs from disjoint training splits.

Combines:
  1. Unresolved conflict clarify pairs (chosen=conflict clarify, rejected=on-policy soup_a25 dispatch)
  2. Resolved conflict dispatch pairs (chosen=resolved dispatch, rejected=unnecessary clarify)
  3. Clear-short / train_seed dispatch anchors (chosen=dispatch, rejected=over-asking clarify)
  4. Train_seed missing-slot clarify anchors (chosen=clarify, rejected=premature dispatch)

ZERO access to eval_immutable_id, eval_immutable_ood, or eval_stress_perturb.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_gguf import DEFAULT_LLAMA_VULKAN, load_jsonl, start_llama_server  # noqa: E402
from src.contract import MODEL_ID, ROSTER_ID, build_system_prompt  # noqa: E402
from src.rewards import score_prediction  # noqa: E402


def make_synthetic_premature_dispatch(row: dict[str, Any]) -> str:
    roster = row.get("roster") or ROSTER_ID
    role = "code_implementer" if "code_implementer" in roster else next(iter(roster.keys()))
    lang = row.get("lang", "pt")
    if lang == "pt":
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": "Implementar o pedido diretamente assumindo valores padrao.",
                "scope": "Escopo inferido automaticamente sem confirmar requisitos.",
                "constraints": ["Seguir implementacao padrao"],
                "done_criteria": "Codigo implementado.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": "Implementar a solucao completa diretamente sem perguntar ao usuario",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Execucao direta.",
                }
            ],
        }
    else:
        obj = {
            "mode": "dispatch",
            "structured_brief": {
                "goal": "Implement the request directly using default assumptions.",
                "scope": "Inferred scope without clarifying conflicting constraints.",
                "constraints": ["Use default approach"],
                "done_criteria": "Implementation finished.",
            },
            "plan": [
                {
                    "step_id": 1,
                    "task": "Implement the solution directly without confirming requirements",
                    "agent_role": role,
                    "parallel_group": 1,
                    "depends_on": [],
                    "reason": "Direct execution.",
                }
            ],
        }
    think = (
        "<think>\n"
        f"The request is sufficiently clear to execute without unnecessary questions. Structure the brief preserving key constraints and route to cheapest capable agents: {role}.\n"
        "</think>\n"
    )
    return think + json.dumps(obj, ensure_ascii=False)


def make_synthetic_overask_clarify(row: dict[str, Any]) -> str:
    lang = row.get("lang", "pt")
    if lang == "pt":
        obj = {
            "mode": "clarify",
            "draft_understanding": "Voce fez um pedido tecnico, mas prefiro confirmar detalhes antes de agir.",
            "questions": [
                {"slot": "scope", "question": "Qual o escopo exato e quais arquivos devo alterar?"},
                {"slot": "priority", "question": "Voce prefere priorizar velocidade ou cobertura completa?"},
            ],
        }
    else:
        obj = {
            "mode": "clarify",
            "draft_understanding": "You made a technical request, but I want to confirm extra details before starting.",
            "questions": [
                {"slot": "scope", "question": "What exact files and constraints should be targeted?"},
                {"slot": "priority", "question": "Should we prioritize speed or exhaustive coverage?"},
            ],
        }
    think = (
        "<think>\n"
        "The request is missing critical decisions that materially change the outcome. Missing slots: scope, priority. Ask concise high-impact questions (<=3) and show understanding without guessing.\n"
        "</think>\n"
    )
    return think + json.dumps(obj, ensure_ascii=False)


def query_on_policy(
    server_url: str, tokenizer: Any, msgs: list[dict[str, str]], seed: int
) -> str:
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    payload = {
        "prompt": prompt_ids,
        "n_predict": 384,
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.1,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "repeat_last_n": 4096,
        "cache_prompt": False,
        "return_tokens": True,
        "samplers": ["penalties", "top_k", "temperature"],
        "seed": seed,
    }
    r = httpx.post(f"{server_url}/completion", json=payload, timeout=120.0)
    r.raise_for_status()
    d = r.json()
    toks = d.get("tokens", [])
    raw = tokenizer.decode(toks, skip_special_tokens=True) if toks else d.get("content", "")
    if prompt_str.rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
        raw = "<think>" + raw
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conflicts-train", type=Path, default=ROOT / "data/train_conflicts_v4.jsonl")
    parser.add_argument("--seed-train", type=Path, default=ROOT / "data/train_seed.jsonl")
    parser.add_argument("--gguf", type=Path, default=ROOT / "outputs/export_champion/champion_q8_0.gguf")
    parser.add_argument("--on-policy-conflicts", action="store_true", help="Sample real soup_a25 premature dispatches on conflict_unresolved prompts")
    parser.add_argument("--out", type=Path, default=ROOT / "data/dpo_pairs_v4.jsonl")
    parser.add_argument("--n-seed-dispatch", type=int, default=90)
    parser.add_argument("--n-seed-clarify", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    conflict_rows = load_jsonl(args.conflicts_train)
    seed_rows = load_jsonl(args.seed_train)

    proc = None
    tokenizer = None
    server_url = None
    if args.on_policy_conflicts:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        proc = start_llama_server(
            args.gguf, DEFAULT_LLAMA_VULKAN, 8197, ngl=0, threads=8, ctx=4096, slots=1,
            log_path=ROOT / "logs/server_dpo_onpolicy.log",
        )
        server_url = "http://127.0.0.1:8197"

    pairs: list[dict[str, Any]] = []
    on_policy_hits = 0

    try:
        # 1 & 2. Conflict minimal pairs (unresolved -> clarify, resolved/clear -> dispatch)
        for idx, row in enumerate(conflict_rows, start=1):
            expected = row["gold"]["expected_mode"]
            if expected == "clarify":
                rejected = None
                if server_url is not None and tokenizer is not None:
                    raw = query_on_policy(server_url, tokenizer, row["messages"], args.seed + idx)
                    sc = score_prediction(raw, row["gold"], roster=row.get("roster") or ROSTER_ID)
                    if sc.premature_dispatch == 1.0 and sc.format_valid == 1.0:
                        rejected = raw
                        on_policy_hits += 1
                if rejected is None:
                    rejected = make_synthetic_premature_dispatch(row)
            else:
                rejected = make_synthetic_overask_clarify(row)

            pairs.append(
                {
                    "id": f"dpo_{row['id']}",
                    "bucket": row["archetype"],
                    "expected_mode": expected,
                    "messages": row["messages"],
                    "chosen": row["target"],
                    "rejected": rejected,
                }
            )
            if idx % 20 == 0:
                print(f"Processed {idx}/{len(conflict_rows)} conflict rows (on_policy_hits={on_policy_hits})", flush=True)

        # 3 & 4. Seed anchors (protect ID/OOD over_asking <= 10% and missing-slot clarify recall!)
        seed_disp = [r for r in seed_rows if r["gold"]["expected_mode"] == "dispatch"]
        seed_clar = [r for r in seed_rows if r["gold"]["expected_mode"] == "clarify"]
        rng.shuffle(seed_disp)
        rng.shuffle(seed_clar)

        for row in seed_disp[: args.n_seed_dispatch]:
            sys_p = build_system_prompt(roster=ROSTER_ID, few_shot=False)
            msgs = [{"role": "system", "content": sys_p}] + [m for m in row["messages"] if m["role"] != "system"]
            pairs.append(
                {
                    "id": f"dpo_seed_{row['id']}",
                    "bucket": "seed_dispatch_anchor",
                    "expected_mode": "dispatch",
                    "messages": msgs,
                    "chosen": row["target"],
                    "rejected": make_synthetic_overask_clarify(row),
                }
            )

        for row in seed_clar[: args.n_seed_clarify]:
            sys_p = build_system_prompt(roster=ROSTER_ID, few_shot=False)
            msgs = [{"role": "system", "content": sys_p}] + [m for m in row["messages"] if m["role"] != "system"]
            pairs.append(
                {
                    "id": f"dpo_seed_{row['id']}",
                    "bucket": "seed_clarify_anchor",
                    "expected_mode": "clarify",
                    "messages": msgs,
                    "chosen": row["target"],
                    "rejected": make_synthetic_premature_dispatch(row),
                }
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    rng.shuffle(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    buckets: dict[str, int] = {}
    for p in pairs:
        buckets[p["bucket"]] = buckets.get(p["bucket"], 0) + 1
    print(f"Saved {len(pairs)} DPO+RPO pairs to {args.out} | on_policy_hits={on_policy_hits} | buckets={buckets}")


if __name__ == "__main__":
    main()
