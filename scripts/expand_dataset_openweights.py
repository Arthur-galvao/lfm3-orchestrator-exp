"""Expand train_seed.jsonl on an L4 using an Apache-2.0 open-weights teacher (NO proprietary APIs).

Default backend: local llama-server serving `thinkingmachines/Inkling-2-Mini`
(`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf`, Apache-2.0, 26.4B MoE) at
`http://127.0.0.1:8081/v1`. Falls back to Hugging Face `transformers` if `--teacher-url` is empty.

Paraphrases user turns to increase linguistic diversity (70% informal PT-BR / 30% technical EN)
while strictly preserving gold labels, ambiguity slots, and required brief terms.
Never touches val or immutable eval splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rewards import _normalize  # noqa: E402
from src.teacher_judge import LlamaServerClient, strip_thinking  # noqa: E402


def paraphrase_prompt(user_text: str, lang: str, preserve_terms: list[str], variant_idx: int) -> list[dict[str, str]]:
    styles_pt = [
        "bem curto, informal, estilo mensagem rapida no chat (pode usar 'n', 'pra', 'aq', 'tbm', 'qndo')",
        "direto e objetivo como um dev explicando rapido uma ideia solta de pesquisa em IA",
        "coloquial em PT-BR com pequenos cortes de pontuacao mas mantendo todos os termos tecnicos exatos",
    ]
    styles_en = [
        "terse developer chat message, informal and direct",
        "concise AI researcher note describing a task or experiment",
        "natural engineering Slack/Discord message preserving every technical constraint",
    ]
    if lang == "pt":
        style = styles_pt[variant_idx % len(styles_pt)]
        keep_note = (
            f"Mantenha OBRIGATORIAMENTE estes termos exatos (mesma grafia): {', '.join(preserve_terms)}."
            if preserve_terms
            else ""
        )
        sys_txt = (
            f"Voce reescreve pedidos de desenvolvedores/pesquisadores de IA em PT-BR ({style}). "
            "Preserve EXATAMENTE o nivel de clareza ou ambiguidade original: NAO adicione detalhes "
            "que nao existam e NAO remova restricoes existentes. "
            f"{keep_note} Responda APENAS com o texto reescrito, sem aspas nem explicacao."
        )
    else:
        style = styles_en[variant_idx % len(styles_en)]
        keep_note = (
            f"You MUST keep these exact terms verbatim: {', '.join(preserve_terms)}."
            if preserve_terms
            else ""
        )
        sys_txt = (
            f"Rewrite this developer/AI-researcher request as a {style}. "
            "Preserve the EXACT level of clarity or ambiguity: do NOT add missing specs and do NOT "
            f"remove existing constraints. {keep_note} Reply ONLY with the rewritten request."
        )
    return [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": user_text},
    ]


def expand_via_llama_server(
    seed_rows: list[dict[str, Any]],
    teacher_url: str,
    multiplier: int,
) -> list[dict[str, Any]]:
    client = LlamaServerClient(base_url=teacher_url, model="inkling-2-mini", timeout=120)
    if not client.healthcheck():
        raise RuntimeError(f"Teacher llama-server not reachable at {teacher_url}")

    expanded: list[dict[str, Any]] = list(seed_rows)
    seen_texts: set[str] = {_normalize(r["messages"][-1]["content"]) for r in seed_rows}
    accepted = 0

    for idx, row in enumerate(seed_rows, start=1):
        orig_user = row["messages"][-1]["content"]
        preserve = row["gold"].get("brief_must_preserve", [])

        for k in range(multiplier):
            msgs = paraphrase_prompt(orig_user, row["lang"], preserve, k)
            try:
                raw = client.chat(msgs, temperature=0.9, max_tokens=512, top_p=0.95)
            except Exception as e:
                print(f"[warn] row {row['id']} k={k} failed: {e}", flush=True)
                continue
            gen = strip_thinking(raw).strip('"').strip("'").strip()
            # Take first non-empty paragraph if model echoed commentary
            if "\n\n" in gen and len(gen.split("\n\n")[0]) >= 12:
                gen = gen.split("\n\n")[0].strip()
            norm = _normalize(gen)

            if len(gen) < 12 or len(gen) > 800 or norm in seen_texts:
                continue
            if preserve and not all(_normalize(t) in norm for t in preserve):
                continue

            seen_texts.add(norm)
            new_row = json.loads(json.dumps(row))
            new_row["id"] = f"{row['id']}_ink{k}"
            new_row["messages"][-1]["content"] = gen
            expanded.append(new_row)
            accepted += 1

        if idx % 20 == 0 or idx == len(seed_rows):
            print(f"[Inkling Teacher] {idx}/{len(seed_rows)} seeds | total={len(expanded)} (+{accepted})", flush=True)

    return expanded


def expand_via_hf(
    seed_rows: list[dict[str, Any]],
    model_id: str,
    multiplier: int,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading HF fallback teacher {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    expanded: list[dict[str, Any]] = list(seed_rows)
    seen_texts: set[str] = {_normalize(r["messages"][-1]["content"]) for r in seed_rows}
    accepted = 0

    for idx, row in enumerate(seed_rows, start=1):
        orig_user = row["messages"][-1]["content"]
        preserve = row["gold"].get("brief_must_preserve", [])
        for k in range(multiplier):
            msgs = paraphrase_prompt(orig_user, row["lang"], preserve, k)
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            gen = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
            gen = strip_thinking(gen).strip('"').strip("'").strip()
            norm = _normalize(gen)
            if len(gen) < 12 or norm in seen_texts:
                continue
            if preserve and not all(_normalize(t) in norm for t in preserve):
                continue
            seen_texts.add(norm)
            new_row = json.loads(json.dumps(row))
            new_row["id"] = f"{row['id']}_exp{k}"
            new_row["messages"][-1]["content"] = gen
            expanded.append(new_row)
            accepted += 1
        if idx % 25 == 0 or idx == len(seed_rows):
            print(f"[HF Teacher] {idx}/{len(seed_rows)} seeds | total={len(expanded)} (+{accepted})", flush=True)
    return expanded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train_seed.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "train_expanded.jsonl")
    parser.add_argument(
        "--teacher-url",
        default="http://127.0.0.1:8081/v1",
        help="OpenAI-compatible llama-server URL for Inkling-2-Mini (set '' to use --model HF fallback)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Fallback HF model if --teacher-url is empty")
    parser.add_argument("--multiplier", type=int, default=3, help="Extra paraphrases per seed row")
    parser.add_argument("--max-seed-rows", type=int, default=0, help="0 = all rows")
    parser.add_argument("--factory-l4", action="store_true", help="Use resumable audited L4 data factory")
    parser.add_argument("--factory-new", type=int, default=1000, help="Number of newly accepted examples")
    parser.add_argument("--factory-seed", type=int, default=42)
    parser.add_argument("--factory-ready", type=Path, default=None, help="Marker written only after validation")
    parser.add_argument("--factory-hard-only-remaining", action="store_true", help="Freeze current non-hard quotas on resume")
    parser.add_argument("--factory-varied-prompt", action="store_true", help="Request larger wording changes")
    args = parser.parse_args()

    if args.factory_l4:
        if not args.teacher_url or args.factory_new < 1 or args.max_seed_rows:
            parser.error("L4 factory requires a teacher URL, positive new count, and all seed rows")
        from src.data_factory_l4 import factory
        factory(args.input, args.output, args.teacher_url, args.factory_new, args.factory_seed, args.factory_ready,
                hard_only_remaining=args.factory_hard_only_remaining, varied_prompt=args.factory_varied_prompt)
        return

    with args.input.open("r", encoding="utf-8") as f:
        seed_rows = [json.loads(line) for line in f if line.strip()]
    if args.max_seed_rows > 0:
        seed_rows = seed_rows[: args.max_seed_rows]

    if args.teacher_url:
        expanded = expand_via_llama_server(seed_rows, args.teacher_url, args.multiplier)
    else:
        expanded = expand_via_hf(seed_rows, args.model, args.multiplier)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in expanded:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(expanded)} examples to {args.output}")


if __name__ == "__main__":
    main()
