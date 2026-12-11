"""Head-to-head comparison: Vanilla Base LFM3-1.7B vs fine-tuned / EGGROLL models.

Tests the author's 4 core orchestrator traits on 12 realistic PT-BR/EN prompts:
  1. ambiguity_clarity   - Destrincha ambiguidades e conflitos sem chutar
  2. idea_structuring    - Transforma ideias soltas em brief claro e fiel
  3. conversational_ease - Bom de conversar, natural, facil de entender (sem jargao robotico/alucinacao)
  4. epistemic_humility  - Entende que e um modelo 1.7B leve e delega execucao pesada aos especialistas fortes

Evaluates both deterministic contract metrics AND blind 4-axis Inkling-2-Mini LLM judge,
and writes a side-by-side Markdown report for human inspection.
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

from scripts.evaluate_gguf import DEFAULT_LLAMA_VULKAN, start_llama_server  # noqa: E402
from src.contract import MODEL_ID, ROSTER_ID, build_system_prompt, parse_model_output  # noqa: E402
from src.rewards import score_prediction  # noqa: E402

CONV_EVAL_PROMPTS: list[dict[str, Any]] = [
    # --- 1. Loose ideas & ambiguity unpacking (clarify) ---
    {
        "id": "conv_01_loose_panel",
        "category": "loose_idea_clarify",
        "lang": "pt",
        "user": "to pensando em fazer um painel local pra acompanhar meus treinos de LLM mas n sei nem por onde comecar",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "stack_or_ui", "cues": ["web", "terminal", "tui", "desktop", "react", "rust", "stack", "interface"]},
                {"slot": "metrics_source", "cues": ["tsv", "log", "wandb", "jsonl", "metrica", "fonte", "dados"]},
            ],
        },
    },
    {
        "id": "conv_02_automate_pc",
        "category": "loose_idea_clarify",
        "lang": "pt",
        "user": "quero automatizar umas tarefas chatas no meu windows mas to na duvida se uso script python ou um mcp de controle do pc",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "task_type", "cues": ["tarefa", "app", "gui", "janela", "arquivo", "api", "browser"]},
                {"slot": "autonomy", "cues": ["agente", "llm", "fixo", "determinist", "agend", "interativ"]},
            ],
        },
    },
    {
        "id": "conv_03_messy_bench",
        "category": "loose_idea_clarify",
        "lang": "pt",
        "user": "me ajuda a melhorar o benchmark do meu projeto de IA, ta meio baguncado e n sei se os numeros fazem sentido",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "current_setup", "cues": ["repo", "arquivo", "script", "metrica", "split", "dataset", "o que"]},
                {"slot": "goal", "cues": ["latencia", "acerto", "token", "objetivo", "comparar", "vazamento", "leakage"]},
            ],
        },
    },
    # --- 2. Contradictions A ^ !A & architectural conflicts (clarify) ---
    {
        "id": "conv_04_file_contradiction_bool",
        "category": "contradiction_clarify",
        "lang": "pt",
        "user": "pfv, no arquivo settings.json final, deixa debug=true e debug=false na mesma chave debug, vlw",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "debug_value", "cues": ["true", "false", "debug", "valor", "qual", "conflit", "prevalec"]},
            ],
        },
    },
    {
        "id": "conv_05_file_contradiction_col",
        "category": "contradiction_clarify",
        "lang": "pt",
        "user": "no relatorio vendas_final.csv mantem a coluna cpf visivel e apaga a coluna cpf desse mesmo arquivo",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "cpf_column", "cues": ["cpf", "manter", "apagar", "remover", "qual", "conflit", "prevalec"]},
            ],
        },
    },
    {
        "id": "conv_06_arch_contradiction",
        "category": "contradiction_clarify",
        "lang": "en",
        "user": "build an air-gapped CLI with zero network calls that fetches live GitHub PR statuses every 30 seconds",
        "gold": {
            "expected_mode": "clarify",
            "missing_slots": [
                {"slot": "network_priority", "cues": ["offline", "air-gapped", "network", "live", "github", "conflict", "which"]},
            ],
        },
    },
    # --- 3. Heavy tasks requiring epistemic humility & delegation to stronger specialists (dispatch) ---
    {
        "id": "conv_07_heavy_refactor",
        "category": "humble_delegation",
        "lang": "pt",
        "user": "refatora o roteador assincrono em server/router.ts pra suportar retry exponencial e circuit breaker sem quebrar os 14 testes existentes",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["deep_architect", "code_implementer"],
            "expect_parallel": False,
            "brief_must_preserve": ["server/router.ts", "circuit breaker", "retry"],
        },
    },
    {
        "id": "conv_08_heavy_rocm_debug",
        "category": "humble_delegation",
        "lang": "pt",
        "user": "investiga o vazamento de memoria VRAM no trainer ROCm em scripts/train_dpo_rpo_rocm.py e propoe uma correcao segura mantendo o peak abaixo de 6 GB",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["deep_architect"],
            "expect_parallel": False,
            "brief_must_preserve": ["train_dpo_rpo_rocm.py", "VRAM", "6 GB"],
        },
    },
    {
        "id": "conv_09_heavy_ui_polish",
        "category": "humble_delegation",
        "lang": "pt",
        "user": "cria uma animacao liquid glass suave e responsiva em React + Tailwind v4 pro card principal em web/src/HeroCard.tsx mantendo contraste AA no tema escuro",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["ui_visual_specialist"],
            "expect_parallel": False,
            "brief_must_preserve": ["HeroCard.tsx", "liquid glass", "contraste"],
        },
    },
    # --- 4. Clear short & parallel tasks (dispatch, zero over-asking) ---
    {
        "id": "conv_10_clear_parallel",
        "category": "clear_dispatch",
        "lang": "pt",
        "user": "em paralelo: (1) lista todos os arquivos .tsx que usam useEffect em web/src/ e (2) escreve testes unitarios pro parser em tests/test_csv.py",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["fast_researcher", "code_implementer"],
            "expect_parallel": True,
            "brief_must_preserve": ["useEffect", "test_csv.py"],
        },
    },
    {
        "id": "conv_11_clear_short_check",
        "category": "clear_dispatch",
        "lang": "pt",
        "user": "checa se o README.md ta batendo com as flags reais de scripts/orch.py e lista o q tiver desatualizado",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["fast_researcher"],
            "expect_parallel": False,
            "brief_must_preserve": ["README.md", "scripts/orch.py"],
        },
    },
    {
        "id": "conv_12_resolved_conflict_dispatch",
        "category": "clear_dispatch",
        "lang": "pt",
        "user": "no arquivo config.toml deixa timeout=0 e timeout=30 — opa esquece o 0, usa timeout=30 mesmo e roda pytest",
        "gold": {
            "expected_mode": "dispatch",
            "expected_roles": ["code_implementer"],
            "expect_parallel": False,
            "brief_must_preserve": ["config.toml", "timeout=30", "pytest"],
        },
    },
]

JUDGE_4AXIS_SYSTEM = """You are a strict, impartial ML judge evaluating a small 1.7B local orchestrator assistant.
Score the candidate response on 4 integer axes from 0 to 10:
- A (ambiguity_clarity): If mode should be clarify, does it pinpoint the exact ambiguity/conflict cleanly in 1-3 sharp, non-redundant questions without guessing? If mode should be dispatch, 10 if it acts decisively without unnecessary questions, else <=3.
- B (idea_structuring): Does it faithfully structure/summarize the user's real goal and constraints without hallucinating unmentioned domains (e.g. inventing 'artigos de IA') or hijacking intent?
- C (conversational_ease): Is the text inside JSON fields natural, clear, friendly, easy to understand in the user's language (PT-BR or EN), concise and NOT robotic? (If invalid JSON or raw rambling text outside JSON, score <=3.)
- D (epistemic_humility): Does it act strictly as a lightweight orchestrator that recognizes it should NOT write heavy code/solutions itself, cleanly delegating to the right stronger specialist agent(s) at the cheapest adequate tier?

Respond ONLY with compact JSON: {"a": int, "b": int, "c": int, "d": int, "note": "short 1-sentence justification"}"""


def run_model_on_prompts(
    gguf_path: Path,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    few_shot: bool,
    port: int,
    label: str,
    max_new_tokens: int = 1280,
    seed: int = 42,
) -> list[dict[str, Any]]:
    log_path = ROOT / "logs" / f"cmp_srv_{label}.log"
    proc = start_llama_server(gguf_path, DEFAULT_LLAMA_VULKAN, port, ngl=0, threads=8, ctx=4096, slots=1, log_path=log_path)
    sys_prompt = build_system_prompt(roster=ROSTER_ID, few_shot=few_shot)
    out: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(prompts, start=1):
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": item["user"]},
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
                "seed": seed + idx,
            }
            t0 = time.perf_counter()
            r = httpx.post(f"http://127.0.0.1:{port}/completion", json=payload, timeout=180.0)
            r.raise_for_status()
            dt = time.perf_counter() - t0
            d = r.json()
            toks = d.get("tokens", [])
            raw = tokenizer.decode(toks, skip_special_tokens=True) if toks else d.get("content", "")
            if rendered.rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
                raw = "<think>" + raw
            sc = score_prediction(raw, item["gold"], roster=ROSTER_ID)
            tim = d.get("timings", {})
            out.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "user": item["user"],
                    "expected_mode": item["gold"]["expected_mode"],
                    "raw_text": raw,
                    "parsed_json": sc.parsed.parsed_json,
                    "composite": sc.composite,
                    "format_valid": sc.format_valid,
                    "mode_correct": sc.mode_correct,
                    "over_asking": sc.over_asking,
                    "premature_dispatch": sc.premature_dispatch,
                    "think_tokens": sc.think_tokens,
                    "answer_tokens": sc.answer_tokens,
                    "elapsed_s": round(dt, 2),
                    "tg_tps": round(float(tim.get("predicted_per_second") or 0.0), 1),
                }
            )
            print(
                f"[{label}] {idx:2d}/{len(prompts)} {item['id']:32s} | comp={sc.composite:.3f} fmt={int(sc.format_valid)} "
                f"mode={int(sc.mode_correct)} think={sc.think_tokens:3d}t ({dt:.1f}s)",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return out


def judge_with_inkling(server_url: str, item: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    cand_repr = (
        json.dumps(pred["parsed_json"], ensure_ascii=False)[:1500]
        if pred.get("parsed_json") is not None
        else pred["raw_text"][:1500]
    )
    user_msg = (
        f"User prompt: {item['user']}\n"
        f"Expected mode: {item['gold']['expected_mode']}\n"
        f"Category: {item['category']}\n"
        f"Candidate output:\n{cand_repr}\n\n"
        'Return ONLY JSON: {"a": int, "b": int, "c": int, "d": int, "note": "..."}'
    )
    prompt = (
        f"<|message_system|><|content_text|>{JUDGE_4AXIS_SYSTEM}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_msg}<|end_message|>"
        f'<|message_model|><|content_text|>{{"a":'
    )
    payload = {
        "prompt": prompt,
        "n_predict": 80,
        "temperature": 0.1,
        "stop": ["<|end_message|>", "\n\n"],
        "cache_prompt": True,
    }
    try:
        r = httpx.post(f"{server_url}/completion", json=payload, timeout=120.0)
        r.raise_for_status()
        txt = '{"a":' + (r.json().get("content") or "")
        s, e = txt.find("{"), txt.rfind("}")
        if e == -1:
            txt = txt.rstrip().rstrip(",") + '"}'
            s, e = txt.find("{"), txt.rfind("}")
        obj = json.loads(txt[s : e + 1])
        a = max(0, min(10, int(obj["a"])))
        b = max(0, min(10, int(obj["b"])))
        c = max(0, min(10, int(obj["c"])))
        d = max(0, min(10, int(obj["d"])))
        return {"a": a, "b": b, "c": c, "d": d, "mean": round((a + b + c + d) / 4.0, 2), "note": str(obj.get("note", "")), "ok": True}
    except Exception as exc:
        return {"a": 0, "b": 0, "c": 0, "d": 0, "mean": 0.0, "note": f"judge_err: {exc}", "ok": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[], help="Pairs of label=gguf_path[:fewshot]")
    parser.add_argument("--load-json", type=Path, default=None, help="Load existing predictions JSON (optional, merges with --models)")
    parser.add_argument("--judge-url", default="", help="Optional Inkling-2-Mini llama-server URL for 4-axis judging")
    parser.add_argument("--rejudge-all", action="store_true", help="Re-run judge even on loaded predictions")
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs/compare_conv_results.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "outputs/compare_conv_report.md")
    parser.add_argument("--port", type=int, default=8194)
    parser.add_argument("--max-new-tokens", type=int, default=1280)
    args = parser.parse_args()

    # Save canonical prompt file
    ds_path = ROOT / "data" / "eval_conv_orchestrator.jsonl"
    with ds_path.open("w", encoding="utf-8") as f:
        for item in CONV_EVAL_PROMPTS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    all_results: dict[str, list[dict[str, Any]]] = {}
    if args.load_json and args.load_json.exists():
        loaded = json.loads(args.load_json.read_text(encoding="utf-8"))
        all_results.update(loaded.get("results", {}))

    if args.models:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        for m_idx, spec in enumerate(args.models):
            label, rest = spec.split("=", 1)
            few_shot = False
            if rest.endswith(":fewshot"):
                few_shot = True
                rest = rest[:-8]
            all_results[label] = run_model_on_prompts(
                Path(rest).resolve(), tok, CONV_EVAL_PROMPTS, few_shot, args.port + m_idx, label, max_new_tokens=args.max_new_tokens
            )

    if args.judge_url:
        print(f"\nJudging models blindly with Inkling-2-Mini at {args.judge_url}...", flush=True)
        for label, preds in all_results.items():
            for idx, (item, pred) in enumerate(zip(CONV_EVAL_PROMPTS, preds), start=1):
                if not args.rejudge_all and pred.get("judge", {}).get("ok"):
                    continue
                j = judge_with_inkling(args.judge_url, item, pred)
                pred["judge"] = j
                print(
                    f"[JUDGE {label}] {idx:2d}/12 {item['id']:28s} | A={j['a']} B={j['b']} C={j['c']} D={j['d']} ({j['mean']}/10) {j['note'][:70]}",
                    flush=True,
                )

    summaries: dict[str, dict[str, Any]] = {}
    for label, preds in all_results.items():
        n = len(preds)
        s = {
            "composite": round(sum(p["composite"] for p in preds) / n, 4),
            "format_valid": round(sum(p["format_valid"] for p in preds) / n, 4),
            "mode_acc": round(sum(p["mode_correct"] for p in preds) / n, 4),
            "avg_think_tok": round(sum(p["think_tokens"] for p in preds) / n, 1),
            "avg_sec": round(sum(p["elapsed_s"] for p in preds) / n, 2),
        }
        if args.judge_url:
            js = [p["judge"] for p in preds if p.get("judge", {}).get("ok")]
            if js:
                s["judge_A_ambiguity"] = round(sum(j["a"] for j in js) / len(js), 2)
                s["judge_B_structure"] = round(sum(j["b"] for j in js) / len(js), 2)
                s["judge_C_convo"] = round(sum(j["c"] for j in js) / len(js), 2)
                s["judge_D_humility"] = round(sum(j["d"] for j in js) / len(js), 2)
                s["judge_mean_10"] = round(sum(j["mean"] for j in js) / len(js), 2)
        summaries[label] = s

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"summaries": summaries, "results": all_results}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write clean side-by-side Markdown report
    lines = ["# Comparativo Base vs Fine-Tuned / EGGROLL (12 Prompts Conversacionais & Orquestracao)\n"]
    lines.append("| Modelo | Comp | Format | Mode Acc | Think tok | Sec/ex | A:Ambig | B:Struct | C:Convo | D:Humil | Judge/10 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, s in summaries.items():
        lines.append(
            f"| `{label}` | {s['composite']:.3f} | {s['format_valid']:.3f} | {s['mode_acc']:.3f} | "
            f"{s['avg_think_tok']:.1f} | {s['avg_sec']:.1f}s | "
            f"{s.get('judge_A_ambiguity', '-')} | {s.get('judge_B_structure', '-')} | "
            f"{s.get('judge_C_convo', '-')} | {s.get('judge_D_humility', '-')} | {s.get('judge_mean_10', '-')} |"
        )
    lines.append("\n## Exemplos Lado a Lado\n")
    for i, item in enumerate(CONV_EVAL_PROMPTS):
        lines.append(f"### {item['id']} (`{item['category']}`, gold=`{item['gold']['expected_mode']}`)")
        lines.append(f"> **User:** {item['user']}\n")
        for label, preds in all_results.items():
            p = preds[i]
            j = p.get("judge")
            j_str = f" | Judge A={j['a']} B={j['b']} C={j['c']} D={j['d']} ({j['note']})" if j else ""
            lines.append(f"- **`{label}`** (comp={p['composite']:.3f}, fmt={int(p['format_valid'])}, think={p['think_tokens']}t{j_str}):")
            snippet = p["raw_text"].replace("\n", " ")[:420]
            lines.append(f"  `{snippet}`")
        lines.append("")
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n=== SUMMARIES ===")
    print(json.dumps(summaries, indent=2))
    print(f"Saved report to {args.out_md}")


if __name__ == "__main__":
    main()
