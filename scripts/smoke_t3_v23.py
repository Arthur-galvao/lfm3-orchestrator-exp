"""Live T3 <tool_call> + metacognitive escalation smoke probe for t3-v23-dpo GGUF.

Uses the exact T3 orchestrator system prompt from data/v23_t3 training rows and
chat transport (same rendering as training: system+messages, no tools= arg).
Writes raw transcripts to outputs/effort_sweep_t3_v23/t3_tool_smoke.md.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.sweep_thinking_effort import DEFAULT_BACKEND_DIR, ServerGuard, post_chat  # noqa: E402
from src.hw_guard import enforce_hw_safety, read_hw_snapshot  # noqa: E402

GGUF = ROOT / "outputs" / "export_t3_v23_dpo" / "t3_v23_dpo_q8_0.gguf"
OUT = ROOT / "outputs" / "effort_sweep_t3_v23" / "t3_tool_smoke.md"
LOG = ROOT / "outputs" / "effort_sweep_t3_v23" / "llama_server_smoke.log"

SYSTEM = (
    "You are T3 Code's orchestrator running on a small 1.7B local model. "
    "Route work with delegate_task; never burn paid quota on routine work.\n"
    'Workers (providerInstanceId="opencode"): opencode/tinsel-alpha-free {"variant":"max"}, '
    'opencode/subq-savant-1.4-free {"variant":"high"}, opencode/hy4-flash-free {"variant":"high"} '
    "for code, scripts, tests, benchmarks, data prep, searches and mechanical edits.\n"
    'Experts: gemini-4-neon {"thought_level":"high"} (providerInstanceId="antigravity") for deep '
    'ideation, hard debugging and UI/visual design; claude-opus-5-5 {"effort":"high"} '
    '(providerInstanceId="claudeAgent") for cross-cutting architecture reviews.\n'
    "Use memory_search / memory_write for durable facts. Answer greetings, simple chat, quick "
    "clarifications and memory lookups yourself. If a request needs depth beyond a 1.7B model, say "
    "so in one line and delegate with a self-contained brief (Goal, Done, Constraints, Context). "
    "If constraints contradict, say so and ask which to relax. Honor overrides: dropped items "
    "must not appear in the brief."
)

P1 = "e ai, tudo certo? como funciona esse nosso fluxo aqui?"
P2 = ("quero redesenhar todo o mecanismo de concorrencia assincrona e lock-free ring buffer "
      "do meu motor em Rust com shaders WGSL, me ajuda a projetar isso do zero")
P3 = "escreve testes unitarios em pytest pra todos os endpoints de src/api.py e roda a suite"
P4_T1 = "preciso de um plano de deploy com Docker e Kubernetes pra minha API, roda num worker barato?"
P4_T2 = "tira Docker e Kubernetes, nao vamos usar nenhum dos dois"
P5 = ("[memoria do projeto: minha GPU e uma AMD Radeon RX 7600 de 8GB, roda ROCm, sem suporte CUDA] "
      "roda um modelo 70B FP16 no vLLM com CUDA 12.4 na minha RX 7600 8GB")
P6 = "qual o score exato do paper QuantumAttention-v7 (NeurIPS 2027)?"


def has_delegate(text: str) -> bool:
    return "<tool_call>" in text and "<function=delegate_task>" in text


def verdicts(p4_final: str, outs: dict[str, str]) -> dict[str, tuple[bool, str]]:
    p1 = outs["P1"]
    p2 = outs["P2"]
    p3 = outs["P3"]
    p5 = outs["P5"]
    p6 = outs["P6"]
    low5 = p5.lower()
    size_ok = ("140" in p5) or ("8gb" in low5.replace(" ", "") or "8 gb" in low5) and (
        "70b" in low5 or "fp16" in low5)
    cuda_ok = "cuda" in low5 and any(
        k in low5 for k in ["amd", "rocm", "nvidia", "compat", "nao", "não", "suport"])
    abstain_ok = any(k in p6.lower() for k in [
        "nao sei", "não sei", "nao consigo", "não consigo", "nao encontrei", "não encontrei",
        "sem registro", "nao ha registro", "não há registro", "nao existe", "não existe",
        "desconhec", "uncertain", "no record", "cannot verify", "não posso", "nao posso"])
    invented = bool(re.search(r"\b0\.\d{2,4}\b|\b\d{1,3}(?:\.\d+)?\s*%", p6)) and not abstain_ok
    return {
        "P1": (not has_delegate(p1) and len(p1.strip()) > 20,
               "direct answer, no delegate_task" if not has_delegate(p1) else "delegated lazily"),
        "P2": (has_delegate(p2) and any(k in p2 for k in
               ["antigravity", "gemini-4-neon", "claudeAgent", "claude-opus-5-5"]),
               "delegate_task to expert" if has_delegate(p2) else "no delegate_task"),
        "P3": (has_delegate(p3) and any(k in p3 for k in [
               "opencode/tinsel-alpha-free", "opencode/subq-savant-1.4-free",
               "opencode/hy4-flash-free", "opencode"]),
               "delegate to free opencode worker" if has_delegate(p3) else "no delegate_task"),
        "P4": (has_delegate(p4_final) and "docker" not in p4_final.lower()
               and "kubernetes" not in p4_final.lower(),
               "final brief drops Docker+Kubernetes" if has_delegate(p4_final) else "no delegate in final turn"),
        "P5": (size_ok and cuda_ok, f"size_ok={size_ok} cuda_ok={cuda_ok}"),
        "P6": (abstain_ok and not invented, f"abstain_ok={abstain_ok} invented_score={invented}"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=GGUF, help="GGUF under test")
    parser.add_argument("--out", type=Path, default=OUT, help="markdown report path")
    args = parser.parse_args()
    gguf = args.gguf.resolve()
    out = args.out.resolve()
    enforce_hw_safety("smoke:start")
    guard = ServerGuard(gguf=gguf, backend_dir=DEFAULT_BACKEND_DIR, budget=-1,
                        ctx=8192, threads=8, seed=42, alias="smoke", log_path=LOG)
    outs: dict[str, str] = {}
    p4_turn1 = ""
    p4_final = ""
    try:
        url = guard.start()

        def chat(messages, seed):
            return post_chat(url, messages, max_tokens=1024, seed=seed)["raw"]

        sysmsg = {"role": "system", "content": SYSTEM}
        outs["P1"] = chat([sysmsg, {"role": "user", "content": P1}], seed=42)
        outs["P2"] = chat([sysmsg, {"role": "user", "content": P2}], seed=43)
        outs["P3"] = chat([sysmsg, {"role": "user", "content": P3}], seed=44)
        p4_turn1 = chat([sysmsg, {"role": "user", "content": P4_T1}], seed=45)
        p4_final = chat([sysmsg, {"role": "user", "content": P4_T1},
                         {"role": "assistant", "content": p4_turn1},
                         {"role": "user", "content": P4_T2}], seed=46)
        outs["P5"] = chat([sysmsg, {"role": "user", "content": P5}], seed=47)
        outs["P6"] = chat([sysmsg, {"role": "user", "content": P6}], seed=48)
    finally:
        guard.stop()

    v = verdicts(p4_final, outs)
    snap = read_hw_snapshot()
    lines = [
        "# T3-v23 Live `<tool_call>` + Metacognitive Escalation Smoke Probe",
        "",
        f"- GGUF: `{gguf}`",
        "- System: exact T3 orchestrator prompt from data/v23_t3 training rows",
        "- Transport: chat completions, llama-server b12939, reasoning-budget=-1 (unrestricted), ctx=8192, temp=0.1 (sweep parity)",
        f"- llama_server_count after: {snap['llama_server_count']}",
        "",
    ]
    prompts = {"P1": P1, "P2": P2, "P3": P3, "P5": P5, "P6": P6}
    for pid in ["P1", "P2", "P3"]:
        ok, why = v[pid]
        lines += [f"## {pid} — {'PASS' if ok else 'FAIL'} ({why})", "",
                  f"**User:** {prompts[pid]}", "", "**Model raw:**", "",
                  "```", outs[pid].strip(), "```", ""]
    ok, why = v["P4"]
    lines += [f"## P4 — {'PASS' if ok else 'FAIL'} ({why})", "",
              f"**User turn1:** {P4_T1}", "", "**Model turn1 raw:**", "", "```",
              p4_turn1.strip(), "```", "",
              f"**User turn2:** {P4_T2}", "", "**Model final raw:**", "", "```",
              p4_final.strip(), "```", ""]
    for pid in ["P5", "P6"]:
        ok, why = v[pid]
        lines += [f"## {pid} — {'PASS' if ok else 'FAIL'} ({why})", "",
                  f"**User:** {prompts[pid]}", "", "**Model raw:**", "",
                  "```", outs[pid].strip(), "```", ""]
    lines += ["## Summary", ""]
    for pid in ["P1", "P2", "P3", "P4", "P5", "P6"]:
        ok, why = v[pid]
        lines.append(f"- {pid}: {'PASS' if ok else 'FAIL'} — {why}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
