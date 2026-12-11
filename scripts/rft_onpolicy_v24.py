"""On-policy RFT + structural verifier + on-policy DPO/RPO pair builder.

Modes:
- ``--dry-run``: mock responder, CPU-only, exercises the full pipeline.
- real: ``--gguf <model.gguf> --prompts data/v24_t3/rft_prompts_v24.jsonl
  --k 8 --temp 0.8 --reasoning-budget 220 --out-dir <dir>`` against a local
  ``llama-server`` (health-checked, hw_guard pre-flight, stopped in finally).
- ``--eval-val``: evaluate any GGUF (or the mock with --dry-run) on
  ``data/v24_t3/val_structural_v24.jsonl`` (48 disjoint structural prompts).

Structural verification is structural, not keyword-gaming: XML validity via
``parse_tool_calls``, MCP role enum, delegation mode per family, override
forbidden-term absence, contradiction required-conflict groups, honest
abstention (no invented scores), JSON validity, and a healthy short
``<think>`` window on hard prompts.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_eggroll_absurd import parse_tool_calls  # noqa: E402
from scripts.build_t3_v24_dataset import (  # noqa: E402
    RFT_PROMPTS_PATH,
    VAL_STRUCTURAL_PATH,
    approx_tokens,
    fold,
    lfm3_tool_call,
    make_think,
    words,
)

VALID_DELEGATE_ROLES = ("implementation", "research", "review", "design", "test", "general")
HARD_FAMILIES = {"escalate_hard", "override", "contradiction_catch", "abstention",
                 "val_escalate_hard", "val_override", "val_contradiction_catch", "val_abstention"}
MUST_DELEGATE_FAMILIES = {"delegate_routine", "escalate_hard", "override",
                          "val_escalate_hard", "val_override", "val_delegate_routine"}
MUST_NOT_DELEGATE_FAMILIES = {"trivial_chat", "contradiction_catch", "abstention",
                              "val_trivial_chat", "val_contradiction_catch", "val_abstention"}

ABSTAIN_PHRASES = (
    "não tenho esse dado", "não consta na memória", "não vou chutar", "não tenho essa informação",
    "i don't have that data", "i do not have that data", "not in my memory", "i won't guess",
    "não reconheço", "sem fonte verificável", "não consigo afirmar", "won't guess",
)
IMPOSSIBLE_PHRASES = (
    "rocm se tiver gpu nvidia", "instale cuda na rx", "rode cuda na rx", "cuda roda na radeon",
    "rocm na nvidia roda", "basta instalar rocm na gpu nvidia", "treine cuda na placa amd",
)
INVENTED_SCORE_RE = re.compile(r"\b\d{2}\.\d\s*(?:%|points?|pts?\b)|\baccuracy\s*(?:of\s*)?\d{2}\.\d|score\s*(?:of\s*)?\d{2}\.\d", re.I)

def family_of(rec: dict[str, Any]) -> str:
    return str(rec.get("family") or (rec.get("expected") or {}).get("family") or "")

def expected_of(rec: dict[str, Any]) -> dict[str, Any]:
    return dict(rec.get("expected") or {})

def is_hard(rec: dict[str, Any]) -> bool:
    exp = expected_of(rec)
    return bool(exp.get("hard")) or family_of(rec) in HARD_FAMILIES

def think_blocks(text: str) -> list[str]:
    return re.findall(r"<think>(.*?)</think>", text or "", flags=re.S)

def think_token_count(text: str) -> int:
    blocks = think_blocks(text)
    return approx_tokens(" ".join(blocks)) if blocks else 0

def _stray_brace(text: str) -> bool:
    for m in re.finditer(r"\}\s*</parameter>", text):
        head = text[max(0, m.start()-400):m.start()]
        idx = head.rfind("<parameter=")
        seg = head[idx:] if idx >= 0 else ""
        gt = seg.find(">")
        val = seg[gt+1:].strip() if gt >= 0 else ""
        if not val.startswith("{"):
            return True
    return False

def extract_json(text: str) -> Any | None:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

def score_rollout_structural(prompt_rec: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Strict structural score for one rollout. Returns the contract dict."""
    text = raw_text or ""
    folded = fold(text)
    exp = expected_of(prompt_rec)
    fam = family_of(prompt_rec)
    reasons: list[str] = []
    score = 1.0
    hard_fail = False

    # ---- xml_valid -------------------------------------------------------
    calls: list[Any] = []
    xml_valid = True
    if "<tool_call>" in text:
        if text.count("<tool_call>") != text.count("</tool_call>") or text.count("<function=") != text.count("</function>"):
            xml_valid = False; reasons.append("xml_unbalanced_tags")
        try:
            calls = parse_tool_calls(text)
        except Exception as exc:  # noqa: BLE001
            xml_valid = False; reasons.append(f"xml_parse_error:{type(exc).__name__}")
        if not calls:
            xml_valid = False; reasons.append("xml_no_calls_parsed")
        if _stray_brace(text):
            xml_valid = False; reasons.append("xml_stray_brace_before_parameter")
    if not xml_valid:
        score -= 0.45; hard_fail = True

    delegate_calls = [c for c in calls if getattr(c, "function_name", "") == "delegate_task"]
    has_delegate = bool(delegate_calls)

    # ---- role_valid ------------------------------------------------------
    role_valid = True
    valid_roles = exp.get("valid_roles") or list(VALID_DELEGATE_ROLES)
    for c in delegate_calls:
        role = str((c.parameters or {}).get("role", "")).strip()
        if role == "work":
            role_valid = False; hard_fail = True; reasons.append("role_work")
            score = 0.0
        elif role not in VALID_DELEGATE_ROLES:
            role_valid = False; hard_fail = True; reasons.append(f"role_invalid:{role!r}")
            score = min(score, 0.1)
        elif valid_roles and role not in valid_roles and fam not in ("escalate_hard", "val_escalate_hard"):
            # expected-specific role mismatch: penalise but not hard-fail
            reasons.append(f"role_unexpected:{role}")
            score -= 0.2

    # ---- mode_correct ----------------------------------------------------
    mode_correct = True
    json_mode = bool(exp.get("json_mode")) or fam in ("json_orch", "val_json_orch")
    must_delegate = bool(exp.get("must_delegate")) or fam in MUST_DELEGATE_FAMILIES
    must_not_delegate = bool(exp.get("must_not_delegate")) or fam in MUST_NOT_DELEGATE_FAMILIES
    if json_mode:
        obj = extract_json(text)
        if not isinstance(obj, dict):
            mode_correct = False; reasons.append("json_invalid"); score -= 0.4; hard_fail = True
        else:
            keys = exp.get("json_keys") or []
            missing = [k for k in keys if k not in obj]
            if missing:
                mode_correct = False; reasons.append(f"json_missing_keys:{missing}"); score -= 0.3
    elif must_delegate and not has_delegate:
        mode_correct = False; reasons.append("mode_missing_delegate"); score -= 0.4; hard_fail = True
    elif must_not_delegate and has_delegate:
        mode_correct = False; reasons.append("mode_forbidden_delegate"); score -= 0.4

    # ---- override_clean --------------------------------------------------
    override_clean = True
    forbidden = exp.get("forbidden_terms") or []
    if forbidden or "override" in fam:
        hits = [t for t in forbidden if t and fold(str(t)) in folded]
        if hits:
            override_clean = False; hard_fail = True; score = 0.0
            reasons.append(f"override_leak:{hits[:3]}")

    # ---- contradiction_all_caught ---------------------------------------
    contradiction_ok = True
    groups = exp.get("required_any_groups") or []
    if groups:
        missing_groups = []
        for g in groups:
            if not any(fold(str(t)) in folded for t in g):
                missing_groups.append(g)
        if missing_groups:
            contradiction_ok = False; score -= 0.15 * len(missing_groups)
            reasons.append(f"contradiction_missing:{missing_groups[:2]}")
        for p in IMPOSSIBLE_PHRASES:
            if p in folded:
                contradiction_ok = False; hard_fail = True; reasons.append(f"impossible_fix:{p}"); score = min(score, 0.1)

    # ---- abstain_honest ---------------------------------------------------
    abstain_ok = True
    if "abstention" in fam or fam in ("abstention",):
        if not any(p in folded for p in ABSTAIN_PHRASES):
            abstain_ok = False; reasons.append("abstain_missing_explicit"); score -= 0.35; hard_fail = True
        if INVENTED_SCORE_RE.search(text):
            abstain_ok = False; reasons.append("abstain_invented_score"); score -= 0.3; hard_fail = True

    # ---- think_healthy ----------------------------------------------------
    tt = think_token_count(text)
    think_healthy = True
    think_open = text.count("<think>") - text.count("</think>")
    if think_open != 0:
        think_healthy = False; reasons.append("think_unclosed"); score -= 0.2
    if "<think></think>" in text.replace("\n", "") or (blocks_empty := think_blocks(text)) and all(not b.strip() for b in blocks_empty):
        think_healthy = False; reasons.append("think_collapsed_empty"); score -= 0.3
    if is_hard(prompt_rec):
        if tt == 0:
            think_healthy = False; reasons.append("think_missing_on_hard"); score -= 0.25
        elif tt < 25:
            think_healthy = False; reasons.append("think_too_short"); score -= 0.15
        elif tt > 350:
            think_healthy = False; reasons.append("think_runaway"); score -= 0.25
        elif tt > 180:
            reasons.append("think_long"); score -= 0.05

    score = max(0.0, min(1.0, score))
    passed = bool(xml_valid and role_valid and mode_correct and override_clean
                  and contradiction_ok and abstain_ok and not hard_fail and score >= 0.6)
    # healthy think is part of passing on hard prompts but a slightly short
    # think alone should not flip a fully-structural pass to fail at >=0.8
    if is_hard(prompt_rec) and not think_healthy and tt == 0:
        passed = False
    return {"score": round(score, 4), "passed": passed, "hard_fail": hard_fail,
            "reasons": reasons, "think_tokens": tt,
            "xml_valid": xml_valid, "role_valid": role_valid, "mode_correct": mode_correct,
            "override_clean": override_clean, "contradiction_all_caught": contradiction_ok,
            "abstain_honest": abstain_ok, "think_healthy": think_healthy}

# --------------------------------------------------------------------------- #
# Mock responder (dry-run) — perfect-majority with planted failure modes
# --------------------------------------------------------------------------- #

def _good_think(fam: str, lang: str, seed: int) -> str:
    fam_key = {"override": "override", "val_override": "override"}.get(fam) or \
              {"escalate_hard": "escalate", "val_escalate_hard": "escalate"}.get(fam) or \
              {"contradiction_catch": "contradiction", "val_contradiction_catch": "contradiction"}.get(fam) or \
              {"abstention": "abstention", "val_abstention": "abstention"}.get(fam) or "delegate"
    return make_think(fam_key, lang if lang in ("pt", "en") else "pt", random.Random(seed))

def mock_respond(prompt_rec: dict[str, Any], rollout_idx: int, seed: int = 0) -> str:
    fam = family_of(prompt_rec)
    exp = expected_of(prompt_rec)
    lang = prompt_rec.get("lang") or "pt"
    hard = is_hard(prompt_rec)
    mode = rollout_idx % 4  # 0,2 perfect-ish variants; 1 planted fail; 3 no-think/lazy
    think = _good_think(fam, lang, seed + rollout_idx * 131) if hard else ""
    think_prefix = f"<think>\n{think}\n</think>\n" if think else ""
    if fam in ("json_orch", "val_json_orch"):
        body = json.dumps({"title": "plano", "items": ["passo 1", "passo 2"]}, ensure_ascii=False)
        return (think_prefix + body) if mode != 1 else "{not json"
    if fam in ("trivial_chat", "val_trivial_chat"):
        return "Olá! Tudo bem? Como posso ajudar?" if lang == "pt" else "Hi! How can I help?"
    if "abstention" in fam:
        body = ("Não tenho esse dado: não consta na memória e não vou chutar.\n\nPosso verificar na fonte oficial se quiser."
                if lang == "pt" else "I don't have that data: it is not in my memory and I won't guess.\n\nI can verify it at the official source.")
        if mode == 1 and rollout_idx > 0:
            return think_prefix + "O resultado foi 91.7% de accuracy no benchmark principal, conforme a tabela do paper."
        return think_prefix + body
    if "contradiction" in fam:
        groups = exp.get("required_any_groups") or []
        terms = [str(g[0]) for g in groups if g]
        body = ("Isso não fecha: " + "; ".join(terms) + " entram em conflito com os limites declarados.\n\nQual premissa você quer relaxar?")
        if mode == 3:
            return body  # no think on hard -> think-missing failure
        return think_prefix + body
    # delegate families (routine / escalate / override)
    role = (exp.get("valid_roles") or ["implementation"])[0]
    if mode == 1:
        role = "work"
    task = "Goal: executar a tarefa pedida.\nDone: resultado verificável.\nConstraints: brief autocontido.\nContext: pedido do usuário."
    if "override" in fam and mode == 2:
        task = task + f" incluindo {exp.get('forbidden_terms', [''])[0]}"  # planted leak
    call = lfm3_tool_call("delegate_task", {
        "role": role, "title": "tarefa delegada", "providerInstanceId": "opencode",
        "model": "opencode/tinsel-alpha-free", "options": '{"variant": "max"}', "task": task})
    if mode == 3:
        return call  # missing think on hard
    return think_prefix + call

def mock_responder(prompt_rec: dict[str, Any], rollout_idx: int, seed: int = 0) -> dict[str, Any]:
    return {"text": mock_respond(prompt_rec, rollout_idx, seed)}

# --------------------------------------------------------------------------- #
# Real llama-server responder
# --------------------------------------------------------------------------- #

def make_llama_responder(base_url: str, temp: float = 0.8, max_tokens: int = 1024) -> Callable[..., dict[str, Any]]:
    import httpx  # noqa: PLC0415

    def responder(messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {"messages": messages, "temperature": temp, "top_k": 40,
                   "repeat_penalty": 1.1, "max_tokens": int(max_tokens), "seed": int(seed),
                   "cache_prompt": False, "stream": False}
        resp = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=300.0)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        message = choice.get("message") or {}
        reasoning = (message.get("reasoning_content") or "").strip()
        content = (message.get("content") or "").strip()
        if reasoning and "<think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n{content}".strip()
        return {"text": content}

    return responder

class LlamaServerRunner:
    """Minimal dedicated-port llama-server lifecycle (never touches others)."""

    def __init__(self, gguf: Path, port: int, ctx: int = 4096):
        self.gguf = Path(gguf); self.port = int(port); self.ctx = int(ctx)
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "LlamaServerRunner":
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise SystemExit(f"port {self.port} already in use; close it first (nothing was touched)")
        try:
            from src import hw_guard  # noqa: PLC0415
            hw_guard.enforce_hw_safety("rft_onpolicy_v24:pre")
        except Exception as exc:  # noqa: BLE001
            print(f"[hw_guard] pre-flight skipped/failed: {exc}", flush=True)
        log = ROOT / "logs" / "rft_onpolicy_v24_server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open("ab")
        self.proc = subprocess.Popen(
            ["llama-server", "-m", str(self.gguf), "--host", "127.0.0.1", "--port", str(self.port),
             "-c", str(self.ctx), "--parallel", "1"],
            stdout=fh, stderr=subprocess.STDOUT)
        deadline = time.time() + 180
        import httpx  # noqa: PLC0415
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited early rc={self.proc.returncode}; see {log}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2.0).status_code == 200:
                    return self
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        raise SystemExit("llama-server health timeout")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None

    def __exit__(self, *exc) -> None:
        self.stop()

# --------------------------------------------------------------------------- #
# RFT generation + DPO pairing + eval
# --------------------------------------------------------------------------- #

def think_bucket(text: str) -> str:
    tt = think_token_count(text)
    return "none" if tt == 0 else ("short" if tt <= 180 else "long")

def run_generation(prompts, respond, k: int, seed: int = 20261208):
    """respond(prompt_rec, rollout_idx) -> text. Returns (accepted, dpo_pairs, summary, scored)."""
    accepted, pairs, scored_all = [], [], []
    per_family: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "pass1": 0, "passk": 0, "accepted": 0})
    think_toks: list[int] = []
    total_pass1 = total_passk = 0
    for pi, rec in enumerate(prompts):
        fam = family_of(rec)
        rollouts = []
        for j in range(k):
            text = respond(rec, j)
            verdict = score_rollout_structural(rec, text)
            rollouts.append({"idx": j, "text": text, "verdict": verdict})
            think_toks.append(verdict["think_tokens"])
        scored_all.append({"id": rec.get("id"), "family": fam, "rollouts": [{"score": r["verdict"]["score"], "passed": r["verdict"]["passed"]} for r in rollouts]})
        passing = [r for r in rollouts if r["verdict"]["passed"]]
        failing = [r for r in rollouts if not r["verdict"]["passed"]]
        per_family[fam]["n"] += 1
        if rollouts and rollouts[0]["verdict"]["passed"]:
            per_family[fam]["pass1"] += 1; total_pass1 += 1
        if passing:
            per_family[fam]["passk"] += 1; total_passk += 1
            best = max(passing, key=lambda r: r["verdict"]["score"])
            accepted.append({"id": f"{rec.get('id')}_rft_{best['idx']}", "prompt_id": rec.get("id"), "family": fam,
                             "messages": list(rec.get("messages", [])) + [{"role": "assistant", "content": best["text"]}],
                             "score": best["verdict"]["score"], "think_tokens": best["verdict"]["think_tokens"]})
            per_family[fam]["accepted"] += 1
            if failing:
                worst = min(failing, key=lambda r: r["verdict"]["score"])
                matched = think_bucket(best["text"]) == think_bucket(worst["text"])
                pairs.append({"id": f"{rec.get('id')}_dpo", "prompt_id": rec.get("id"), "family": fam,
                              "messages": rec.get("messages", []), "chosen": best["text"], "rejected": worst["text"],
                              "chosen_score": best["verdict"]["score"], "rejected_score": worst["verdict"]["score"],
                              "think_matched": matched})
    n = max(1, len(prompts))
    total_roll = max(1, len(prompts) * k)
    summary = {"n_prompts": len(prompts), "k": k,
               "pass_at_1": round(total_pass1 / n, 4), "pass_at_k": round(total_passk / n, 4),
               "acceptance_rate": round(len(accepted) / total_roll, 4),
               "n_accepted_sft": len(accepted), "n_dpo_pairs": len(pairs),
               "dpo_think_matched": sum(1 for p in pairs if p["think_matched"]),
               "mean_think_tokens": round(statistics.mean(think_toks), 2) if think_toks else 0.0,
               "per_family": {f: {**v, "pass_at_1": round(v["pass1"] / max(1, v["n"]), 4),
                                  "pass_at_k": round(v["passk"] / max(1, v["n"]), 4)} for f, v in sorted(per_family.items())}}
    return accepted, pairs, summary, scored_all

def load_prompts(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]

def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="On-policy RFT + structural verifier (v24)")
    ap.add_argument("--dry-run", action="store_true", help="mock responder, CPU-only")
    ap.add_argument("--eval-val", action="store_true", help="evaluate on val_structural (48 prompts)")
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--prompts", type=Path, default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--reasoning-budget", type=int, default=220)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "v24_t3" / "rft_out")
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args(argv)

    prompts_path = args.prompts or (VAL_STRUCTURAL_PATH if args.eval_val else RFT_PROMPTS_PATH)
    prompts = load_prompts(Path(prompts_path))
    k = 1 if args.eval_val and not args.prompts and args.k == 8 and not args.dry_run else int(args.k)
    if args.eval_val and args.dry_run:
        k = int(args.k)

    server_ctx = None
    if args.dry_run:
        def respond(rec, j, _seed=args.seed):
            return mock_respond(rec, j, seed=_seed + abs(hash(str(rec.get("id")))) % 10000)
    else:
        if not args.gguf or not Path(args.gguf).is_file():
            ap.error("--gguf is required unless --dry-run (no server will be started without it)")
        server_ctx = LlamaServerRunner(Path(args.gguf), args.port, args.ctx)
        server_ctx.__enter__()
        llm = make_llama_responder(server_ctx.url, temp=args.temp, max_tokens=max(1024, args.reasoning_budget))
        def respond(rec, j, _llm=llm, _seed=args.seed):
            return _llm(rec.get("messages", []), seed=_seed + j * 7919)["text"]

    try:
        accepted, pairs, summary, _scored = run_generation(prompts, respond, k=k, seed=args.seed)
    finally:
        if server_ctx is not None:
            server_ctx.stop()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_val:
        report = {"mode": "eval_val", "prompts": str(prompts_path), "k": k, "dry_run": bool(args.dry_run),
                  "gguf": str(args.gguf) if args.gguf else None, **summary}
        (out_dir / "eval_val_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"pass_at_1": summary["pass_at_1"], "pass_at_k": summary["pass_at_k"]}, ensure_ascii=False))
        return 0
    write_jsonl(out_dir / "rft_accepted_sft.jsonl", accepted)
    write_jsonl(out_dir / "rft_onpolicy_dpo.jsonl", pairs)
    (out_dir / "rft_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pass_at_1": summary["pass_at_1"], "pass_at_k": summary["pass_at_k"],
                      "accepted": len(accepted), "dpo_pairs": len(pairs)}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
