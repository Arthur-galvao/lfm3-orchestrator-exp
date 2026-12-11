"""Stage 9A (v27) pure on-policy DPO+RPO from v24_champion (RX 7600 ROCm).

Stages (run foreground, one stage per invocation):
  materialize-base  LFM3-1.7B + rft_sft_v24/final + dpo_rpo_v24/final
                     -> outputs/v27_work/_base_v24_bf16
  dpo               train_dpo_rpo_rocm.py on BF16 base (ZERO SFT,
                     --no-preserve-thinking, 2 epochs, lr=4e-6, beta=0.1,
                     rpo_alpha=1.0, --save-half-epochs -> ckpt_ep05/10/15+final)
  eval-baseline     v24_champion full 4-eval suite (val48 + mt_val_16 +
                     chat_guard_16 + smoke)
  brake-plan        read dpo_metrics half_epochs; brake_ok=(acc<=0.90 and
                     mean_margin<=0.60); pick <=3 checkpoints to evaluate
  export-<tag>      merge adapter -> _<tag>_bf16 -> Q8_0 GGUF; DELETE bf16
  eval-<tag>        full 4-eval suite on the GGUF
  export-soups      soup_050 (0.50) + soup_065 (0.65) of best gate-eligible
                     checkpoint merged on base; DELETE bf16s
  eval-soup050/065  full 4-eval suite on each soup
  select            HARD objective gate across all candidates; winner ->
                     outputs/export_v27_champion + champion_manifest.json;
                     DELETE all *_bf16* dirs

Every stage verifies llama_server_count == 0 on entry; eval stages re-verify
on exit. Temporary *_bf16* dirs are deleted immediately after conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hw_guard import count_llama_servers, read_hw_snapshot  # noqa: E402

PY = sys.executable
WORK = ROOT / "outputs" / "v27_work"
BASE_BF16 = WORK / "_base_v24_bf16"
DPO_OUT = ROOT / "outputs" / "dpo_rpo_v27"
EXP_DIR = ROOT / "outputs" / "export_v27_champion"
GGUF_CHAMP = EXP_DIR / "v27_champion_q8_0.gguf"
GGUF_V24 = ROOT / "outputs" / "export_v24_champion" / "v24_champion_q8_0.gguf"
MODEL_ID = "LiquidAI/LFM3-1.7B"
LLAMA_BIN_DIR = ROOT / ".tools" / "llama-vulkan-b12939"
CONVERT_SCRIPT = ROOT / ".tools" / "llama.cpp-convert" / "convert_hf_to_gguf.py"
STATUS = WORK / "stage_status_v27.json"
MT_VAL = ROOT / "data" / "v26_t3" / "mt_val_16.jsonl"  # apples-to-apples reuse
CHAT_GUARD_PATH = ROOT / "data" / "v27_t3" / "chat_guard_16.jsonl"
TRAIN_PAIRS = ROOT / "data" / "v27_t3" / "train_v27_dpo.jsonl"
PORT = 18129
CG_PORT = 18130

# tag -> (adapter_dir, work_subdir, gguf_filename)
EP_CANDIDATES: dict[str, tuple[Path, str, str]] = {
    "ep05": (DPO_OUT / "ckpt_ep05", "ep05", "v27_ep05_q8_0.gguf"),
    "ep10": (DPO_OUT / "ckpt_ep10", "ep10", "v27_ep10_q8_0.gguf"),
    "ep15": (DPO_OUT / "ckpt_ep15", "ep15", "v27_ep15_q8_0.gguf"),
    "ep20": (DPO_OUT / "final", "ep20", "v27_ep20_q8_0.gguf"),
}
SOUP_CANDIDATES: dict[str, tuple[float, str, str]] = {
    "soup050": (0.50, "soup050", "v27_soup_050_q8_0.gguf"),
    "soup065": (0.65, "soup065", "v27_soup_065_q8_0.gguf"),
}
HALF_ORDER = ("ep05", "ep10", "ep15", "ep20")


def env_with_llama() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{LLAMA_BIN_DIR};{env.get('PATH', '')}"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def verify_no_llama_servers(where: str) -> dict[str, Any]:
    snap = read_hw_snapshot()
    count = int(snap.get("llama_server_count", count_llama_servers()))
    print(f"[guard:{where}] llama_server_count={count}", flush=True)
    if count != 0:
        raise RuntimeError(f"llama_server_count={count} at {where}; refusing to continue")
    return snap


def run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(cwd), env=env_with_llama())
    print(f"[done {time.perf_counter() - t0:.1f}s] {' '.join(str(c) for c in cmd[:3])}...", flush=True)


def record_status(stage: str, extra: dict[str, Any] | None = None) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if STATUS.exists():
        data = json.loads(STATUS.read_text(encoding="utf-8"))
    data[stage] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {})}
    STATUS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")


def snapshot_py_files() -> list[Path]:
    import glob as _glob

    base = Path.home() / ".cache" / "huggingface" / "hub" / "models--LiquidAI--LFM3-1.7B" / "snapshots"
    py: list[Path] = []
    for snap in sorted(_glob.glob(str(base / "*"))):
        py = sorted(Path(snap).glob("*.py"))
        if py:
            break
    return py


def copy_extras(dst: Path, template_src: Path | None = None) -> None:
    for src in snapshot_py_files():
        shutil.copy2(src, dst / src.name)
    tmpl = dst / "chat_template.jinja"
    if not tmpl.exists():
        candidates = [template_src, ROOT / "outputs" / "dpo_rpo_v24" / "final" / "chat_template.jinja"]
        for c in candidates:
            if c is not None and Path(c).exists():
                shutil.copy2(c, tmpl)
                break


def merge_adapters(base_dir_or_id: str, adapters: list[Path], out_dir: Path, *, scale: float = 1.0) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base {base_dir_or_id} (CPU bf16) + merging {[str(a) for a in adapters]} scale={scale}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir_or_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_dir_or_id, dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=True, use_kernels=False,
    )
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, str(adapter))
        if scale != 1.0:
            with torch.no_grad():
                for pname, param in model.named_parameters():
                    if "lora_B" in pname:
                        param.data.mul_(scale)
            print(f"scaled lora_B params by {scale}", flush=True)
        model = model.merge_and_unload()
        print(f"merged {adapter}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    copy_extras(out_dir, adapters[-1] / "chat_template.jinja" if adapters else None)
    print(f"saved merged BF16 -> {out_dir}", flush=True)
    del model
    import gc

    gc.collect()


def convert_gguf(hf_dir: Path, gguf_path: Path) -> Path:
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    if not CONVERT_SCRIPT.exists():
        raise FileNotFoundError(f"convert script not found: {CONVERT_SCRIPT}")
    run([PY, str(CONVERT_SCRIPT), str(hf_dir), "--outfile", str(gguf_path), "--outtype", "q8_0"])
    if not gguf_path.exists() or gguf_path.stat().st_size == 0:
        raise RuntimeError(f"GGUF conversion produced no output at {gguf_path}")
    return gguf_path


def delete_bf16(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
        print(f"DELETED temp BF16 dir {path}", flush=True)


def parse_smoke(md_path: Path) -> dict[str, Any]:
    text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    details: dict[str, bool] = {}
    for pid in ("P1", "P2", "P3", "P4", "P5", "P6"):
        m = re.search(rf"^- {pid}: (PASS|FAIL)", text, flags=re.M)
        if m:
            details[pid] = m.group(1) == "PASS"
    n_pass = sum(1 for v in details.values() if v)
    role_work = len(re.findall(r"<parameter=role>\s*work\s*</parameter>|\"role\"\s*:\s*\"work\"", text))
    m = re.search(r"llama_server_count after: (\d+)", text)
    return {"pass": n_pass, "total": 6, "details": details,
            "role_work_count": role_work,
            "llama_server_count_after": int(m.group(1)) if m else None}


def eval_mtval(gguf: Path, tag: str) -> dict[str, Any]:
    """Multi-turn val (16) via serving flags (--jinja --no-reasoning-preserve)."""
    from scripts.build_v26_onpolicy_dpo import DedicatedServer, SEED, load_jsonl, sample_rollout, score_rollout

    verify_no_llama_servers(f"mtval_{tag}")
    prompts = load_jsonl(MT_VAL)
    rows: list[dict[str, Any]] = []
    with DedicatedServer(Path(gguf), PORT) as srv:
        for i, rec in enumerate(prompts):
            text = sample_rollout(srv.url, rec["messages"], seed=SEED + i, temp=0.1, max_tokens=1024)
            verdict = score_rollout(rec, text)
            rows.append({"id": rec["id"], "pool": rec.get("pool"), "passed": verdict["passed"],
                         "score": verdict["score"], "reasons": verdict["reasons"],
                         "think_tok": verdict["think_tok"], "text": text})
            print(f"[mt_val:{tag}] {rec['id']} pass={verdict['passed']} score={verdict['score']}", flush=True)
    n_pass = sum(1 for r in rows if r["passed"])
    result = {"n": len(rows), "pass": n_pass, "rate": round(n_pass / max(1, len(rows)), 4),
              "by_pool": {p: round(sum(1 for r in rows if r["pool"] == p and r["passed"]) /
                                   max(1, sum(1 for r in rows if r["pool"] == p)), 4)
                          for p in ("A", "B", "C")},
              "llama_server_count_after": count_llama_servers(),
              "rows": rows}
    verify_no_llama_servers(f"mtval_{tag}_after")
    return result


def eval_chat_guard(gguf: Path, tag: str) -> dict[str, Any]:
    """Deterministic 16-probe chat guard via dedicated server."""
    from scripts.build_v26_onpolicy_dpo import DedicatedServer as _DS
    from scripts.build_v26_onpolicy_dpo import SEED, load_jsonl, sample_rollout
    from scripts.build_v27_onpolicy_dpo import score_chat_guard

    verify_no_llama_servers(f"chatguard_{tag}")
    prompts = load_jsonl(CHAT_GUARD_PATH)
    rows: list[dict[str, Any]] = []
    with _DS(Path(gguf), CG_PORT) as srv:
        for i, rec in enumerate(prompts):
            text = sample_rollout(srv.url, rec["messages"], seed=SEED + 5000 + i, temp=0.1, max_tokens=768)
            verdict = score_chat_guard(rec, text)
            rows.append({"id": rec["id"], "kind": rec.get("kind"), "passed": verdict["passed"],
                         "reasons": verdict["reasons"], "text": text})
            print(f"[chat_guard:{tag}] {rec['id']} pass={verdict['passed']} {verdict['reasons']}", flush=True)
    n_pass = sum(1 for r in rows if r["passed"])
    kinds = sorted({r["kind"] for r in rows})
    result = {"n": len(rows), "pass": n_pass, "rate": round(n_pass / max(1, len(rows)), 4),
              "by_kind": {k: {"pass": sum(1 for r in rows if r["kind"] == k and r["passed"]),
                              "n": sum(1 for r in rows if r["kind"] == k)}
                          for k in kinds},
              "llama_server_count_after": count_llama_servers(), "rows": rows}
    verify_no_llama_servers(f"chatguard_{tag}_after")
    return result


def gate_and_score(ev: dict[str, Any], baseline: dict[str, Any] | None) -> tuple[bool, float]:
    """Hard objective gate + ranking score for a candidate eval summary."""
    smoke = ev.get("smoke") or {}
    details = smoke.get("details") or {}
    chat = ev.get("chat_guard_16") or {}
    val48 = float(ev.get("val_pass_at_1") or 0.0)
    mt = float((ev.get("mt_val_16") or {}).get("rate") or 0.0)
    chat_rate = float(chat.get("rate") or 0.0)
    base_chat_pass = int(((baseline or {}).get("chat_guard_16") or {}).get("pass") or 0)
    base_mt = float(((baseline or {}).get("mt_val_16") or {}).get("rate") or 0.0)
    gate = (
        int(smoke.get("role_work_count") or 0) == 0
        and int(smoke.get("pass") or 0) >= 5
        and bool(details.get("P5"))
        and int(chat.get("pass") or 0) >= base_chat_pass
        and val48 >= 0.7083
        and mt >= base_mt
    )
    return gate, val48 + mt + 0.5 * chat_rate


def load_baseline() -> dict[str, Any] | None:
    p = WORK / "eval_v24_baseline_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_evals(gguf: Path, export_dir: Path, smoke_name: str, tag: str) -> dict[str, Any]:
    verify_no_llama_servers(f"eval_{tag}")
    val_dir = export_dir / "val_eval"
    run([PY, str(ROOT / "scripts" / "rft_onpolicy_v24.py"), "--eval-val", "--k", "1",
         "--gguf", str(gguf), "--out-dir", str(val_dir)])
    verify_no_llama_servers(f"eval_{tag}_after_val")
    mt = eval_mtval(gguf, tag)
    cg = eval_chat_guard(gguf, tag)
    smoke_md = export_dir / smoke_name
    run([PY, str(ROOT / "scripts" / "smoke_t3_v23.py"), "--gguf", str(gguf), "--out", str(smoke_md)])
    snap = verify_no_llama_servers(f"eval_{tag}_after_smoke")

    summary: dict[str, Any] = {}
    sj = val_dir / "eval_val_summary.json"
    if sj.exists():
        summary = json.loads(sj.read_text(encoding="utf-8"))
    smoke = parse_smoke(smoke_md)
    mt_public = {k: mt[k] for k in ("n", "pass", "rate", "by_pool")}
    cg_public = {k: cg[k] for k in ("n", "pass", "rate", "by_kind")}
    per_family = summary.get("per_family") or {}
    result = {
        "gguf": str(gguf.relative_to(ROOT)) if str(gguf).startswith(str(ROOT)) else str(gguf),
        "val_pass_at_1": summary.get("pass_at_1"),
        "val_pass_at_k": summary.get("pass_at_k"),
        "val_mean_think_tokens": summary.get("mean_think_tokens"),
        "val_per_family": per_family,
        "val_abstention": (per_family.get("val_abstention") or {}).get("pass_at_1") if isinstance(per_family.get("val_abstention"), dict) else per_family.get("abstention"),
        "val_json_orch": (per_family.get("val_json_orch") or {}).get("pass_at_1") if isinstance(per_family.get("val_json_orch"), dict) else per_family.get("json_orch"),
        "mt_val_16": mt_public,
        "chat_guard_16": cg_public,
        "smoke": smoke,
        "llama_server_count_after": int(snap.get("llama_server_count", count_llama_servers())),
    }
    (export_dir / f"eval_{tag}_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (export_dir / f"mt_val_{tag}_detail.json").write_text(
        json.dumps(mt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (export_dir / f"chat_guard_{tag}_detail.json").write_text(
        json.dumps(cg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status(f"eval_{tag}", {"val_pass_at_1": result["val_pass_at_1"],
                                  "mt_val_rate": mt["rate"], "smoke": smoke})
    print(json.dumps({k: result[k] for k in ("val_pass_at_1", "mt_val_16", "smoke")},
                     ensure_ascii=False, indent=2), flush=True)
    return result


def stage_materialize_base() -> None:
    verify_no_llama_servers("materialize-base")
    if BASE_BF16.exists():
        print(f"base already materialized: {BASE_BF16} (skipping)", flush=True)
        return
    merge_adapters(MODEL_ID, [ROOT / "outputs" / "rft_sft_v24" / "final",
                              ROOT / "outputs" / "dpo_rpo_v24" / "final"], BASE_BF16)
    record_status("materialize_base", {"base_bf16": str(BASE_BF16.relative_to(ROOT))})


def stage_dpo() -> None:
    verify_no_llama_servers("dpo")
    if not BASE_BF16.exists():
        stage_materialize_base()
    if not (DPO_OUT / "final").exists():
        # --init-adapter points at a nonexistent dir: trainer merges an init
        # adapter only when it exists, so fresh LoRA starts exactly on base.
        run([PY, str(ROOT / "scripts" / "train_dpo_rpo_rocm.py"),
             "--model-id", str(BASE_BF16),
             "--init-adapter", str(WORK / "_none_init"),
             "--train-pairs", str(TRAIN_PAIRS),
             "--output-dir", str(DPO_OUT),
             "--epochs", "2", "--lr", "4e-6", "--beta", "0.1", "--rpo-alpha", "1.0",
             "--lora-r", "16", "--lora-alpha", "32", "--grad-accum", "4",
             "--max-len", "2560", "--no-preserve-thinking", "--seed", "42",
             "--save-half-epochs"])
    verify_no_llama_servers("dpo_after_train")
    metrics = {}
    mf = DPO_OUT / "dpo_metrics.json"
    if mf.exists():
        metrics = json.loads(mf.read_text(encoding="utf-8"))
    record_status("dpo", {"metrics": metrics,
                          "ckpts": {t: (DPO_OUT / f"ckpt_{t}").exists() for t in HALF_ORDER}})
    verify_no_llama_servers("dpo_end")


def stage_eval_baseline() -> None:
    if not GGUF_V24.exists():
        raise FileNotFoundError(f"v24 champion GGUF missing: {GGUF_V24}")
    base_dir = WORK / "baseline"
    result = run_evals(GGUF_V24, base_dir, "smoke_v24_baseline.md", "v24_baseline")
    (WORK / "eval_v24_baseline_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status("eval_baseline", {"val_pass_at_1": result["val_pass_at_1"],
                                     "mt_val_rate": (result.get("mt_val_16") or {}).get("rate"),
                                     "chat_guard": result.get("chat_guard_16"),
                                     "smoke": result.get("smoke")})


def _export_candidate(adapter: Path, bf16_dir: Path, gguf: Path) -> None:
    verify_no_llama_servers(f"export_{gguf.stem}")
    if not BASE_BF16.exists():
        raise FileNotFoundError(f"{BASE_BF16} missing; run --stage materialize-base first")
    if not adapter.exists():
        raise FileNotFoundError(f"adapter missing: {adapter}")
    if not gguf.exists():
        merge_adapters(str(BASE_BF16), [adapter], bf16_dir)
        convert_gguf(bf16_dir, gguf)
    delete_bf16(bf16_dir)
    verify_no_llama_servers(f"export_{gguf.stem}_end")


def brake_plan() -> dict[str, Any]:
    """Overfit brake from dpo_metrics.json half_epochs.

    brake_ok = (acc <= 0.90 and mean_margin <= 0.60) per checkpoint.
    Evaluate all brake_ok checkpoints (max 3); if <=1 passed, also evaluate
    the first checkpoint that crossed the brake (max 3 total)."""
    mf = DPO_OUT / "dpo_metrics.json"
    metrics = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    halves = {h.get("stage"): h for h in metrics.get("half_epochs") or []}
    plan: dict[str, Any] = {}
    ok_tags: list[str] = []
    first_crossed: str | None = None
    for tag in HALF_ORDER:
        h = halves.get(tag)
        if h is None:
            plan[tag] = {"present": False, "brake_ok": False}
            continue
        ok = float(h.get("acc") or 0.0) <= 0.90 and float(h.get("mean_margin") or 0.0) <= 0.60
        plan[tag] = {"present": True, "brake_ok": ok, "acc": h.get("acc"),
                     "mean_margin": h.get("mean_margin"), "mean_loss": h.get("mean_loss")}
        if ok:
            ok_tags.append(tag)
        elif first_crossed is None:
            first_crossed = tag
    evaluate = list(ok_tags[:3])
    if len(ok_tags) <= 1 and first_crossed and first_crossed not in evaluate and len(evaluate) < 3:
        evaluate.append(first_crossed)
    return {"checkpoints": plan, "brake_ok_tags": ok_tags,
            "first_crossed": first_crossed, "evaluate_tags": evaluate[:3]}


def stage_brake_plan() -> None:
    verify_no_llama_servers("brake-plan")
    plan = brake_plan()
    (WORK / "brake_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status("brake_plan", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)


def _ep_paths(tag: str) -> tuple[Path, Path, Path]:
    adapter, subdir, gguf_name = EP_CANDIDATES[tag]
    return adapter, WORK / subdir, WORK / subdir / gguf_name


def stage_export_ep(tag: str) -> None:
    adapter, edir, gguf = _ep_paths(tag)
    bf16_dir = WORK / f"_{tag}_bf16"
    _export_candidate(adapter, bf16_dir, gguf)
    record_status(f"export_{tag}", {"gguf": str(gguf.relative_to(ROOT)),
                                     "size_bytes": gguf.stat().st_size})


def stage_eval_ep(tag: str) -> None:
    _, edir, gguf = _ep_paths(tag)
    if not gguf.exists():
        raise FileNotFoundError(f"{tag} GGUF missing ({gguf}); run --stage export-{tag} first")
    run_evals(gguf, edir, f"smoke_v27_{tag}.md", tag)


def _load_eval_file(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _all_evaluated() -> list[tuple[str, Path, dict[str, Any]]]:
    """(name, gguf, eval_summary) for every evaluated v27 candidate."""
    out: list[tuple[str, Path, dict[str, Any]]] = []
    for tag in HALF_ORDER:
        _, edir, gguf = _ep_paths(tag)
        ev = _load_eval_file(edir / f"eval_{tag}_summary.json")
        if gguf.exists() and ev:
            out.append((f"v27_{tag}", gguf, ev))
    for tag, (_scale, subdir, gguf_name) in SOUP_CANDIDATES.items():
        edir = WORK / subdir
        gguf = edir / gguf_name
        ev = _load_eval_file(edir / f"eval_{tag}_summary.json")
        if gguf.exists() and ev:
            out.append((f"v27_{tag}", gguf, ev))
    return out


def _best_gate_checkpoint() -> tuple[str, Path]:
    """Best gate-eligible ep checkpoint (fallback: best score overall)."""
    baseline = load_baseline()
    if baseline is None:
        raise FileNotFoundError("missing baseline eval; run --stage eval-baseline first")
    cands: list[tuple[tuple[int, float], str, Path]] = []
    for tag in HALF_ORDER:
        _, edir, gguf = _ep_paths(tag)
        ev = _load_eval_file(edir / f"eval_{tag}_summary.json")
        if not ev:
            continue
        _gate_full, score = gate_and_score(ev, baseline)
        # Soup-selection gate per brief (no mt_val condition here).
        _sm = ev.get("smoke") or {}
        _base_chat = int(((baseline or {}).get("chat_guard_16") or {}).get("pass") or 0)
        gate = (
            int(_sm.get("role_work_count") or 0) == 0
            and int(_sm.get("pass") or 0) >= 5
            and bool((_sm.get("details") or {}).get("P5"))
            and int((ev.get("chat_guard_16") or {}).get("pass") or 0) >= _base_chat
            and float(ev.get("val_pass_at_1") or 0.0) >= 0.7083
        )
        adapter, _, _ = EP_CANDIDATES[tag]
        cands.append(((1 if gate else 0, score), tag, adapter))
    if not cands:
        raise FileNotFoundError("no evaluated ep candidates; run export/eval stages first")
    cands.sort(reverse=True)
    return cands[0][1], cands[0][2]


def stage_export_soups() -> None:
    best_name, best_adapter = _best_gate_checkpoint()
    verify_no_llama_servers("export_soups")
    for tag, (scale, subdir, gguf_name) in SOUP_CANDIDATES.items():
        edir = WORK / subdir
        gguf = edir / gguf_name
        bf16_dir = WORK / f"_{tag}_bf16"
        if not gguf.exists():
            merge_adapters(str(BASE_BF16), [best_adapter], bf16_dir, scale=scale)
            convert_gguf(bf16_dir, gguf)
        delete_bf16(bf16_dir)
        record_status(f"export_{tag}", {"best_ep": best_name, "scale": scale,
                                         "gguf": str(gguf.relative_to(ROOT)),
                                         "size_bytes": gguf.stat().st_size})
    verify_no_llama_servers("export_soups_end")


def stage_eval_soup(tag: str) -> None:
    _scale, subdir, gguf_name = SOUP_CANDIDATES[tag]
    edir = WORK / subdir
    gguf = edir / gguf_name
    if not gguf.exists():
        raise FileNotFoundError(f"{tag} GGUF missing ({gguf}); run --stage export-soups first")
    run_evals(gguf, edir, f"smoke_v27_{tag}.md", tag)


def stage_select() -> None:
    verify_no_llama_servers("select")
    baseline = load_baseline()
    candidates = _all_evaluated()
    if not candidates:
        raise FileNotFoundError("no evaluated candidates; run export/eval stages first")
    scored: list[tuple[str, Path, dict[str, Any], bool, float]] = []
    for name, gguf, ev in candidates:
        gate, score = gate_and_score(ev, baseline)
        scored.append((name, gguf, ev, gate, score))
    gate_passing = [c for c in scored if c[3]]
    gate_passed = bool(gate_passing)
    pool = gate_passing or scored
    pool.sort(key=lambda c: c[4], reverse=True)
    winner_name, winner_gguf, winner_ev, _wg, _ws = pool[0]
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    if not GGUF_CHAMP.exists() or GGUF_CHAMP.stat().st_size != winner_gguf.stat().st_size:
        shutil.copy2(winner_gguf, GGUF_CHAMP)
    sha = hashlib.sha256(GGUF_CHAMP.read_bytes()).hexdigest()
    cand_table: dict[str, Any] = {}
    for name, gguf, ev, gate, score in scored:
        cand_table[name] = {
            "gguf": str(gguf.relative_to(ROOT)),
            "gate_passed": gate, "score": round(score, 4),
            "val_pass_at_1": ev.get("val_pass_at_1"),
            "val_abstention": ev.get("val_abstention"),
            "val_json_orch": ev.get("val_json_orch"),
            "mt_val_16_rate": (ev.get("mt_val_16") or {}).get("rate"),
            "mt_val_16_by_pool": (ev.get("mt_val_16") or {}).get("by_pool"),
            "chat_guard_pass": (ev.get("chat_guard_16") or {}).get("pass"),
            "chat_guard_rate": (ev.get("chat_guard_16") or {}).get("rate"),
            "chat_guard_by_kind": (ev.get("chat_guard_16") or {}).get("by_kind"),
            "smoke_pass": (ev.get("smoke") or {}).get("pass"),
            "smoke_details": (ev.get("smoke") or {}).get("details"),
            "role_work": (ev.get("smoke") or {}).get("role_work_count"),
            "mean_think_tok": ev.get("val_mean_think_tokens"),
        }
    dpo_metrics: dict[str, Any] = {}
    mf = DPO_OUT / "dpo_metrics.json"
    if mf.exists():
        dpo_metrics = json.loads(mf.read_text(encoding="utf-8"))
    brake = {}
    bp = WORK / "brake_plan.json"
    if bp.exists():
        brake = json.loads(bp.read_text(encoding="utf-8"))
    manifest = {
        "champion": "v27",
        "winner": winner_name,
        "gate_passed": gate_passed,
        "gguf_path": str(GGUF_CHAMP.relative_to(ROOT)),
        "source_gguf_path": str(winner_gguf.relative_to(ROOT)),
        "size_bytes": GGUF_CHAMP.stat().st_size,
        "sha256": sha,
        "selection_rule": ("hard gate: role_work==0 AND smoke>=5 AND P5 AND "
                           "chat_guard_pass>=v24 AND val_48>=0.7083 AND mt_val_16>=v24; "
                           "rank val_48 + mt_val_16 + 0.5*chat_guard_rate"),
        "candidates": cand_table,
        "v24_baseline": baseline,
        "winner_eval": winner_ev,
        "dpo_metrics": dpo_metrics,
        "brake_plan": brake,
        "lineage": {
            "base": "LiquidAI/LFM3-1.7B + merge outputs/rft_sft_v24/final + merge outputs/dpo_rpo_v24/final (v24_champion weights)",
            "dpo_rpo": "fresh LoRA r=16 alpha=32 beta=0.1 rpo_alpha=1.0 lr=4e-6 grad-accum 4 max-len 2560 epochs=2 seed=42 --no-preserve-thinking --save-half-epochs, data/v27_t3/train_v27_dpo.jsonl, ZERO SFT",
            "soup": "best gate-eligible ep LoRA lora_B scaled by 0.50 / 0.65 merged onto _base_v24_bf16",
        },
    }
    (EXP_DIR / "champion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    # Delete ALL temp *_bf16* dirs under the work dir.
    for stale in sorted(WORK.glob("*_bf16*")):
        delete_bf16(stale)
    delete_bf16(BASE_BF16)
    record_status("select", {"winner": winner_name, "gate_passed": gate_passed,
                              "sha256": sha, "llama_server_count": count_llama_servers()})
    print(json.dumps({"winner": winner_name, "gate_passed": gate_passed, "sha256": sha,
                      "candidates": cand_table}, ensure_ascii=False, indent=2), flush=True)


STAGES: dict[str, Any] = {
    "materialize-base": stage_materialize_base,
    "dpo": stage_dpo,
    "eval-baseline": stage_eval_baseline,
    "brake-plan": stage_brake_plan,
    "export-soups": stage_export_soups,
    "eval-soup050": lambda: stage_eval_soup("soup050"),
    "eval-soup065": lambda: stage_eval_soup("soup065"),
    "select": stage_select,
}
for _t in HALF_ORDER:
    STAGES[f"export-{_t}"] = (lambda t=_t: stage_export_ep(t))
    STAGES[f"eval-{_t}"] = (lambda t=_t: stage_eval_ep(t))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    args = parser.parse_args()
    STAGES[args.stage]()
    verify_no_llama_servers(f"end:{args.stage}")


if __name__ == "__main__":
    main()
