"""Stage 8 (v26) pure on-policy DPO+RPO from v24_champion (RX 7600 ROCm).

Stages (run foreground, one stage per invocation):
  materialize-base  LFM3-1.7B + rft_sft_v24/final + dpo_rpo_v24/final
                     -> outputs/v26_work/_base_v24_bf16
  dpo               train_dpo_rpo_rocm.py directly on the BF16 base (ZERO SFT,
                     --no-preserve-thinking, 2 epochs, ckpt_ep1 + final)
  eval-baseline     v24_champion on mt_val_16 (multi-turn, --jinja
                     --no-reasoning-preserve)
  export-ep1        merge ckpt_ep1 -> _ep1_bf16 -> Q8_0 GGUF; DELETE bf16
  export-ep2        merge final   -> _ep2_bf16 -> Q8_0 GGUF; DELETE bf16
  eval-ep1/eval-ep2 val_structural_48 (rft protocol) + mt_val_16 + smoke
  export-soup       0.65-scaled best-ep LoRA merged on base -> Q8_0; DELETE bf16s
  eval-soup         same eval trio on the soup GGUF
  select            winner -> outputs/export_v26_champion + manifest; DELETE base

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
WORK = ROOT / "outputs" / "v26_work"
BASE_BF16 = WORK / "_base_v24_bf16"
EP1_BF16 = WORK / "_ep1_bf16"
EP2_BF16 = WORK / "_ep2_bf16"
SOUP_BF16 = WORK / "_soup065_bf16"
DPO_OUT = ROOT / "outputs" / "dpo_rpo_v26"
EXP_DIR = ROOT / "outputs" / "export_v26_champion"
GGUF_CHAMP = EXP_DIR / "v26_champion_q8_0.gguf"
GGUF_V24 = ROOT / "outputs" / "export_v24_champion" / "v24_champion_q8_0.gguf"
EP1_DIR = WORK / "ep1"
EP2_DIR = WORK / "ep2"
SOUP_DIR = WORK / "soup065"
GGUF_EP1 = EP1_DIR / "v26_ep1_q8_0.gguf"
GGUF_EP2 = EP2_DIR / "v26_ep2_q8_0.gguf"
GGUF_SOUP = SOUP_DIR / "v26_soup_065_q8_0.gguf"
MODEL_ID = "LiquidAI/LFM3-1.7B"
LLAMA_BIN_DIR = ROOT / ".tools" / "llama-vulkan-b12939"
CONVERT_SCRIPT = ROOT / ".tools" / "llama.cpp-convert" / "convert_hf_to_gguf.py"
STATUS = WORK / "stage_status_v26.json"
MT_VAL = ROOT / "data" / "v26_t3" / "mt_val_16.jsonl"
PORT = 18127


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


def run_evals(gguf: Path, export_dir: Path, smoke_name: str, tag: str) -> dict[str, Any]:
    verify_no_llama_servers(f"eval_{tag}")
    val_dir = export_dir / "val_eval"
    run([PY, str(ROOT / "scripts" / "rft_onpolicy_v24.py"), "--eval-val", "--k", "1",
         "--gguf", str(gguf), "--out-dir", str(val_dir)])
    verify_no_llama_servers(f"eval_{tag}_after_val")
    mt = eval_mtval(gguf, tag)
    smoke_md = export_dir / smoke_name
    run([PY, str(ROOT / "scripts" / "smoke_t3_v23.py"), "--gguf", str(gguf), "--out", str(smoke_md)])
    snap = verify_no_llama_servers(f"eval_{tag}_after_smoke")

    summary: dict[str, Any] = {}
    sj = val_dir / "eval_val_summary.json"
    if sj.exists():
        summary = json.loads(sj.read_text(encoding="utf-8"))
    smoke = parse_smoke(smoke_md)
    mt_public = {k: mt[k] for k in ("n", "pass", "rate", "by_pool")}
    result = {
        "gguf": str(gguf.relative_to(ROOT)) if str(gguf).startswith(str(ROOT)) else str(gguf),
        "val_pass_at_1": summary.get("pass_at_1"),
        "val_pass_at_k": summary.get("pass_at_k"),
        "val_mean_think_tokens": summary.get("mean_think_tokens"),
        "val_per_family": summary.get("per_family"),
        "mt_val_16": mt_public,
        "smoke": smoke,
        "llama_server_count_after": int(snap.get("llama_server_count", count_llama_servers())),
    }
    (export_dir / f"eval_{tag}_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (export_dir / f"mt_val_{tag}_detail.json").write_text(
        json.dumps(mt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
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
             "--train-pairs", str(ROOT / "data" / "v26_t3" / "train_v26_dpo.jsonl"),
             "--output-dir", str(DPO_OUT),
             "--epochs", "2", "--lr", "6e-6", "--beta", "0.1", "--rpo-alpha", "0.75",
             "--lora-r", "16", "--lora-alpha", "32", "--grad-accum", "4",
             "--max-len", "2560", "--no-preserve-thinking", "--seed", "42"])
    verify_no_llama_servers("dpo_after_train")
    metrics = {}
    mf = DPO_OUT / "dpo_metrics.json"
    if mf.exists():
        metrics = json.loads(mf.read_text(encoding="utf-8"))
    record_status("dpo", {"metrics": metrics,
                          "ckpt_ep1_exists": (DPO_OUT / "ckpt_ep1").exists()})
    verify_no_llama_servers("dpo_end")


def stage_eval_baseline() -> None:
    if not GGUF_V24.exists():
        raise FileNotFoundError(f"v24 champion GGUF missing: {GGUF_V24}")
    mt = eval_mtval(GGUF_V24, "v24_baseline")
    base_summary = {
        "gguf": str(GGUF_V24.relative_to(ROOT)),
        "val_pass_at_1": 0.7292,
        "val_source": "rft_onpolicy_v24.py --eval-val --k 1 (Stage-6 protocol, pre-existing)",
        "mt_val_16": {k: mt[k] for k in ("n", "pass", "rate", "by_pool")},
        "llama_server_count_after": count_llama_servers(),
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "eval_v24_baseline_summary.json").write_text(
        json.dumps(base_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (WORK / "mt_val_v24_baseline_detail.json").write_text(
        json.dumps(mt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status("eval_baseline", base_summary)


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


def stage_export_ep1() -> None:
    _export_candidate(DPO_OUT / "ckpt_ep1", EP1_BF16, GGUF_EP1)
    record_status("export_ep1", {"gguf": str(GGUF_EP1.relative_to(ROOT)), "size_bytes": GGUF_EP1.stat().st_size})


def stage_export_ep2() -> None:
    _export_candidate(DPO_OUT / "final", EP2_BF16, GGUF_EP2)
    record_status("export_ep2", {"gguf": str(GGUF_EP2.relative_to(ROOT)), "size_bytes": GGUF_EP2.stat().st_size})


def _load_eval(tag: str, export_dir: Path) -> dict[str, Any]:
    p = export_dir / f"eval_{tag}_summary.json"
    if not p.exists():
        raise FileNotFoundError(f"missing {p}; run --stage eval-{tag} first")
    return json.loads(p.read_text(encoding="utf-8"))


def _best_ep() -> tuple[str, Path]:
    """Best epoch by (role_work==0, val48 + mt_val) among evaluated ep1/ep2."""
    cands = []
    for name, adapter, gguf, edir in (("ep1", DPO_OUT / "ckpt_ep1", GGUF_EP1, EP1_DIR),
                                      ("ep2", DPO_OUT / "final", GGUF_EP2, EP2_DIR)):
        ev_path = edir / f"eval_{name}_summary.json"
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        val = float(ev.get("val_pass_at_1") or 0.0)
        mt = float((ev.get("mt_val_16") or {}).get("rate") or 0.0)
        rw = int((ev.get("smoke") or {}).get("role_work_count") or 0)
        cands.append(((0 if rw > 0 else 1, val + mt), name, adapter))
    if not cands:
        raise FileNotFoundError("no evaluated ep candidates; run eval-ep1/eval-ep2 first")
    cands.sort(reverse=True)
    return cands[0][1], cands[0][2]


def stage_export_soup() -> None:
    best_name, best_adapter = _best_ep()
    verify_no_llama_servers("export_soup")
    if not GGUF_SOUP.exists():
        merge_adapters(str(BASE_BF16), [best_adapter], SOUP_BF16, scale=0.65)
        convert_gguf(SOUP_BF16, GGUF_SOUP)
    delete_bf16(SOUP_BF16)
    record_status("export_soup", {"best_ep": best_name,
                                  "gguf": str(GGUF_SOUP.relative_to(ROOT)),
                                  "size_bytes": GGUF_SOUP.stat().st_size})
    verify_no_llama_servers("export_soup_end")


def stage_eval_ep1() -> None:
    if not GGUF_EP1.exists():
        raise FileNotFoundError(f"ep1 GGUF missing ({GGUF_EP1}); run --stage export-ep1 first")
    run_evals(GGUF_EP1, EP1_DIR, "smoke_v26_ep1.md", "ep1")


def stage_eval_ep2() -> None:
    if not GGUF_EP2.exists():
        raise FileNotFoundError(f"ep2 GGUF missing ({GGUF_EP2}); run --stage export-ep2 first")
    run_evals(GGUF_EP2, EP2_DIR, "smoke_v26_ep2.md", "ep2")


def stage_eval_soup() -> None:
    if not GGUF_SOUP.exists():
        raise FileNotFoundError(f"soup GGUF missing ({GGUF_SOUP}); run --stage export-soup first")
    run_evals(GGUF_SOUP, SOUP_DIR, "smoke_v26_soup065.md", "soup")


def stage_select() -> None:
    verify_no_llama_servers("select")
    candidates: list[tuple[str, Path, dict[str, Any]]] = []
    for name, gguf, edir, tag in (("v26_ep1", GGUF_EP1, EP1_DIR, "ep1"),
                                  ("v26_ep2", GGUF_EP2, EP2_DIR, "ep2"),
                                  ("v26_soup_065", GGUF_SOUP, SOUP_DIR, "soup")):
        if gguf.exists() and (edir / f"eval_{tag}_summary.json").exists():
            candidates.append((name, gguf, _load_eval(tag, edir)))
    if not candidates:
        raise FileNotFoundError("no evaluated candidates; run export/eval stages first")

    def key(ev: dict[str, Any]) -> tuple[int, int, float]:
        val = float(ev.get("val_pass_at_1") or 0.0)
        mt = float((ev.get("mt_val_16") or {}).get("rate") or 0.0)
        rw = int((ev.get("smoke") or {}).get("role_work_count") or 0)
        gate = 0 if (rw > 0 or val < 0.7083) else 1
        return (gate, int(round((val + mt) * 1000)), val)

    candidates.sort(key=lambda c: key(c[2]), reverse=True)
    winner_name, winner_gguf, winner_ev = candidates[0]
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    if not GGUF_CHAMP.exists() or GGUF_CHAMP.stat().st_size != winner_gguf.stat().st_size:
        shutil.copy2(winner_gguf, GGUF_CHAMP)
    sha = hashlib.sha256(GGUF_CHAMP.read_bytes()).hexdigest()
    cand_table = {}
    for name, gguf, ev in candidates:
        cand_table[name] = {
            "gguf": str(gguf.relative_to(ROOT)),
            "val_pass_at_1": ev.get("val_pass_at_1"),
            "mt_val_16_rate": (ev.get("mt_val_16") or {}).get("rate"),
            "smoke_pass": (ev.get("smoke") or {}).get("pass"),
            "role_work": (ev.get("smoke") or {}).get("role_work_count"),
            "mean_think_tok": ev.get("val_mean_think_tokens"),
        }
    baseline_path = WORK / "eval_v24_baseline_summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    dpo_metrics = {}
    mf = DPO_OUT / "dpo_metrics.json"
    if mf.exists():
        dpo_metrics = json.loads(mf.read_text(encoding="utf-8"))
    manifest = {
        "champion": "v26",
        "winner": winner_name,
        "gguf_path": str(GGUF_CHAMP.relative_to(ROOT)),
        "source_gguf_path": str(winner_gguf.relative_to(ROOT)),
        "size_bytes": GGUF_CHAMP.stat().st_size,
        "sha256": sha,
        "selection_rule": "max (role_work==0 AND val_structural_48>=0.7083 gate, mt_val_16 + val_48)",
        "candidates": cand_table,
        "v24_baseline": baseline,
        "winner_eval": winner_ev,
        "dpo_metrics": dpo_metrics,
        "lineage": {
            "base": "LiquidAI/LFM3-1.7B + merge outputs/rft_sft_v24/final + merge outputs/dpo_rpo_v24/final (v24_champion weights)",
            "dpo_rpo": "fresh LoRA r=16 alpha=32 beta=0.1 rpo_alpha=0.75 lr=6e-6 grad-accum 4 max-len 2560 epochs=2 seed=42 --no-preserve-thinking, data/v26_t3/train_v26_dpo.jsonl (320 pairs), ZERO SFT",
            "soup": "best-epoch LoRA lora_B scaled by 0.65 merged onto _base_v24_bf16" ,
        },
    }
    (EXP_DIR / "champion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    delete_bf16(BASE_BF16)
    delete_bf16(EP1_BF16)
    delete_bf16(EP2_BF16)
    delete_bf16(SOUP_BF16)
    record_status("select", {"winner": winner_name, "sha256": sha,
                             "llama_server_count": count_llama_servers()})
    print(json.dumps({"winner": winner_name, "sha256": sha, "candidates": cand_table},
                     ensure_ascii=False, indent=2), flush=True)


STAGES = {
    "materialize-base": stage_materialize_base,
    "dpo": stage_dpo,
    "eval-baseline": stage_eval_baseline,
    "export-ep1": stage_export_ep1,
    "export-ep2": stage_export_ep2,
    "eval-ep1": stage_eval_ep1,
    "eval-ep2": stage_eval_ep2,
    "export-soup": stage_export_soup,
    "eval-soup": stage_eval_soup,
    "select": stage_select,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    args = parser.parse_args()
    STAGES[args.stage]()
    verify_no_llama_servers(f"end:{args.stage}")


if __name__ == "__main__":
    main()
