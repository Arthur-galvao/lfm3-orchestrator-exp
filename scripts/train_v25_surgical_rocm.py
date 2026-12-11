"""Stage 7A warm-start surgical training from v24_champion (RX 7600 ROCm).

Stages (run foreground, one stage per invocation):
  materialize-base   LFM3-1.7B + merge rft_sft_v24/final + merge dpo_rpo_v24/final
                     -> outputs/v25_work/_base_v24_bf16
  sft                fresh LoRA r=32 micro-SFT (1 ep, lr 2.5e-5, grad-accum 16)
                     on data/v25_t3 -> outputs/sft_v25/final; merge ->
                     _sft_v25_bf16; convert Q8_0 -> export_v25_sft; DELETE base bf16
  eval-sft           val_structural_48 (--eval-val --k 1) + smoke_t3_v23 on the SFT GGUF
  dpo                DPO+RPO (r=16, beta 0.1, rpo_alpha 1.0, lr 1.5e-6, 1 ep) on the
                     merged SFT weights -> outputs/dpo_rpo_v25/final; merge ->
                     _rpo_v25_bf16; convert Q8_0 -> export_v25_rpo;
                     DELETE _sft_v25_bf16 and _rpo_v25_bf16
  eval-rpo           val_structural_48 + smoke_t3_v23 on the RPO GGUF
  select             pick stronger GGUF -> outputs/export_v25_champion + manifest

Every stage verifies llama_server_count == 0 on entry; eval stages re-verify
on exit. Temporary BF16 dirs are deleted immediately after GGUF conversion.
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
WORK = ROOT / "outputs" / "v25_work"
BASE_BF16 = WORK / "_base_v24_bf16"
SFT_BF16 = WORK / "_sft_v25_bf16"
RPO_BF16 = WORK / "_rpo_v25_bf16"
SFT_OUT = ROOT / "outputs" / "sft_v25"
DPO_OUT = ROOT / "outputs" / "dpo_rpo_v25"
EXP_SFT = ROOT / "outputs" / "export_v25_sft"
EXP_RPO = ROOT / "outputs" / "export_v25_rpo"
EXP_CHAMP = ROOT / "outputs" / "export_v25_champion"
GGUF_SFT = EXP_SFT / "v25_sft_q8_0.gguf"
GGUF_RPO = EXP_RPO / "v25_rpo_q8_0.gguf"
GGUF_CHAMP = EXP_CHAMP / "v25_champion_q8_0.gguf"
MODEL_ID = "LiquidAI/LFM3-1.7B"
LLAMA_BIN_DIR = ROOT / ".tools" / "llama-vulkan-b12939"
CONVERT_SCRIPT = ROOT / ".tools" / "llama.cpp-convert" / "convert_hf_to_gguf.py"
STATUS = WORK / "stage_status_v25.json"


def env_with_llama() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{LLAMA_BIN_DIR};{env.get('PATH', '')}"
    # Smoke/eval scripts print modelraw text (may contain emoji) to a cp1252 console.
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
        candidates = [template_src, ROOT / "outputs" / "rft_sft_v24" / "final" / "chat_template.jinja",
                      ROOT / "outputs" / "dpo_rpo_v24" / "final" / "chat_template.jinja"]
        for c in candidates:
            if c is not None and Path(c).exists():
                shutil.copy2(c, tmpl)
                break


def merge_adapters(base_dir_or_id: str, adapters: list[Path], out_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base {base_dir_or_id} (CPU bf16) + merging {[str(a) for a in adapters]}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir_or_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_dir_or_id, dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=True, use_kernels=False,
    )
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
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


def run_evals(gguf: Path, export_dir: Path, smoke_name: str, tag: str) -> dict[str, Any]:
    verify_no_llama_servers(f"eval_{tag}")
    val_dir = export_dir / "val_eval"
    run([PY, str(ROOT / "scripts" / "rft_onpolicy_v24.py"), "--eval-val", "--k", "1",
         "--gguf", str(gguf), "--out-dir", str(val_dir)])
    verify_no_llama_servers(f"eval_{tag}_after_val")
    smoke_md = export_dir / smoke_name
    run([PY, str(ROOT / "scripts" / "smoke_t3_v23.py"), "--gguf", str(gguf), "--out", str(smoke_md)])
    snap = verify_no_llama_servers(f"eval_{tag}_after_smoke")

    summary: dict[str, Any] = {}
    sj = val_dir / "eval_val_summary.json"
    if sj.exists():
        summary = json.loads(sj.read_text(encoding="utf-8"))
    smoke = parse_smoke(smoke_md)
    result = {
        "gguf": str(gguf),
        "val_pass_at_1": summary.get("pass_at_1"),
        "val_pass_at_k": summary.get("pass_at_k"),
        "val_mean_think_tokens": summary.get("mean_think_tokens"),
        "val_per_family": summary.get("per_family"),
        "smoke": smoke,
        "llama_server_count_after": int(snap.get("llama_server_count", count_llama_servers())),
    }
    (export_dir / f"eval_{tag}_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status(f"eval_{tag}", result)
    print(json.dumps({k: result[k] for k in ("val_pass_at_1", "val_mean_think_tokens", "smoke")},
                     ensure_ascii=False, indent=2), flush=True)
    return result


def stage_materialize_base() -> None:
    verify_no_llama_servers("materialize-base")
    if BASE_BF16.exists():
        print(f"base already materialized: {BASE_BF16} (skipping)", flush=True)
        return
    merge_adapters(MODEL_ID, [ROOT / "outputs" / "rft_sft_v24" / "final",
                              ROOT / "outputs" / "dpo_rpo_v24" / "final"], BASE_BF16)
    record_status("materialize_base", {"base_bf16": str(BASE_BF16)})


def stage_sft() -> None:
    verify_no_llama_servers("sft")
    if not BASE_BF16.exists():
        stage_materialize_base()
    final = SFT_OUT / "final"
    if not final.exists():
        run([PY, str(ROOT / "scripts" / "train_sft_v20_rocm.py"),
             "--model-id", str(BASE_BF16),
             "--data", str(ROOT / "data" / "v25_t3" / "train_v25_sft.jsonl"),
             "--val-data", str(ROOT / "data" / "v25_t3" / "val_v25_sft.jsonl"),
             "--output-dir", str(SFT_OUT),
             "--epochs", "1", "--lr", "2.5e-5", "--grad-accum", "16",
             "--lora-r", "32", "--lora-alpha", "64", "--lora-dropout", "0.05",
             "--neftune-alpha", "0", "--warmup-ratio", "0.08",
             "--max-len", "2560", "--seed", "42"])
    verify_no_llama_servers("sft_after_train")
    if not GGUF_SFT.exists():
        merge_adapters(str(BASE_BF16), [final], SFT_BF16)
        convert_gguf(SFT_BF16, GGUF_SFT)
    delete_bf16(BASE_BF16)
    metrics = {}
    mf = SFT_OUT / "sft_metrics.json"
    if mf.exists():
        metrics = json.loads(mf.read_text(encoding="utf-8"))
    record_status("sft", {"gguf": str(GGUF_SFT), "size_bytes": GGUF_SFT.stat().st_size,
                          "val_nll_checkpoints": metrics.get("checkpoints"),
                          "peak_vram_gb": metrics.get("peak_vram_gb")})
    verify_no_llama_servers("sft_end")


def stage_eval_sft() -> None:
    if not GGUF_SFT.exists():
        raise FileNotFoundError(f"SFT GGUF missing ({GGUF_SFT}); run --stage sft first")
    run_evals(GGUF_SFT, EXP_SFT, "smoke_v25_sft.md", "sft")


def stage_dpo() -> None:
    verify_no_llama_servers("dpo")
    if not SFT_BF16.exists():
        raise FileNotFoundError(
            f"{SFT_BF16} missing (SFT stage keeps it for DPO warm-start); cannot proceed")
    if not (DPO_OUT / "final").exists():
        # --init-adapter points at a nonexistent dir: the trainer merges an init
        # adapter only when it exists, so the fresh LoRA starts exactly on the
        # merged SFT weights in --model-id.
        run([PY, str(ROOT / "scripts" / "train_dpo_rpo_rocm.py"),
             "--model-id", str(SFT_BF16),
             "--init-adapter", str(WORK / "_no_init_adapter"),
             "--train-pairs", str(ROOT / "data" / "v25_t3" / "train_v25_dpo.jsonl"),
             "--output-dir", str(DPO_OUT),
             "--epochs", "1", "--lr", "1.5e-6", "--beta", "0.1", "--rpo-alpha", "1.0",
             # grad-accum 4 (not 8): hw_guard checks every 12 opt steps; with 8 the
             # hotspot crossed cooldown(95C)->abort(104C) between checks at step 12.
             "--lora-r", "16", "--lora-alpha", "32", "--grad-accum", "4",
             "--max-len", "2560", "--seed", "42"])
    verify_no_llama_servers("dpo_after_train")
    if not GGUF_RPO.exists():
        merge_adapters(str(SFT_BF16), [DPO_OUT / "final"], RPO_BF16)
        convert_gguf(RPO_BF16, GGUF_RPO)
    delete_bf16(SFT_BF16)
    delete_bf16(RPO_BF16)
    record_status("dpo", {"gguf": str(GGUF_RPO), "size_bytes": GGUF_RPO.stat().st_size})
    verify_no_llama_servers("dpo_end")


def stage_eval_rpo() -> None:
    if not GGUF_RPO.exists():
        raise FileNotFoundError(f"RPO GGUF missing ({GGUF_RPO}); run --stage dpo first")
    run_evals(GGUF_RPO, EXP_RPO, "smoke_v25_rpo.md", "rpo")


def _load_eval(tag: str, export_dir: Path) -> dict[str, Any]:
    p = export_dir / f"eval_{tag}_summary.json"
    if not p.exists():
        raise FileNotFoundError(f"missing {p}; run --stage eval-{tag} first")
    return json.loads(p.read_text(encoding="utf-8"))


def stage_select() -> None:
    verify_no_llama_servers("select")
    ev_sft = _load_eval("sft", EXP_SFT)
    ev_rpo = _load_eval("rpo", EXP_RPO)

    def key(ev: dict[str, Any]) -> tuple[float, int, int]:
        val = float(ev.get("val_pass_at_1") or 0.0)
        smoke_pass = int((ev.get("smoke") or {}).get("pass") or 0)
        role_work = int((ev.get("smoke") or {}).get("role_work_count") or 0)
        # zero role=work is a hard gate, then val, then smoke.
        return (0 if role_work > 0 else 1, val, smoke_pass)

    candidates = [("v25_rpo", GGUF_RPO, ev_rpo), ("v25_sft", GGUF_SFT, ev_sft)]
    candidates.sort(key=lambda c: key(c[2]), reverse=True)
    winner_name, winner_gguf, winner_ev = candidates[0]
    EXP_CHAMP.mkdir(parents=True, exist_ok=True)
    if not GGUF_CHAMP.exists() or GGUF_CHAMP.stat().st_size != winner_gguf.stat().st_size:
        shutil.copy2(winner_gguf, GGUF_CHAMP)
    sha = hashlib.sha256(GGUF_CHAMP.read_bytes()).hexdigest()
    metrics: dict[str, Any] = {}
    mf = SFT_OUT / "sft_metrics.json"
    if mf.exists():
        m = json.loads(mf.read_text(encoding="utf-8"))
        metrics = {"val_nll_checkpoints": m.get("checkpoints"), "best_val_nll": m.get("best_val_nll"),
                   "peak_vram_gb": m.get("peak_vram_gb"), "samples": m.get("samples")}
    manifest = {
        "champion": "v25",
        "winner": winner_name,
        "gguf_path": str(GGUF_CHAMP.relative_to(ROOT)),
        "source_gguf_path": str(winner_gguf.relative_to(ROOT)),
        "size_bytes": GGUF_CHAMP.stat().st_size,
        "sha256": sha,
        "selection_rule": "max (role_work==0 gate, val_structural_48 pass_at_1, smoke_6 pass)",
        "candidates": {
            "v25_sft": {"gguf": str(GGUF_SFT.relative_to(ROOT)), "eval": ev_sft},
            "v25_rpo": {"gguf": str(GGUF_RPO.relative_to(ROOT)), "eval": ev_rpo},
        },
        "sft_train_metrics": metrics,
        "winner_eval": winner_ev,
        "lineage": {
            "base": "LiquidAI/LFM3-1.7B + merge outputs/rft_sft_v24/final + merge outputs/dpo_rpo_v24/final (v24_champion weights)",
            "sft": "fresh LoRA r=32 alpha=64 lr=2.5e-5 grad-accum 16, 1 epoch, data/v25_t3/train_v25_sft.jsonl (640 rows)",
            "dpo_rpo": "fresh LoRA r=16 beta=0.1 rpo_alpha=1.0 lr=1.5e-6, 1 epoch, data/v25_t3/train_v25_dpo.jsonl (360 pairs)",
        },
    }
    (EXP_CHAMP / "champion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    record_status("select", {"winner": winner_name, "sha256": sha,
                             "llama_server_count": count_llama_servers()})
    print(json.dumps({"winner": winner_name, "sha256": sha,
                      "val_pass_at_1": winner_ev.get("val_pass_at_1"),
                      "smoke_pass": (winner_ev.get("smoke") or {}).get("pass"),
                      "role_work": (winner_ev.get("smoke") or {}).get("role_work_count"),
                      "mean_think_tok": winner_ev.get("val_mean_think_tokens")}, indent=2), flush=True)


STAGES = {
    "materialize-base": stage_materialize_base,
    "sft": stage_sft,
    "eval-sft": stage_eval_sft,
    "dpo": stage_dpo,
    "eval-rpo": stage_eval_rpo,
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
