"""Elitist (1+lambda) EGGROLL trainer: CRN evaluation, winner-stays-parent selection.

Unlike the un-elitist trainers, every generation evaluates the current parent
(id=0) AND all `pop_size` antithetic low-rank children on the exact same
stratified batch with identical per-prompt seeds (Common Random Numbers), then
promotes the winning instance to be the next generation's parent. A child only
wins if it beats the parent by `min_margin`; otherwise the parent survives
unchanged and sigma contracts (with an escape bump after 4 stalls).

Two-stage evaluation (fast + low-noise):
  Stage 1: one CPU llama-server hot-swapping parent + child GGUF LoRAs; store
           (raw, det_dict) per candidate on the shared batch.
  Stage 2: optional Inkling-2-Mini 4-axis judge on parent + top-`judge_topk`
           children by det, reusing the already-parsed JSON from Stage 1.

Resumable: `output_dir/latest/` holds the parent adapter, `output_dir/state.json`
holds start_gen / sigma_rel / best_val / wins / stalls. Both are written after
every generation, so an interrupted run continues from the last completed gen.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetensors.torch import load_file, save_file  # noqa: E402

from scripts.train_eggroll_llamacpp import (  # noqa: E402
    activate_lora,
    build_perturbed_tensors,
    generate_one_gguf,
    save_adapter_dir,
    save_peft_and_convert_gguf,
    start_lora_server,
)
from scripts.train_eggroll_rx7600 import (  # noqa: E402
    build_training_pool,
    deterministic_fitness_with_hygiene,
    query_inkling_4axis,
    start_inkling_judge,
)
from src.contract import MODEL_ID  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def param_scales_from_state(state: dict[str, Any]) -> dict[str, float]:
    """Relative-norm scales (sigma_rel is applied to these)."""
    import torch

    return {
        k: max(float(torch.as_tensor(t, dtype=torch.float32).norm().item()), 1e-2)
        for k, t in state.items()
    }


def rank_topk_children(det_scores: Sequence[float], judge_topk: int) -> list[int]:
    """Parent id 0 plus the top-`judge_topk` children ranked by mean det score."""
    if judge_topk <= 0 or len(det_scores) <= 1:
        return [0]
    children = sorted(range(1, len(det_scores)), key=lambda i: (-float(det_scores[i]), i))
    return [0] + children[:judge_topk]


def select_next_parent(
    parent_state: dict[str, Any],
    param_scales: dict[str, float],
    totals: Sequence[float],
    child_states: Sequence[dict[str, Any]],
    *,
    sigma_rel: float,
    sigma_init: float,
    sigma_min: float,
    sigma_max: float,
    min_margin: float,
    wins: int,
    stalls: int,
) -> dict[str, Any]:
    """Pure elitist (1+lambda) selection step; returns the full next-parent state.

    `totals[0]` is the parent's score, `totals[1:]` the children's (unjudged
    children are marked -1.0 and are therefore ineligible). A strict margin is
    required to replace the parent; ties always favour the incumbent.
    """
    if len(totals) < 2:
        raise ValueError("totals must contain parent (id=0) and at least one child")
    if len(child_states) < len(totals) - 1:
        raise ValueError("one child state is required per child score")

    parent_total = float(totals[0])
    best_child_idx = max(range(1, len(totals)), key=lambda i: float(totals[i]))
    best_child_total = float(totals[best_child_idx])
    improved = best_child_total > parent_total + float(min_margin)

    if improved:
        next_state = child_states[best_child_idx - 1]
        next_scales = param_scales_from_state(next_state)
        next_sigma = min(sigma_max, sigma_rel * 1.05)
        winner_idx = best_child_idx
        wins += 1
        stalls = 0
    else:
        next_state = parent_state
        next_scales = dict(param_scales)
        next_sigma = max(sigma_min, sigma_rel * 0.92)
        winner_idx = 0
        stalls += 1
        if stalls >= 4:
            next_sigma = min(sigma_max, max(next_sigma * 1.35, sigma_init * 0.70))
            stalls = 0

    return {
        "parent_state": next_state,
        "param_scales": next_scales,
        "sigma_rel": next_sigma,
        "wins": wins,
        "stalls": stalls,
        "winner_idx": winner_idx,
        "best_child_idx": best_child_idx,
        "best_child_total": best_child_total,
        "parent_total": parent_total,
        "improved": improved,
    }


def can_resume(output_dir: Path) -> bool:
    return (
        (output_dir / "latest" / "adapter_model.safetensors").exists()
        and (output_dir / "state.json").exists()
    )


def save_state(
    output_dir: Path,
    parent_state: dict[str, Any],
    meta: dict[str, Any],
    adapter_config: dict[str, Any] | None = None,
    init_adapter: Path | None = None,
) -> None:
    """Write `latest/` adapter + `state.json`; both are required for --resume."""
    out = Path(output_dir)
    latest = out / "latest"
    if adapter_config is not None and init_adapter is not None:
        save_adapter_dir(latest, parent_state, adapter_config, init_adapter)
    else:
        latest.mkdir(parents=True, exist_ok=True)
        save_file(parent_state, str(latest / "adapter_model.safetensors"))
    (out / "state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_state(output_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    out = Path(output_dir)
    state = load_file(str(out / "latest" / "adapter_model.safetensors"))
    meta = json.loads((out / "state.json").read_text(encoding="utf-8"))
    return state, meta


def build_val_slice(root: Path) -> list[dict[str, Any]]:
    """16 fixed held-out items: 6+6 from val.jsonl, 2+2 from val_conflicts_v4."""
    val_clean = [
        json.loads(line) for line in (root / "data/val.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    val_conf = [
        json.loads(line)
        for line in (root / "data/val_conflicts_v4.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clar = [r for r in val_clean if r["gold"]["expected_mode"] == "clarify"][:6]
    disp = [r for r in val_clean if r["gold"]["expected_mode"] == "dispatch"][:6]
    cclar = [r for r in val_conf if r["gold"]["expected_mode"] == "clarify"][:2]
    cdisp = [r for r in val_conf if r["gold"]["expected_mode"] == "dispatch"][:2]
    return clar + disp + cclar + cdisp


def score_candidate(
    rows: list[dict[str, Any]],
    det_dicts: list[dict[str, Any]],
    *,
    use_judge: bool = False,
    judge_port: int | None = None,
    det_weight: float = 0.50,
    judge_weight: float = 0.50,
) -> dict[str, float]:
    """Combine Stage-1 det with optional Stage-2 judge on the same parsed JSON."""
    tots: list[float] = []
    a_s: list[float] = []
    b_s: list[float] = []
    c_s: list[float] = []
    d_s: list[float] = []
    j_oks: list[float] = []
    for row, d in zip(rows, det_dicts):
        det = float(d["det"])
        if use_judge and judge_port is not None:
            if d.get("mode_ok") and d.get("parsed_json") is not None:
                j = query_inkling_4axis(judge_port, row, d["parsed_json"])
                j_mean = float(j["mean"])
                a_s.append(float(j["a"]))
                b_s.append(float(j["b"]))
                c_s.append(float(j["c"]))
                d_s.append(float(j["d"]))
                j_oks.append(float(j["ok"]))
            else:
                j_mean = 0.0
                a_s.append(0.0)
                b_s.append(0.0)
                c_s.append(0.0)
                d_s.append(0.0)
            tots.append(det_weight * det + judge_weight * j_mean)
        else:
            tots.append(det)

    n = max(1, len(tots))
    return {
        "total": sum(tots) / n,
        "det": sum(float(d["det"]) for d in det_dicts) / max(1, len(det_dicts)),
        "a": sum(a_s) / max(1, len(a_s)) if a_s else 0.0,
        "b": sum(b_s) / max(1, len(b_s)) if b_s else 0.0,
        "c": sum(c_s) / max(1, len(c_s)) if c_s else 0.0,
        "d": sum(d_s) / max(1, len(d_s)) if d_s else 0.0,
        "j_ok": sum(j_oks) / max(1, len(j_oks)) if j_oks else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-gguf", type=Path, default=ROOT / "outputs/export_base/lfm3_base_q8_0.gguf")
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/soup_a25")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eggroll_v6_elitist")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--pop-size", type=int, default=6, help="Even number of antithetic children")
    parser.add_argument("--batch-prompts", type=int, default=6)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sigma-init", type=float, default=0.04)
    parser.add_argument("--sigma-min", type=float, default=0.008)
    parser.add_argument("--sigma-max", type=float, default=0.09)
    parser.add_argument("--min-margin", type=float, default=0.002)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--use-inkling-judge", action="store_true")
    parser.add_argument("--judge-topk", type=int, default=2)
    parser.add_argument("--det-weight", type=float, default=0.50)
    parser.add_argument("--judge-weight", type=float, default=0.50)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--rollback-tol", type=float, default=0.010, help="Rollback parent to best/ if val_fit drops more than this below best_val (<=0 disables)")
    parser.add_argument("--lfm-threads", type=int, default=6)
    parser.add_argument("--lfm-port", type=int, default=8190)
    parser.add_argument("--judge-port", type=int, default=8179)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    if args.pop_size % 2 != 0 or args.pop_size < 2:
        parser.error("--pop-size must be even and >= 2")
    if args.sigma_min <= 0 or not (args.sigma_min <= args.sigma_init <= args.sigma_max):
        parser.error("require 0 < sigma_min <= sigma_init <= sigma_max")
    if args.batch_prompts < 1 or args.val_every < 1:
        parser.error("--batch-prompts and --val-every must be >= 1")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    rng = random.Random(args.seed)
    base_snapshot = snapshot_download(MODEL_ID, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    adapter_config = json.loads((args.init_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    init_state = load_file(str(args.init_adapter / "adapter_model.safetensors"))
    keys = sorted(init_state.keys())

    train_pool = build_training_pool(rng)
    pool_c_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "clarify"
        and (r.get("archetype") == "conflict_unresolved" or "contra" in r.get("id", ""))
    ]
    pool_c_loose = [r for r in train_pool if r["gold"]["expected_mode"] == "clarify" and r not in pool_c_conf]
    pool_d_conf = [
        r for r in train_pool
        if r["gold"]["expected_mode"] == "dispatch"
        and (r.get("archetype") == "conflict_resolved" or "contra" in r.get("id", ""))
    ]
    pool_d_norm = [r for r in train_pool if r["gold"]["expected_mode"] == "dispatch" and r not in pool_d_conf]
    buckets = [pool_c_loose, pool_c_conf, pool_d_norm, pool_d_conf]
    if any(not b for b in buckets):
        raise RuntimeError("one or more training buckets are empty")

    val_slice = build_val_slice(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_tmp_loras"
    history_path = args.output_dir / "eggroll_history.jsonl"
    best_dir = args.output_dir / "best"

    resuming = args.resume and can_resume(args.output_dir)
    if args.resume and not resuming:
        raise RuntimeError(f"--resume requested but latest/adapter_model.safetensors + state.json missing in {args.output_dir}")
    if resuming:
        parent_state, meta = load_state(args.output_dir)
        start_gen = int(meta["start_gen"])
        sigma_rel = float(meta["sigma_rel"])
        best_val = float(meta["best_val"])
        wins = int(meta["wins"])
        stalls = int(meta["stalls"])
        print(
            f"RESUMED {args.output_dir}: next gen={start_gen} sigma_rel={sigma_rel:.4f} "
            f"best_val={best_val:.4f} wins={wins} stalls={stalls}",
            flush=True,
        )
    else:
        parent_state = dict(init_state)
        start_gen = 1
        sigma_rel = args.sigma_init
        best_val = float("-inf")
        wins = 0
        stalls = 0
    param_scales = param_scales_from_state(parent_state)

    print(
        f"EGGROLL ELITIST | tensors={len(keys)} pop={args.pop_size} batch={args.batch_prompts} "
        f"rank={args.rank} sigma={sigma_rel:.4f} judge={args.use_inkling_judge} "
        f"val={len(val_slice)} buckets={[len(b) for b in buckets]}",
        flush=True,
    )

    servers: list[subprocess.Popen[Any]] = []
    port_cursor = args.lfm_port + 1

    def next_port() -> int:
        nonlocal port_cursor
        p = port_cursor
        port_cursor += 1
        return p

    def stop_server(proc: subprocess.Popen[Any]) -> None:
        if proc in servers:
            servers.remove(proc)
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        except Exception:
            pass

    ink_proc: subprocess.Popen[Any] | None = None

    def evaluate_validation(tag: str) -> dict[str, float]:
        val_gguf = save_peft_and_convert_gguf(parent_state, adapter_config, base_snapshot, work_dir, tag)
        vport = next_port()
        srv = start_lora_server(
            args.base_gguf.resolve(), [val_gguf.resolve()], vport, args.lfm_threads,
            ROOT / "logs/eggroll_v6_elitist_lfm.log",
        )
        servers.append(srv)
        try:
            activate_lora(vport, 0, 1)
            det_dicts = []
            for idx, row in enumerate(val_slice):
                raw = generate_one_gguf(vport, tokenizer, row, args.max_new_tokens, args.seed + idx)
                det_dicts.append(deterministic_fitness_with_hygiene(raw, row))
        finally:
            stop_server(srv)
        return score_candidate(
            val_slice, det_dicts,
            use_judge=args.use_inkling_judge, judge_port=args.judge_port,
            det_weight=args.det_weight, judge_weight=args.judge_weight,
        )

    def write_state(gen: int) -> None:
        save_state(
            args.output_dir, parent_state,
            {
                "gen": gen,
                "start_gen": gen + 1,
                "sigma_rel": sigma_rel,
                "best_val": best_val,
                "wins": wins,
                "stalls": stalls,
            },
            adapter_config, args.init_adapter,
        )

    try:
        if args.use_inkling_judge:
            print(f"Starting Inkling-2-Mini 4-axis judge on port {args.judge_port}...", flush=True)
            ink_proc = start_inkling_judge(args.judge_port, ROOT / "logs/eggroll_v6_elitist_inkling.log")

        if not resuming:
            t_v0 = time.perf_counter()
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
            v0 = evaluate_validation("gen0")
            best_val = v0["total"]
            save_adapter_dir(best_dir, parent_state, adapter_config, args.init_adapter)
            write_state(0)
            print(
                f"[GEN 00 INIT] val_fit={best_val:.4f} (det={v0['det']:.4f} "
                f"A={v0['a']:.2f} B={v0['b']:.2f} C={v0['c']:.2f} D={v0['d']:.2f}) "
                f"({time.perf_counter() - t_v0:.1f}s)",
                flush=True,
            )

        n_pairs = args.pop_size // 2
        for gen in range(start_gen, args.generations + 1):
            t0 = time.perf_counter()
            gen_rng = random.Random(args.seed + gen * 7919)
            batch_rows: list[dict[str, Any]] = []
            for bi in range(args.batch_prompts):
                b = buckets[bi % len(buckets)]
                batch_rows.append(gen_rng.choice(b))
            gen_rng.shuffle(batch_rows)

            # CRN: identical per-prompt seeds for parent and every child.
            gen_seed = args.seed * 100000 + gen * 1000
            crn_seeds = [gen_seed + idx for idx in range(len(batch_rows))]

            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)

            parent_gguf = save_peft_and_convert_gguf(
                parent_state, adapter_config, base_snapshot, work_dir, f"g{gen}_parent"
            )
            lora_paths = [parent_gguf.resolve()]
            child_states: list[dict[str, Any]] = []
            for k in range(n_pairs):
                pair_seed = args.seed * 1000000 + gen * 1000 + k
                for s_lbl, sign in (("pos", +1.0), ("neg", -1.0)):
                    tensors = build_perturbed_tensors(
                        parent_state, keys, param_scales, pair_seed, sign, args.rank, sigma_rel
                    )
                    child_states.append(tensors)
                    gguf = save_peft_and_convert_gguf(
                        tensors, adapter_config, base_snapshot, work_dir, f"g{gen}_{k}_{s_lbl}"
                    )
                    lora_paths.append(gguf.resolve())

            # Stage 1: ONE server, hot-swap id 0..pop_size on the same CRN batch.
            gen_port = next_port()
            srv = start_lora_server(
                args.base_gguf.resolve(), lora_paths, gen_port, args.lfm_threads,
                ROOT / "logs/eggroll_v6_elitist_lfm.log",
            )
            servers.append(srv)
            candidates: list[list[dict[str, Any]]] = []
            try:
                for m_idx in range(len(lora_paths)):
                    activate_lora(gen_port, m_idx, len(lora_paths))
                    cand_rows = []
                    for idx, row in enumerate(batch_rows):
                        raw = generate_one_gguf(gen_port, tokenizer, row, args.max_new_tokens, crn_seeds[idx])
                        cand_rows.append({"raw": raw, "det_dict": deterministic_fitness_with_hygiene(raw, row)})
                    candidates.append(cand_rows)
            finally:
                stop_server(srv)

            stage1 = [
                score_candidate(batch_rows, [c["det_dict"] for c in cand_rows], use_judge=False)
                for cand_rows in candidates
            ]
            det_scores = [s["det"] for s in stage1]

            # Stage 2: judge parent + top-k children only, reusing parsed_json.
            totals = list(det_scores)
            selected = rank_topk_children(det_scores, args.judge_topk) if args.use_inkling_judge else []
            if args.use_inkling_judge:
                for idx in range(1, len(totals)):
                    totals[idx] = -1.0  # unjudged children are not eligible to win
                for idx in selected:
                    totals[idx] = score_candidate(
                        batch_rows, [c["det_dict"] for c in candidates[idx]],
                        use_judge=True, judge_port=args.judge_port,
                        det_weight=args.det_weight, judge_weight=args.judge_weight,
                    )["total"]

            decision = select_next_parent(
                parent_state, param_scales, totals, child_states,
                sigma_rel=sigma_rel, sigma_init=args.sigma_init,
                sigma_min=args.sigma_min, sigma_max=args.sigma_max,
                min_margin=args.min_margin, wins=wins, stalls=stalls,
            )
            parent_state = decision["parent_state"]
            param_scales = decision["param_scales"]
            sigma_rel = decision["sigma_rel"]
            wins = decision["wins"]
            stalls = decision["stalls"]

            rec: dict[str, Any] = {
                "gen": gen,
                "parent_total": round(decision["parent_total"], 4),
                "best_child_idx": decision["best_child_idx"],
                "best_child_total": round(decision["best_child_total"], 4),
                "winner_idx": decision["winner_idx"],
                "improved": int(decision["improved"]),
                "wins": wins,
                "stalls": stalls,
                "sigma_rel": round(sigma_rel, 5),
                "det_mean": round(sum(det_scores) / len(det_scores), 4),
                "max_fit": round(max(totals), 4),
            }

            if gen % args.val_every == 0 or gen == args.generations:
                vres = evaluate_validation(f"val_g{gen}")
                rec["val_fit"] = round(vres["total"], 4)
                rec["val_det"] = round(vres["det"], 4)
                rec["val_abcd"] = [round(vres[x], 2) for x in ("a", "b", "c", "d")]
                if vres["total"] > best_val:
                    best_val = vres["total"]
                    save_adapter_dir(best_dir, parent_state, adapter_config, args.init_adapter)
                    rec["new_best"] = True
                elif args.rollback_tol > 0 and vres["total"] < best_val - args.rollback_tol and (best_dir / "adapter_model.safetensors").exists():
                    parent_state = load_file(str(best_dir / "adapter_model.safetensors"))
                    param_scales = param_scales_from_state(parent_state)
                    sigma_rel = max(args.sigma_min, sigma_rel * 0.85)
                    stalls = 0
                    rec["rolled_back"] = True

            write_state(gen)  # latest/ + state.json always reflect the new parent
            rec["sec"] = round(time.perf_counter() - t0, 1)
            with history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            v_tag = "*" if rec.get("new_best") else (" [ROLLBACK->best]" if rec.get("rolled_back") else "")
            v_info = f" | val={rec['val_fit']:.4f}{v_tag}" if "val_fit" in rec else ""
            print(
                f"[EGGROLL ELITIST {gen:02d}/{args.generations}] parent={rec['parent_total']:.4f} "
                f"best_child={rec['best_child_total']:.4f} (id={rec['best_child_idx']}) "
                f"winner={rec['winner_idx']} det={rec['det_mean']:.4f} "
                f"sigma={sigma_rel:.4f} wins={wins} stalls={stalls}{v_info} ({rec['sec']:.1f}s)",
                flush=True,
            )

        save_adapter_dir(args.output_dir / "final", parent_state, adapter_config, args.init_adapter)
        print(f"DONE ELITIST EGGROLL! best_val={best_val:.4f} wins={wins} saved to {best_dir}", flush=True)
    finally:
        for proc in list(servers):
            stop_server(proc)
        if ink_proc is not None:
            try:
                ink_proc.terminate()
                try:
                    ink_proc.wait(timeout=5)
                except Exception:
                    ink_proc.kill()
            except Exception:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
