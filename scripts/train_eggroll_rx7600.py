"""Fixed-norm EGGROLL evolutionary trainer for LFM3-1.7B on local RX 7600 8 GB (Windows ROCm).

Fixes the Qualia `eggroll_a100` norm-explosion bug (where unnormalized A@B^T had norm ~181,
clipping all 306 LoRA tensors to 0.05 every step -> update_norm=0.87464):
  - Each low-rank perturbation E_k = (A @ B^T) is normalized to unit Frobenius norm and
    scaled relative to the parameter's own norm: sigma_eff = sigma_rel * max(||W||_F, 1e-2).
  - Supports swap-once-per-generation local Inkling-2-Mini 4-axis Judge on 8 GB VRAM:
      A: ambiguity_clarity, B: idea_structuring, C: conversational_ease, D: epistemic_humility.
  - Strictly uses use_cache=False (avoids LFM3 left-padded shortconv state corruption).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_LOG_LEVEL", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import httpx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contract import MODEL_ID, OFFICIAL_SAMPLING, ROSTER_ID, ROSTER_OOD, build_system_prompt, parse_model_output  # noqa: E402
from src.generation_text import restore_prefilled_think  # noqa: E402
from src.rewards import grpo_reward_value, score_prediction  # noqa: E402

ROCM_ROOT = Path(
    os.environ.get("LLAMA_ROCM_ROOT") or Path.home() / "AppData" / "Local" / "llama-cpp-rocm"
)
INKLING_GGUF = Path(
    os.environ.get("INKLING_GGUF")
    or Path.home()
    / "AppData"
    / "Local"
    / "Strata"
    / "Strata-data"
    / "models"
    / "inkling-2-mini-gsq"
    / "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
)

JUDGE_4AXIS_PROMPT = """You are a strict ML judge scoring a small 1.7B local orchestrator assistant.
Score the candidate JSON on 4 integer axes (0-10):
- a (ambiguity_clarity): If mode should be clarify, surgical 1-3 questions pinpointing the real ambiguity/conflict without guessing; if dispatch, 10 for acting cleanly without unnecessary questions.
- b (idea_structuring): Faithfully preserves user goal & constraints without hallucinating unmentioned domains (like 'artigos de IA') or inventing decisions.
- c (conversational_ease): Natural, clear, friendly, concise, easy-to-understand PT-BR/EN phrasing inside JSON fields (no robotic boilerplate).
- d (epistemic_humility): Acts strictly as a lightweight coordinator that knows stronger specialist agents should execute heavy coding/debugging/UI, never dumping raw implementation itself, and delegates to the right cheapest capable role.
Return ONLY compact JSON: {"a": int, "b": int, "c": int, "d": int}"""

# Known seed-overfit phrases to penalize if NOT present in user prompt
HALLUCINATION_PHRASES = (
    "artigos de ia",
    "artigos cientificos",
    "meus artigos",
    "preservar ordem de colunas",
)


def sample_unit_low_rank(
    shape: tuple[int, ...],
    rank: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic unit-Frobenius-norm low-rank matrix (or unit vector for 1D)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if len(shape) == 2:
        m, n = shape
        r = max(1, min(rank, m, n))
        a = torch.randn((m, r), generator=gen, dtype=torch.float32)
        b = torch.randn((n, r), generator=gen, dtype=torch.float32)
        mat = a @ b.T
    else:
        mat = torch.randn(shape, generator=gen, dtype=torch.float32)
    norm = float(mat.norm().item())
    if norm > 1e-8:
        mat.div_(norm)
    return mat.to(device=device)


def apply_relative_perturbation(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_state: dict[str, torch.Tensor],
    param_scales: dict[str, float],
    pair_seed: int,
    sign: float,
    rank: int,
    sigma_rel: float,
) -> None:
    with torch.no_grad():
        for p_idx, (name, p) in enumerate(named_params):
            e_unit = sample_unit_low_rank(tuple(p.shape), rank, pair_seed + p_idx * 10007, p.device)
            scale = sigma_rel * param_scales[name]
            perturbed = base_state[name].float() + (sign * scale) * e_unit
            p.data.copy_(perturbed.to(dtype=p.dtype))


def eggroll_relative_step(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_state: dict[str, torch.Tensor],
    param_scales: dict[str, float],
    pair_seeds: list[int],
    fitness_pos: list[float],
    fitness_neg: list[float],
    rank: int,
    sigma_rel: float,
    lr_rel: float,
    max_rel_step: float = 0.04,
) -> dict[str, float]:
    all_f = fitness_pos + fitness_neg
    mean_f = sum(all_f) / max(len(all_f), 1)
    std_f = math.sqrt(sum((x - mean_f) ** 2 for x in all_f) / max(len(all_f), 1))

    if std_f < 1e-6:
        for name, p in named_params:
            p.data.copy_(base_state[name])
        return {"mean_f": mean_f, "std_f": std_f, "skipped": 1.0, "update_norm": 0.0, "clipped_frac": 0.0}

    z_pos = [(f - mean_f) / (std_f + 1e-8) for f in fitness_pos]
    z_neg = [(f - mean_f) / (std_f + 1e-8) for f in fitness_neg]
    pop_size = 2 * len(pair_seeds)
    total_sq_norm = 0.0
    n_clipped = 0

    with torch.no_grad():
        for p_idx, (name, p) in enumerate(named_params):
            accum = torch.zeros_like(base_state[name], dtype=torch.float32)
            for k, pair_seed in enumerate(pair_seeds):
                diff_z = z_pos[k] - z_neg[k]
                if abs(diff_z) < 1e-8:
                    continue
                e_unit = sample_unit_low_rank(tuple(p.shape), rank, pair_seed + p_idx * 10007, p.device)
                accum.add_(e_unit, alpha=diff_z)

            scale = param_scales[name]
            step = accum * ((lr_rel * scale) / pop_size)
            step_norm = float(step.norm().item())
            cap = max_rel_step * scale
            if step_norm > cap:
                step.mul_(cap / (step_norm + 1e-8))
                step_norm = cap
                n_clipped += 1
            total_sq_norm += step_norm * step_norm

            new_w = base_state[name].float() + step
            base_state[name].copy_(new_w.to(dtype=p.dtype))
            p.data.copy_(base_state[name])
            # Refresh scale smoothly
            param_scales[name] = max(float(base_state[name].float().norm().item()), 1e-2)

    return {
        "mean_f": mean_f,
        "std_f": std_f,
        "skipped": 0.0,
        "update_norm": math.sqrt(total_sq_norm),
        "clipped_frac": n_clipped / max(1, len(named_params)),
    }


def row_roster(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "roster" in row:
        return row["roster"]
    return ROSTER_OOD if row.get("roster_name") == "ood" else ROSTER_ID


def generate_batch_clean(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    seed: int,
) -> list[str]:
    prompts = []
    for row in rows:
        roster = row_roster(row)
        msgs = [{"role": "system", "content": build_system_prompt(roster=roster, few_shot=False)}] + [
            m for m in row["messages"] if m["role"] != "system"
        ]
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
    tokenizer.padding_side = orig_side
    in_len = enc["input_ids"].shape[1]

    torch.manual_seed(seed)
    with torch.inference_mode():
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            use_cache=False,
            do_sample=OFFICIAL_SAMPLING["do_sample"],
            temperature=OFFICIAL_SAMPLING["temperature"],
            top_k=OFFICIAL_SAMPLING["top_k"],
            repetition_penalty=OFFICIAL_SAMPLING["repetition_penalty"],
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    texts = []
    for i in range(len(rows)):
        gen_ids = out_ids[i][in_len:]
        dec = tokenizer.decode(gen_ids, skip_special_tokens=True)
        texts.append(restore_prefilled_think(prompts[i], dec))
    return texts


def deterministic_fitness_with_hygiene(raw: str, row: dict[str, Any]) -> dict[str, Any]:
    roster = row_roster(row)
    sc = score_prediction(raw, row["gold"], roster=roster)
    det_norm = max(0.0, min(1.0, (grpo_reward_value(raw, row["gold"], roster=roster) + 1.0) / 2.0))
    user_low = " ".join(m["content"] for m in row["messages"] if m["role"] == "user").lower()
    ans_low = sc.parsed.answer_text.lower()
    # Penalize seed-phrase hallucination (e.g. "artigos de IA" when user never mentioned it)
    halluc_pen = 0.0
    for phrase in HALLUCINATION_PHRASES:
        if phrase in ans_low and phrase not in user_low:
            halluc_pen = 0.15
            break
    # Penalize dumping raw code blocks (violates humble orchestrator role!)
    code_dump_pen = 0.15 if "```" in sc.parsed.answer_text else 0.0
    det_clean = max(0.0, det_norm - halluc_pen - code_dump_pen)
    mode_ok = bool(
        sc.parsed.schema_valid
        and sc.parsed.parsed_json is not None
        and sc.parsed.parsed_json.get("mode") == row["gold"].get("expected_mode")
    )
    return {
        "det": det_clean,
        "composite": sc.composite,
        "mode_ok": mode_ok,
        "parsed_json": sc.parsed.parsed_json,
        "halluc_pen": halluc_pen,
    }


def start_inkling_judge(
    port: int,
    log_path: Path,
    *,
    ctx_size: int = 8192,
    threads: int = 8,
    load_mode: str = "none",
    judge_gguf: Path | None = None,
    rocm_root: Path | None = None,
) -> subprocess.Popen[Any]:
    rocm_root = Path(rocm_root) if rocm_root is not None else ROCM_ROOT
    judge_gguf = Path(judge_gguf) if judge_gguf is not None else INKLING_GGUF
    env = os.environ.copy()
    hip = rocm_root / "hip-runtime"
    env["PATH"] = f"{hip};{rocm_root};{env['PATH']}"
    cmd = [
        str(rocm_root / "llama-server.exe"),
        "-m", str(judge_gguf),
        "-lm", str(load_mode),
        "-ngl", "99", "-np", "1", "-t", str(threads),
        "-ot", r"blk\.([0-4]|19|2[0-3])\.ffn_.*_exps\.=CPU",
        "--override-kv", "inkling2_loop.expert_used_count=int:6",
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-c", str(ctx_size),
        "--host", "127.0.0.1", "--port", str(port),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, cwd=str(rocm_root))
    for _ in range(120):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"Inkling judge exited early ({proc.returncode})")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    lf.close()
    raise RuntimeError("Inkling judge healthcheck timed out")


def query_inkling_4axis(port: int, row: dict[str, Any], cand_json: dict[str, Any]) -> dict[str, float]:
    user_txt = "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
    usr_block = (
        f"User prompt: {user_txt}\n"
        f"Expected mode: {row['gold'].get('expected_mode')}\n"
        f"Candidate JSON: {json.dumps(cand_json, ensure_ascii=False)[:1400]}\n"
        'Return ONLY compact JSON: {"a": int, "b": int, "c": int, "d": int}'
    )
    prompt = (
        f"<|message_system|><|content_text|>{JUDGE_4AXIS_PROMPT}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{usr_block}<|end_message|>"
        f'<|message_model|><|content_text|>{{"a":'
    )
    payload = {
        "prompt": prompt,
        "n_predict": 24,
        "temperature": 0.1,
        "stop": ["}", "<|end_message|>", "\n"],
        "cache_prompt": True,
    }
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/completion", json=payload, timeout=90.0)
        r.raise_for_status()
        raw = '{"a":' + (r.json().get("content") or "")
        if not raw.rstrip().endswith("}"):
            raw = raw.rstrip() + "}"
        s, e = raw.find("{"), raw.rfind("}")
        obj = json.loads(raw[s : e + 1])
        vals = [max(0.0, min(10.0, float(obj[k]))) / 10.0 for k in ("a", "b", "c", "d")]
        return {"a": vals[0], "b": vals[1], "c": vals[2], "d": vals[3], "mean": sum(vals) / 4.0, "ok": 1.0}
    except Exception:
        return {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5, "mean": 0.5, "ok": 0.0}


def build_training_pool(rng: random.Random) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for rel in ["data/train_seed.jsonl", "data/train_conflicts_v4.jsonl"]:
        p = ROOT / rel
        if p.exists():
            pool.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    # Add 10 fresh disjoint file/config A ^ !A minimal pairs (NOT overlapping eval_stress_perturb!)
    fresh_pairs = [
        ("env_port", "no .env final define PORT=3000 e PORT=8080 pra unica chave PORT", "no .env final define PORT=3000 e PORT=8080 — esquece 3000, usa PORT=8080 e valida com teste", ["PORT", "3000", "8080", "qual"]),
        ("json_indent", "no export.json formata com indentacao de 4 espacos e ao mesmo tempo minificado em 1 linha sem espacos", "no export.json formata minificado em 1 linha sem espacos — esquece os 4 espacos, deixa minificado mesmo", ["indent", "minific", "espaco", "qual"]),
        ("csv_header", "no arquivo clientes.csv inclui a linha de cabecalho e gera o mesmo arquivo sem cabecalho nenhum", "no clientes.csv deixa com cabecalho — pode ignorar o pedido sem cabecalho, e checa se tem linhas vazias", ["cabecalho", "header", "clientes.csv", "qual"]),
        ("sort_alpha", "ordena tags.txt de A a Z e de Z a A no mesmo arquivo de saida", "ordena tags.txt de A a Z e Z a A — opa, deixa so de A a Z mesmo e remove duplicadas", ["ordem", "a a z", "z a a", "tags.txt"]),
        ("flag_strict", "no tsconfig.json liga strict=true e desliga strict=false na mesma propriedade strict", "no tsconfig.json usa strict=true (esquece strict=false) e roda o typecheck", ["strict", "true", "false", "tsconfig"]),
        ("user_col", "no relatorio folha.csv mantem a coluna salario e remove a coluna salario do mesmo arquivo", "no relatorio folha.csv remove a coluna salario mesmo (esquece manter) e valida o csv", ["salario", "manter", "remover", "folha.csv"]),
        ("docker_tag", "publica a imagem com tag v1.0 como mutavel e tambem garante que v1.0 nunca possa ser sobrescrita", "publica a imagem com tag v1.0 imutavel (sem sobrescrever) e cria v1.0.1 pro fix", ["v1.0", "imutavel", "sobrescr", "tag"]),
        ("log_level", "no app.yaml configura log_level=ERROR e log_level=DEBUG simultaneamente na mesma chave", "no app.yaml deixa log_level=DEBUG (descarta ERROR) e verifica o schema yaml", ["log_level", "error", "debug", "app.yaml"]),
    ]
    for fid, c_txt, r_txt, cues in fresh_pairs:
        keys = list(ROSTER_ID.keys())
        rng.shuffle(keys)
        roster = {k: ROSTER_ID[k] for k in keys}
        sys_p = build_system_prompt(roster=roster, few_shot=False)
        pool.append(
            {
                "id": f"egg_contra_{fid}_c",
                "roster_name": "id_shuffled",
                "roster": roster,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": c_txt}],
                "gold": {"expected_mode": "clarify", "missing_slots": [{"slot": fid, "cues": cues}]},
            }
        )
        pool.append(
            {
                "id": f"egg_contra_{fid}_r",
                "roster_name": "id_shuffled",
                "roster": roster,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": r_txt}],
                "gold": {
                    "expected_mode": "dispatch",
                    "expected_roles": ["code_implementer"],
                    "expect_parallel": False,
                    "brief_must_preserve": [cues[0]],
                },
            }
        )
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-adapter", type=Path, default=ROOT / "outputs/soup_a25")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eggroll_rx7600_v5")
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--pop-size", type=int, default=6, help="Even number of antithetic members")
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sigma-rel", type=float, default=0.035)
    parser.add_argument("--lr-rel", type=float, default=0.025)
    parser.add_argument("--max-new-tokens", type=int, default=280)
    parser.add_argument("--use-inkling-judge", action="store_true")
    parser.add_argument("--det-weight", type=float, default=0.55)
    parser.add_argument("--judge-weight", type=float, default=0.45)
    parser.add_argument("--judge-port", type=int, default=8179)
    parser.add_argument("--judge-gguf", type=Path, default=None, help="Inkling judge GGUF (default: $INKLING_GGUF or local Strata model)")
    parser.add_argument("--llama-rocm-root", type=Path, default=None, help="llama.cpp ROCm dir (default: $LLAMA_ROCM_ROOT or ~/AppData/Local/llama-cpp-rocm)")
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    train_pool = build_training_pool(rng)
    # Stratified held-out val slice: 8 from val.jsonl + 4 from val_conflicts_v4.jsonl
    val_clean = [json.loads(l) for l in (ROOT / "data/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_conf = [json.loads(l) for l in (ROOT / "data/val_conflicts_v4.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_c = [r for r in val_clean if r["gold"]["expected_mode"] == "clarify"][:4]
    val_d = [r for r in val_clean if r["gold"]["expected_mode"] == "dispatch"][:4]
    vc_c = [r for r in val_conf if r["gold"]["expected_mode"] == "clarify"][:2]
    vc_d = [r for r in val_conf if r["gold"]["expected_mode"] == "dispatch"][:2]
    val_slice = val_c + val_d + vc_c + vc_d  # 12 stratified held-out items

    print(f"Pool={len(train_pool)} | Val slice={len(val_slice)} | InklingJudge={args.use_inkling_judge}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, use_kernels=False
    )
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model.eval()

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    base_state = {n: p.data.detach().clone() for n, p in named_params}
    param_scales = {n: max(float(p.data.float().norm().item()), 1e-2) for n, p in named_params}
    print(f"Evolving {len(named_params)} LoRA tensors | pop={args.pop_size} | sigma_rel={args.sigma_rel} | lr_rel={args.lr_rel}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "eggroll_history.jsonl"

    # Helper to evaluate deterministic (and optionally Inkling judge) on a list of (member_idx, rows, outputs)
    def score_generation_outputs(
        member_outputs: list[tuple[list[dict[str, Any]], list[str]]],
    ) -> list[dict[str, float]]:
        det_items = []
        need_judge: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
        for m_idx, (rows_m, outs_m) in enumerate(member_outputs):
            m_dets = []
            for r_idx, (row, raw) in enumerate(zip(rows_m, outs_m)):
                d = deterministic_fitness_with_hygiene(raw, row)
                m_dets.append(d)
                if args.use_inkling_judge and d["mode_ok"] and d["parsed_json"] is not None:
                    need_judge.append((m_idx, r_idx, row, d["parsed_json"]))
            det_items.append(m_dets)

        judge_scores: dict[tuple[int, int], dict[str, float]] = {}
        if args.use_inkling_judge and need_judge:
            # Swap LFM3 off GPU -> run Inkling-2-Mini on RX 7600 -> swap back!
            model.to("cpu")
            torch.cuda.empty_cache()
            proc = start_inkling_judge(args.judge_port, ROOT / "logs/eggroll_inkling_judge.log", judge_gguf=args.judge_gguf, rocm_root=args.llama_rocm_root)
            try:
                for m_idx, r_idx, row, cand_json in need_judge:
                    judge_scores[(m_idx, r_idx)] = query_inkling_4axis(args.judge_port, row, cand_json)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            model.to("cuda")
            for n in base_state:
                base_state[n] = base_state[n].to("cuda")

        member_summaries = []
        for m_idx, m_dets in enumerate(det_items):
            tots, ds, a_s, b_s, c_s, d_s = [], [], [], [], [], []
            for r_idx, d in enumerate(m_dets):
                ds.append(d["det"])
                if args.use_inkling_judge:
                    j = judge_scores.get((m_idx, r_idx))
                    if j is not None:
                        tots.append(args.det_weight * d["det"] + args.judge_weight * j["mean"])
                        a_s.append(j["a"]); b_s.append(j["b"]); c_s.append(j["c"]); d_s.append(j["d"])
                    else:
                        tots.append(args.det_weight * d["det"])
                        a_s.append(0.0); b_s.append(0.0); c_s.append(0.0); d_s.append(0.0)
                else:
                    tots.append(d["det"])
            n = max(1, len(tots))
            member_summaries.append(
                {
                    "total": sum(tots) / n,
                    "det": sum(ds) / n,
                    "a": sum(a_s) / max(1, len(a_s)) if a_s else 0.0,
                    "b": sum(b_s) / max(1, len(b_s)) if b_s else 0.0,
                    "c": sum(c_s) / max(1, len(c_s)) if c_s else 0.0,
                    "d": sum(d_s) / max(1, len(d_s)) if d_s else 0.0,
                }
            )
        return member_summaries

    # Initial held-out validation (gen 0)
    t_v0 = time.perf_counter()
    init_outs = []
    for i in range(0, len(val_slice), 4):
        init_outs.extend(generate_batch_clean(model, tokenizer, val_slice[i : i + 4], args.max_new_tokens, args.seed + i))
    init_val = score_generation_outputs([(val_slice, init_outs)])[0]
    best_val = init_val["total"]
    best_dir = args.output_dir / "best"
    model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(
        f"[GEN 000 INIT] val_fit={best_val:.4f} (det={init_val['det']:.4f} "
        f"A={init_val['a']:.2f} B={init_val['b']:.2f} C={init_val['c']:.2f} D={init_val['d']:.2f}) ({time.perf_counter()-t_v0:.1f}s)",
        flush=True,
    )

    # Stratified sampler: each generation gets 2 clarify + 2 dispatch (incl. conflicts!)
    pool_c = [r for r in train_pool if r["gold"]["expected_mode"] == "clarify"]
    pool_d = [r for r in train_pool if r["gold"]["expected_mode"] == "dispatch"]
    n_pairs = args.pop_size // 2

    for gen in range(1, args.generations + 1):
        t0 = time.perf_counter()
        half = max(1, args.batch_prompts // 2)
        batch_rows = rng.sample(pool_c, k=min(half, len(pool_c))) + rng.sample(pool_d, k=min(args.batch_prompts - half, len(pool_d)))
        rng.shuffle(batch_rows)
        pair_seeds = [args.seed * 100000 + gen * 1000 + k for k in range(n_pairs)]

        member_outputs: list[tuple[list[dict[str, Any]], list[str]]] = []
        for p_seed in pair_seeds:
            for sign in (+1.0, -1.0):
                apply_relative_perturbation(named_params, base_state, param_scales, p_seed, sign, args.rank, args.sigma_rel)
                outs = generate_batch_clean(model, tokenizer, batch_rows, args.max_new_tokens, p_seed)
                member_outputs.append((batch_rows, outs))

        # Restore base_state before any CPU swap/scoring
        for n, p in named_params:
            p.data.copy_(base_state[n])

        member_scores = score_generation_outputs(member_outputs)
        f_pos = [member_scores[2 * k]["total"] for k in range(n_pairs)]
        f_neg = [member_scores[2 * k + 1]["total"] for k in range(n_pairs)]

        stats = eggroll_relative_step(
            named_params, base_state, param_scales, pair_seeds, f_pos, f_neg,
            rank=args.rank, sigma_rel=args.sigma_rel, lr_rel=args.lr_rel,
        )
        rec: dict[str, Any] = {
            "gen": gen,
            "mean_fit": round(stats["mean_f"], 4),
            "max_fit": round(max(f_pos + f_neg), 4),
            "std_fit": round(stats["std_f"], 4),
            "det_mean": round(sum(m["det"] for m in member_scores) / len(member_scores), 4),
            "a_mean": round(sum(m["a"] for m in member_scores) / len(member_scores), 3),
            "b_mean": round(sum(m["b"] for m in member_scores) / len(member_scores), 3),
            "c_mean": round(sum(m["c"] for m in member_scores) / len(member_scores), 3),
            "d_mean": round(sum(m["d"] for m in member_scores) / len(member_scores), 3),
            "update_norm": round(stats["update_norm"], 5),
            "clipped_frac": round(stats["clipped_frac"], 3),
            "skipped": int(stats["skipped"]),
            "sec": round(time.perf_counter() - t0, 1),
        }

        if gen % args.val_every == 0 or gen == args.generations:
            v_outs = []
            for i in range(0, len(val_slice), 4):
                v_outs.extend(generate_batch_clean(model, tokenizer, val_slice[i : i + 4], args.max_new_tokens, args.seed + i))
            vres = score_generation_outputs([(val_slice, v_outs)])[0]
            rec["val_fit"] = round(vres["total"], 4)
            rec["val_det"] = round(vres["det"], 4)
            if vres["total"] > best_val:
                best_val = vres["total"]
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
                rec["new_best"] = True

        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec) + "\n")

        v_info = f" | val={rec['val_fit']:.4f}{'*' if rec.get('new_best') else ''}" if "val_fit" in rec else ""
        print(
            f"[EGGROLL {gen:02d}/{args.generations}] fit={rec['mean_fit']:.4f} (max={rec['max_fit']:.4f} std={rec['std_fit']:.4f}) "
            f"det={rec['det_mean']:.3f} A={rec['a_mean']:.2f} B={rec['b_mean']:.2f} C={rec['c_mean']:.2f} D={rec['d_mean']:.2f} "
            f"norm={rec['update_norm']:.4f} clip={rec['clipped_frac']:.0%}{v_info} ({rec['sec']:.1f}s)",
            flush=True,
        )

    final_dir = args.output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"DONE EGGROLL! best_val={best_val:.4f} saved to {best_dir}", flush=True)


if __name__ == "__main__":
    main()
