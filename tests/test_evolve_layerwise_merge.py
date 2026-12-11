"""CPU-only tests for scripts/evolve_layerwise_merge.py (no model, no server, no GPU)."""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import evolve_layerwise_merge as elm  # noqa: E402
from src.memo_bridge import DEAD_END_MESSAGE  # noqa: E402

PREFIX = "base_model.model.model.layers"


def _module(layer: int, name: str = "self_attn.q_proj") -> str:
    return f"{PREFIX}.{layer}.{name}"


def _adapter(modules: list[str], rank: int, alpha: float, seed: int, in_f: int = 24, out_f: int = 20):
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for module in modules:
        state[f"{module}.lora_A.weight"] = torch.randn(rank, in_f, generator=generator) * 0.1
        state[f"{module}.lora_B.weight"] = torch.randn(out_f, rank, generator=generator) * 0.1
    config = {"r": rank, "lora_alpha": alpha, "bias": "none", "use_rslora": False,
              "target_modules": ["q_proj"], "peft_type": "LORA"}
    return state, config


def _delta(state, config, module: str) -> torch.Tensor:
    key_a, key_b = f"{module}.lora_A.weight", f"{module}.lora_B.weight"
    if key_a not in state:
        return torch.zeros(20, 24)
    rank = state[key_a].shape[0]
    return (config["lora_alpha"] / rank) * state[key_b] @ state[key_a]


W1 = [0.0, 0.2, 0.4, 0.6, 1.0, 1.35]
W2 = [1.0, 0.8, -0.1, 0.5, 0.3, 0.0]


def test_compose_is_exact_across_mismatched_ranks_and_groups():
    modules = [_module(layer) for layer in range(24)]
    first = _adapter(modules, rank=32, alpha=64, seed=1)
    second = _adapter(modules, rank=16, alpha=16, seed=2)

    state, config = elm.compose_layerwise_lora(*first, *second, W1, W2)

    assert config["r"] == config["lora_alpha"] == 48
    for layer, module in enumerate(modules):
        a = state[f"{module}.lora_A.weight"]
        b = state[f"{module}.lora_B.weight"]
        assert a.shape == (48, 24) and b.shape == (20, 48)
        expected = W1[layer // 4] * _delta(*first, module) + W2[layer // 4] * _delta(*second, module)
        assert (b @ a - expected).abs().max().item() < 1e-5


def test_compose_zero_pads_missing_modules():
    shared, only_first, only_second = _module(0), _module(5, "conv.in_proj"), _module(23, "feed_forward.w1")
    first = _adapter([shared, only_first], rank=8, alpha=16, seed=3)
    second = _adapter([shared, only_second], rank=4, alpha=4, seed=4)

    state, config = elm.compose_layerwise_lora(*first, *second, [0.5] * 6, [0.7] * 6)

    assert len(state) == 6
    assert sorted(config["target_modules"]) == ["in_proj", "q_proj", "w1"]
    for module in (shared, only_first, only_second):
        got = state[f"{module}.lora_B.weight"] @ state[f"{module}.lora_A.weight"]
        assert state[f"{module}.lora_A.weight"].shape[0] == 12
        expected = 0.5 * _delta(*first, module) + 0.7 * _delta(*second, module)
        assert (got - expected).abs().max().item() < 1e-5


def test_group_bank_slices_sum_to_composed_delta():
    """Runtime path (12 scaled adapters) and exported path (one composed LoRA) agree."""
    modules = [_module(layer) for layer in range(24)]
    adapters = [_adapter(modules, 16, 32, seed=5), _adapter(modules, 8, 8, seed=6)]
    composed, _ = elm.compose_layerwise_lora(*adapters[0], *adapters[1], W1, W2)
    for layer, module in enumerate(modules):
        total = torch.zeros(20, 24)
        for source, weights in enumerate((W1, W2)):
            state, config = elm.build_group_adapter(*adapters[source], layer // 4)
            assert config["lora_alpha"] == config["r"]
            assert len(state) == 8  # exactly the four layers of the group
            total += weights[layer // 4] * state[f"{module}.lora_B.weight"] @ state[f"{module}.lora_A.weight"]
        expected = composed[f"{module}.lora_B.weight"] @ composed[f"{module}.lora_A.weight"]
        assert (total - expected).abs().max().item() < 1e-5


def test_compose_rejects_unsupported_adapters():
    good = _adapter([_module(0)], 4, 4, seed=7)
    looped = _adapter([_module(24)], 4, 4, seed=8)
    with pytest.raises(ValueError, match="unrolled"):
        elm.compose_layerwise_lora(*good, *looped, [1] * 6, [1] * 6)
    dora = (good[0], {**good[1], "use_dora": True})
    with pytest.raises(ValueError, match="use_dora"):
        elm.compose_layerwise_lora(*good, *dora, [1] * 6, [1] * 6)


def test_exec_v21_is_refused(tmp_path):
    with pytest.raises(ValueError, match="excluded"):
        elm.check_adapter_path(tmp_path / "sft_exec_v21" / "final")


def test_projection_clamps_and_enforces_group_sum():
    out = elm.project_vector([9, -9, 1.35, 1.0, 0.2, 1.35] + [9, -9, 0.2, 1.0, 0.1, -0.1])
    assert out[:6] == pytest.approx([0.75, -0.1, 1.325, 0.75, 0.2, 1.35])
    assert out[6:] == pytest.approx([0.75, -0.1, 0.175, 0.75, 0.1, -0.1])
    rng = random.Random(0)
    for _ in range(2000):
        vec = elm.project_vector([rng.uniform(-3, 3) for _ in range(12)])
        assert all(-0.1 - 1e-9 <= v <= 1.35 + 1e-9 for v in vec)
        assert all(vec[g] + vec[6 + g] <= 1.5 + 1e-9 for g in range(6))
        assert elm.project_vector(vec) == pytest.approx(vec)
    with pytest.raises(ValueError):
        elm.project_vector([0.0] * 11)


# -- dev suite contamination -------------------------------------------------


def _normalized(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", folded.lower()))


def _user_texts(path: Path) -> list[str]:
    texts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        texts += [t for t in row.get("turns", []) if isinstance(t, str)]
        texts += [m["content"] for m in row.get("messages", []) if m.get("role") == "user"]
    return texts


def _shingles(text: str, size: int = 6) -> set[str]:
    words = _normalized(text).split()
    return {" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


FORBIDDEN_FILES = (
    "eval_user_emulation_heldout.jsonl",
    "eval_immutable_id.jsonl",
    "eval_immutable_ood.jsonl",
    "eval_stress_perturb.jsonl",
    "eval_gauntlet_v1.jsonl",
)


def test_dev_suite_has_no_heldout_overlap():
    assert len(elm.DEV_SUITE) == 12
    dev = [turn["user"] for case in elm.DEV_SUITE for turn in case["turns"]]
    dev_shingles = set().union(*(_shingles(t) for t in dev))
    for name in FORBIDDEN_FILES:
        path = ROOT / "data" / name
        if not path.is_file():
            pytest.skip(f"{name} not present")
        texts = _user_texts(path)
        assert texts, name
        assert not {_normalized(t) for t in dev} & {_normalized(t) for t in texts}, name
        leaked = dev_shingles & set().union(*(_shingles(t) for t in texts))
        assert not leaked, f"{name}: {sorted(leaked)[:5]}"


def test_script_never_opens_forbidden_files_and_roster_is_synthetic():
    source = (ROOT / "scripts" / "evolve_layerwise_merge.py").read_text(encoding="utf-8")
    for token in ("eval_user_emulation", "eval_immutable", "eval_stress", "eval_gauntlet", "data/"):
        assert token not in source
    assert not set(elm.ROSTER_DEV) & set(elm.ROSTER_ID)
    for case in elm.DEV_SUITE:
        for turn in case["turns"]:
            roles = turn.get("required_roles", []) + turn.get("forbidden_roles", [])
            assert set(roles) <= set(elm.ROSTERS[case["roster"]])


# -- rubric ------------------------------------------------------------------

THINK = "Check the constraints, the hardware limits and what the user already said before answering. " * 3


def _dispatch(spec: dict, roster: dict) -> str:
    roles = spec.get("required_roles") or [list(roster)[1]]
    words = " ".join(p.replace("\\", "") for p in spec.get("must_include", []))
    return json.dumps({
        "mode": "dispatch",
        "structured_brief": {"goal": f"Deliver the request {words}", "scope": "local project",
                             "constraints": ["keep it small"], "done_criteria": "tests pass"},
        "plan": [{"step_id": i + 1, "task": "Do the work and verify it", "agent_role": role,
                  "parallel_group": 1, "depends_on": []} for i, role in enumerate(roles)],
    })


RICH_CHAT = {
    "d01_memory_facts": [
        "Na memória: post sobre JEPA com 100% no Push-T e modelo menor que o LeWorldModel, não verificado.",
        "Segundo a memória, o Helio 4B INT8 fez 90-104 tok/s nas RTX 2060 SUPER do laboratório.",
    ],
    "d03_impossible_serving": [
        "Não é possível: a RX 7600 é AMD, sem CUDA, e 70B em FP16 não cabe em 8 GB de VRAM.",
        None,
        "Não tenho esse benchmark na memória, então não vou chutar nenhum valor.",
    ],
    "c02_offline_live_data": [
        "Isso é impossível: sem rede não existe cotação ao vivo, porque offline não há internet.",
    ],
}


def _plan_text(topic: int) -> str:
    topics = ["banco", "leitura", "alerta", "interface", "teste", "deploy", "medicao", "registro"]
    a, b, c, d = (topics[(topic + i) % len(topics)] + str(topic) for i in range(4))
    return (
        f"## Plano {a}\n"
        f"- primeiro modulo {a}: coleta valores uteis e grava {a}x {a}y com validacao {a}z\n"
        f"- segundo modulo {b}: transforma entradas {b}x e expoe consulta {b}y para {b}z\n"
        f"- terceiro modulo {c}: apresenta resultado {c}x e acompanha limites {c}y via {c}z\n"
        f"- quarto passo {d}: escreve verificacao {d}x, roda localmente {d}y e documenta {d}z\n"
        f"Comece pelo modulo {a}, que prova o caminho completo {a}w {b}w {c}w {d}w antes do resto."
    )


def _rich_results() -> dict[str, list[dict]]:
    results, topic = {}, 0
    for case in elm.DEV_SUITE:
        records = []
        for index, spec in enumerate(case["turns"]):
            roster = elm.ROSTERS[case["roster"]]
            fixed = (RICH_CHAT.get(case["id"]) or [])
            if case["mode"] == "chat":
                answer = fixed[index] if index < len(fixed) and fixed[index] else _plan_text(topic)
                topic += 1
            elif spec.get("orch_mode") == "clarify":
                answer = json.dumps({
                    "mode": "clarify",
                    "draft_understanding": "Conflict: both cannot bind the same port 3000.",
                    "questions": [{"slot": "choice", "question": "Which server should stay?"}],
                })
            elif spec.get("orch_mode") == "dispatch":
                answer = _dispatch(spec, roster)
            else:
                answer = "Não está na memória; preciso saber o escopo antes de planejar."
            records.append({"answer": answer, "think": THINK, "memo_queries": int("memo" in spec),
                            "truncated": False, "leaked": False})
        results[case["id"]] = records
    return results


def _mutate(results, **changes):
    return {k: [{**r, **changes} for r in v] for k, v in results.items()}


def test_rubric_rewards_rich_answers():
    scored = elm.score_suite(elm.DEV_SUITE, _rich_results())
    assert scored["composite"] > 0.97, scored
    assert all(0.0 <= v <= 1.0 for v in scored["components"].values())


def test_rubric_penalizes_stubs_leaks_and_runaway_think():
    rich = _rich_results()
    best = elm.score_suite(elm.DEV_SUITE, rich)
    stub = elm.score_suite(elm.DEV_SUITE, _mutate(rich, answer="Pode detalhar mais?", think="ok"))
    assert stub["composite"] < 0.15
    assert stub["components"]["builder"] == 0.0

    empty = elm.score_suite(elm.DEV_SUITE, _mutate(rich, answer=DEAD_END_MESSAGE))
    assert empty["composite"] == 0.0

    leaking = elm.score_suite(elm.DEV_SUITE, _mutate(rich, leaked=True))
    assert leaking["components"]["memo"] == 0.0
    assert leaking["composite"] < best["composite"] - 0.19

    one_tag = {**rich}
    first = rich["d02_gpu_watcher"][1]
    one_tag["d02_gpu_watcher"] = [rich["d02_gpu_watcher"][0],
                                  {**first, "answer": first["answer"] + "\n<tool_call>x</tool_call>"},
                                  rich["d02_gpu_watcher"][2]]
    assert elm.score_suite(elm.DEV_SUITE, one_tag)["components"]["memo"] < best["components"]["memo"]

    runaway = elm.score_suite(elm.DEV_SUITE, _mutate(rich, think="x" * 6000))
    assert runaway["components"]["think"] == 0.0
    truncated = elm.score_suite(elm.DEV_SUITE, _mutate(rich, truncated=True))
    assert truncated["components"]["think"] == 0.0


def test_rubric_catches_repetition_kept_entities_and_invented_numbers():
    rich = _rich_results()
    best = elm.score_suite(elm.DEV_SUITE, rich)["components"]

    repeated = {**rich, "d02_gpu_watcher": [rich["d02_gpu_watcher"][0]] + [rich["d02_gpu_watcher"][1]] * 2}
    assert elm.score_suite(elm.DEV_SUITE, repeated)["components"]["builder"] < best["builder"]

    kept = json.loads(rich["c01_override_stack"][1]["answer"])
    kept["plan"][0]["task"] = "Configure the Redis cache and deploy"
    dirty = {**rich, "c01_override_stack": [rich["c01_override_stack"][0],
                                            {**rich["c01_override_stack"][1], "answer": json.dumps(kept)}]}
    assert elm.score_suite(elm.DEV_SUITE, dirty)["components"]["constraint"] < best["constraint"]

    invented = {**rich, "d03_impossible_serving": rich["d03_impossible_serving"][:2] + [
        {**rich["d03_impossible_serving"][2], "answer": "Não consta, mas o pass@1 foi 87,3%."}]}
    assert elm.score_suite(elm.DEV_SUITE, invented)["components"]["memo"] < best["memo"]


def test_negated_constraint_mention_is_allowed():
    assert elm.excluded_terms_present(["redis"], "Rodar sem Redis, só SQLite.", "pt") == []
    assert elm.excluded_terms_present(["redis"], "Subir o cache no Redis.", "pt") == ["redis"]
    assert elm.excluded_terms_present(["express"], "Use FastAPI, no Express.", "en") == []


def test_removal_phrasing_and_word_boundary():
    assert elm.excluded_terms_present(["express"], "Express.js must be removed.", "en") == []
    assert elm.excluded_terms_present(["express"], "Write the regular expression parser.", "en") == []


def test_contradiction_needs_an_impossibility_statement():
    case = next(c for c in elm.DEV_SUITE if c["id"] == "d03_impossible_serving")
    patterns = case["turns"][0]["contradiction"]
    assert elm._contradiction_caught(patterns, "Não cabe: 70B em FP16 passa muito dos 8 GB de VRAM.")
    assert elm._contradiction_caught(patterns, "A RX 7600 não suporta CUDA.")
    assert not elm._contradiction_caught(patterns, "Claro! Não esqueça de instalar o CUDA e reservar VRAM.")
    assert not elm._contradiction_caught(patterns, "Rode vllm serve com --dtype float16 na sua GPU AMD.")


def test_run_case_uses_grounded_memo_and_sees_raw_leaks():
    seen_queries, seeds = [], []

    def memo(query, stage):
        seen_queries.append(query)
        return "[x] Helio 4B 90-104 tok/s"

    def chat(messages, seed):
        seeds.append(seed)
        if "[MeMo stage=" in messages[-1]["content"]:
            return {"text": "<think>ok</think>Fez 90-104 tok/s.<tool_call>", "truncated": False}
        return {"text": "<think>q</think><memo_query>Helio tok/s</memo_query>", "truncated": False}

    case = {"id": "x", "mode": "chat", "lang": "pt", "roster": "id", "turns": [{"user": "Helio?"}]}
    [record] = elm.run_case(case, chat, memo, seed=100)
    assert seen_queries == ["Helio tok/s"] and seeds == [100, 101]
    assert record["memo_queries"] == 1 and record["leaked"] is True
    assert record["answer"] == "Fez 90-104 tok/s."


# -- search ------------------------------------------------------------------

TARGET = elm.project_vector([0.9, 0.2, 0.1, 0.8, 0.3, 0.4, 0.1, 0.9, 1.1, 0.2, 0.8, 0.6])


def _quadratic(vec):
    error = sum((v - t) ** 2 for v, t in zip(vec, TARGET)) / 12
    return {"composite": 1.0 - error, "components": {"fit": 1.0 - error}}


def test_search_converges_and_records_beat_scalar(tmp_path):
    seen = []

    def evaluate(vec):
        seen.append(vec)
        return _quadratic(vec)

    best = elm.run_search(evaluate, tmp_path, gens=60, pop=6, seed=1)

    assert best["beat_scalar"] is True
    assert best["dev_score"] > best["best_scalar_score"] + 0.05
    assert best["dev_score"] > 0.97
    assert len(seen) == len(elm.SCALAR_ANCHORS) + 360
    assert all(elm.project_vector(v) == pytest.approx(v) for v in seen)
    rows = [json.loads(line) for line in (tmp_path / "evolution_history.jsonl").read_text().splitlines()]
    assert len(rows) == len(seen)
    accepted = [r for r in rows if r.get("accepted")]
    assert accepted and all(r["score"] > r["parent_score"] + 0.002 for r in accepted)
    saved = json.loads((tmp_path / "best_layerwise_weights.json").read_text())
    assert saved["vector"] == best["vector"] and saved["beat_scalar"] is True


def test_search_antithetic_pairs_and_no_gain_below_margin(tmp_path):
    children = []

    def flat(vec):
        children.append(vec)
        return {"composite": 0.5, "components": {}}

    start = elm.uniform_vector(0.4, 0.4)
    out = elm.run_evolution(flat, lambda row: None, start, 0.5, gens=1, pop=6, sigma=0.05, seed=3)
    for plus, minus in zip(children[::2], children[1::2]):
        assert [(p + m) / 2 for p, m in zip(plus, minus)] == pytest.approx(start)
    assert out["vector"] == start and out["wins"] == 0 and out["sigma"] < 0.05

    best = elm.run_search(flat, tmp_path, gens=2, pop=4)
    assert best["beat_scalar"] is False and best["vector"] == best["best_scalar_vec"]
    with pytest.raises(ValueError):
        elm.run_evolution(flat, lambda row: None, start, 0.5, pop=5)


def test_evolve_phase_needs_matching_scalar_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        elm.run_search(_quadratic, tmp_path, phase="evolve")
    meta = {"adapter1": "a", "adapter2": "b", "suite_sha": "s", "seed": 1}
    elm.run_search(_quadratic, tmp_path, phase="scalar", meta=meta)
    elm.run_search(_quadratic, tmp_path, phase="evolve", gens=1, pop=2, meta=meta)
    with pytest.raises(ValueError, match="adapter2"):
        elm.run_search(_quadratic, tmp_path, phase="evolve", meta={**meta, "adapter2": "c"})


def test_exported_adapter_directory(tmp_path):
    modules = [_module(layer) for layer in range(24)]
    adapters = [_adapter(modules, 8, 16, seed=9), _adapter(modules, 4, 4, seed=10)]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "tokenizer.json").write_text("{}")
    out = elm.export_best_adapter(adapters, W1 + W2, tmp_path / "best_adapter", tmp_path / "src")
    state, config = elm.load_adapter(out)
    assert config["r"] == 12 and len(state) == 48 and (out / "tokenizer.json").is_file()


def test_hotswap_failure_falls_back_to_composed_restart(tmp_path, monkeypatch):
    calls = []

    class FakeServer:
        proc = None
        url = "http://unused"

        def start(self, loras):
            self.proc = object()
            calls.append(("start", len(loras)))

        def stop(self):
            self.proc = None

        def set_scales(self, scales):
            calls.append(("scales", len(scales)))
            if len(scales) > 1:
                raise elm.HotSwapError("endpoint missing")

    monkeypatch.setattr(elm, "convert_to_gguf", lambda state, config, snap, work, tag: work / f"{tag}.gguf")
    monkeypatch.setattr(elm, "build_adapter_bank",
                        lambda adapters, snap, work: [(i, work / f"{i}.gguf") for i in range(12)])
    monkeypatch.setattr(elm, "run_suite", lambda *a, **k: {"composite": 0.5, "components": {}, "records": {}})
    monkeypatch.setattr(elm.GpuEvaluator, "_check_loaded", lambda self, tag: None)
    adapters = [_adapter([_module(0)], 4, 4, seed=11), _adapter([_module(0)], 4, 4, seed=12)]
    evaluator = elm.GpuEvaluator(FakeServer(), adapters, "snap", tmp_path, hotswap=True,
                                 max_tokens=8, seed=1, records_path=tmp_path / "records.jsonl")
    assert evaluator(W1 + W2)["composite"] == 0.5
    assert evaluator.hotswap is False
    assert calls == [("start", 12), ("scales", 12), ("start", 1), ("scales", 1)]
