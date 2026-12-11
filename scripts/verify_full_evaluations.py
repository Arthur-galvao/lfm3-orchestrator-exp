"""Verify full evaluation artifacts against immutable inputs and recorded metrics."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID, ROSTER_OOD
from src.rewards import score_prediction

TABLE = "lfm3-orchestrator-eval-20261202"
RUNS = {"base_fewshot_full": True, "sft_seed_full": False}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main() -> None:
    snapshot = await qualia.table(TABLE).read()
    table = {(row["run"], row["split"]): row for row in snapshot["rows"]}
    for run, few_shot in RUNS.items():
        for split in ("id", "ood"):
            data_path = ROOT / "data" / f"eval_immutable_{split}.jsonl"
            output_path = ROOT / "outputs" / f"eval_{run}_{split}.jsonl"
            manifest = json.loads(output_path.with_suffix(".meta.json").read_text())
            inputs, outputs = read_jsonl(data_path), read_jsonl(output_path)
            row = table[(run, split)]
            assert len(inputs) == len(outputs) == row["n"]
            assert [item["id"] for item in inputs] == [item["id"] for item in outputs]
            assert manifest["input_sha256"] == sha256(data_path)
            assert manifest["evaluator_sha256"] == sha256(ROOT / "scripts" / "evaluate.py")
            assert manifest["contract_sha256"] == sha256(ROOT / "src" / "contract.py")
            assert manifest["rewards_sha256"] == sha256(ROOT / "src" / "rewards.py")
            assert manifest["seed"] == row["seed"] == 42
            assert manifest["max_new_tokens"] == row["max_new_tokens"] == 768
            assert manifest["few_shot"] == row["few_shot"] == few_shot
            assert manifest["use_cache"] is False and row["use_cache"] is False
            if not few_shot:
                adapter = ROOT / manifest["adapter"] / "adapter_model.safetensors"
                assert manifest["adapter_sha256"] == sha256(adapter)
            scores = [score_prediction(output["raw_text"], source["gold"],
                        roster=ROSTER_OOD if split == "ood" else ROSTER_ID)
                      for source, output in zip(inputs, outputs)]
            n = len(scores)
            dispatch_count = sum(item["gold"]["expected_mode"] == "dispatch" for item in inputs)
            expected = {
                "composite": round(sum(s.composite for s in scores) / n, 4),
                "format_valid": round(sum(s.format_valid for s in scores) / n, 4),
                "mode_acc": round(sum(s.mode_correct for s in scores) / n, 4),
                "over_asking_rate": round(sum(s.over_asking for s in scores) / max(1, dispatch_count), 4),
            }
            for name, value in expected.items():
                assert row[name] == value, (run, split, name, row[name], value)
            print(f"Verified {run}/{split}: {n} outputs and table metrics")
    print(f"Verified comparison table {snapshot['table_id']}")


if __name__ == "__main__":
    asyncio.run(main())
