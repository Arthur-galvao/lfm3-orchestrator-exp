"""Score existing raw predictions against each stress row's exact roster (no model loading)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import build_system_prompt
from src.rewards import score_prediction


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_rows(rows: list[dict], predictions: list[dict]) -> list[dict]:
    by_id = {p["id"]: p["raw_text"] for p in predictions}
    if len(by_id) != len(predictions) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs in rows or predictions")
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Prediction IDs must match the entire dataset exactly")
    results = []
    for row in rows:
        roster = row["roster"]
        if row["messages"][0]["content"] != build_system_prompt(roster, few_shot=False):
            raise ValueError(f"Prompt/roster mismatch for {row['id']}")
        score = score_prediction(by_id[row["id"]], row["gold"], roster=roster)
        results.append({"id": row["id"], "family_id": row["family_id"], "archetype": row["archetype"],
                        "expected_mode": row["gold"]["expected_mode"], "composite": score.composite,
                        "format_valid": score.format_valid, "mode_correct": score.mode_correct,
                        "over_asking": score.over_asking, "premature_dispatch": score.premature_dispatch,
                        "schema_errors": score.parsed.schema_errors})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/eval_stress_perturb.jsonl")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL containing id and raw_text for every item")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file; never overwrites an existing file")
    args = parser.parse_args()
    rows, predictions = load_jsonl(args.data), load_jsonl(args.predictions)
    scores = score_rows(rows, predictions)
    with args.output.open("x", encoding="utf-8") as out:
        for score in scores:
            out.write(json.dumps(score, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(scores), "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                      "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                      "mean_composite": sum(r["composite"] for r in scores) / len(scores)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
