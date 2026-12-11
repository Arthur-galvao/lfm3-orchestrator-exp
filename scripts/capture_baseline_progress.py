"""Capture a timestamped diagnostic of completed base-model output records."""
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import qualia

ROOT = Path(__file__).resolve().parents[1]


async def main():
    path = ROOT / "outputs" / "eval_base_fewshot_full_id.jsonl"
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    record = {
        "run": "base_fewshot_full",
        "split": "id",
        "n_completed": len(rows),
        "no_valid_json": sum("no valid JSON object found after </think>" in row["schema_errors"] for row in rows),
        "no_think_end": sum("</think>" not in row["raw_text"] for row in rows),
        "mean_composite": sum(row["composite"] for row in rows) / len(rows),
    }
    timestamp = datetime.now(timezone.utc).isoformat()
    receipt = await qualia.table("lfm3-baseline-progress-diagnostic", title="Baseline generation diagnostic").write(
        [record], row_ids=[timestamp]
    )
    print("Diagnostic", record, "table", receipt["table_id"])


if __name__ == "__main__":
    asyncio.run(main())
