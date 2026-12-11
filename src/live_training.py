"""Stream finite trainer metrics into a Qualia table during training."""
from __future__ import annotations

import asyncio
import math
import time

import qualia
from transformers import TrainerCallback


class LiveMetricsCallback(TrainerCallback):
    def __init__(self, run_name: str, table_name: str = "lfm3-sft-training-20261202",
                 *, title: str = "SFT training metrics", metric_names: tuple[str, ...] | None = None,
                 required_finite: tuple[str, ...] | None = None,
                 max_degenerate_steps: int | None = None) -> None:
        self.run_name = run_name
        self.table = qualia.table(table_name, title=title)
        self.metric_names = metric_names or ("loss", "eval_loss", "grad_norm", "learning_rate", "epoch")
        self.required_finite = set(self.metric_names if required_finite is None else required_finite)
        self.start_time = time.monotonic()
        self.batch_index = 0
        self.max_degenerate_steps = max_degenerate_steps
        self.degenerate_counts = {"frac_reward_zero_std": 0, "completions/clipped_ratio": 0}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control
        records = []
        elapsed = float(time.monotonic() - self.start_time)
        for metric in self.metric_names:
            if metric not in logs or logs[metric] is None:
                continue
            value = float(logs[metric])
            if not math.isfinite(value):
                if metric in self.required_finite:
                    raise RuntimeError(f"Non-finite {metric} at step {state.global_step}; stopping training")
                print(f"Skipping undefined {metric} at step {state.global_step}", flush=True)
                continue
            records.append({"run": self.run_name, "step": int(state.global_step),
                            "metric": metric, "value": value, "elapsed_seconds": elapsed})
        if records:
            row_ids = [f"{self.run_name}:{state.global_step}:{self.batch_index}:{row['metric']}" for row in records]
            receipt = asyncio.run(self.table.write(records, row_ids=row_ids))
            print(f"Live metrics table: {receipt['table_id']}, step {state.global_step}", flush=True)
            self.batch_index += 1
        if self.max_degenerate_steps is not None:
            for metric, count in self.degenerate_counts.items():
                if metric in logs and logs[metric] is not None:
                    self.degenerate_counts[metric] = count + 1 if float(logs[metric]) >= 1.0 else 0
                    if self.degenerate_counts[metric] >= self.max_degenerate_steps:
                        raise RuntimeError(f"Persistent {metric}=1 for {self.max_degenerate_steps} steps")
        return control
