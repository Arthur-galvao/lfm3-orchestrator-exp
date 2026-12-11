"""Resume the L4 GRPO checkpoint on A100 with state and reference checks."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_grpo import build_config_options, load_jsonl, make_reward_fn, validate_sft_reference
from src.live_training import LiveMetricsCallback


def assert_nested_equal(actual, expected, label):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise RuntimeError(f"Checkpoint mismatch: {label}")
    elif isinstance(expected, np.ndarray):
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"Checkpoint mismatch: {label}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise RuntimeError(f"Checkpoint keys differ: {label}")
        for key in expected:
            assert_nested_equal(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise RuntimeError(f"Checkpoint length differs: {label}")
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_nested_equal(a, e, f"{label}[{index}]")
    elif actual != expected:
        raise RuntimeError(f"Checkpoint value differs: {label}: {actual} != {expected}")


class CheckedResumeTrainer(GRPOTrainer):
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        current = self.model if model is None else model
        for adapter, subdir in (("default", ""), ("ref", "ref")):
            expected = load_file(str(Path(resume_from_checkpoint) / subdir / "adapter_model.safetensors"))
            actual = get_peft_model_state_dict(current, adapter_name=adapter)
            assert_nested_equal(actual, expected, f"adapter.{adapter}")
        reference_parameters = [p for name, p in current.named_parameters() if '.ref.' in name]
        trainable_parameters = [p for name, p in current.named_parameters() if '.default.' in name and p.requires_grad]
        if not reference_parameters or any(p.requires_grad for p in reference_parameters) or not trainable_parameters:
            raise RuntimeError('Invalid trainability after checkpoint restore')
        print("RESUME_CHECK adapters default and frozen reference match checkpoint", flush=True)

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint:
            saved_optimizer = torch.load(Path(checkpoint) / "optimizer.pt", map_location="cpu", weights_only=True)
            saved_scheduler = torch.load(Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True)
            assert_nested_equal(self.optimizer.state_dict(), saved_optimizer, "optimizer")
            assert_nested_equal(self.lr_scheduler.state_dict(), saved_scheduler, "scheduler")
            print("RESUME_CHECK optimizer and scheduler state match checkpoint", flush=True)

    def _load_rng_state(self, checkpoint):
        super()._load_rng_state(checkpoint)
        saved = torch.load(Path(checkpoint) / "rng_state.pth", map_location="cpu", weights_only=False)
        assert_nested_equal(random.getstate(), saved["python"], "rng.python")
        assert_nested_equal(np.random.get_state(), saved["numpy"], "rng.numpy")
        assert_nested_equal(torch.random.get_rng_state(), saved["cpu"], "rng.cpu")
        assert_nested_equal(torch.cuda.get_rng_state(), saved["cuda"], "rng.cuda")
        print("RESUME_CHECK Python, NumPy, CPU and CUDA RNG states match checkpoint", flush=True)


class ResumeGate(TrainerCallback):
    def __init__(self, expected_step, stop_after):
        self.expected_step = expected_step
        self.stop_after = stop_after

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != self.expected_step:
            raise RuntimeError(f"Expected step {self.expected_step}, got {state.global_step}")
        print(f"RESUME_CHECK global_step={state.global_step}", flush=True)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_after is not None and state.global_step >= self.stop_after:
            control.should_save = True
            control.should_training_stop = True
        return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data/train_grpo.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--final-dir", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--trace-forward", action="store_true")
    parser.add_argument("--safe-positions", action="store_true")
    parser.add_argument("--capture-input", type=Path)
    parser.add_argument("--capture-no-positions", type=Path)
    parser.add_argument("--score-probe", type=Path)
    args = parser.parse_args()
    checkpoint_state = json.loads((args.resume / "trainer_state.json").read_text())
    expected_step = checkpoint_state["global_step"]
    sft_tensors = load_file(str(args.sft_adapter / "adapter_model.safetensors"))
    ref_tensors = load_file(str(args.resume / "ref/adapter_model.safetensors"))
    assert_nested_equal(ref_tensors, sft_tensors, "checkpoint_reference_vs_original_sft")
    del sft_tensors, ref_tensors
    print("RESUME_CHECK checkpoint reference equals original SFT adapter", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)
    if args.safe_positions:
        def remove_redundant_positions(module, inputs, kwargs):
            positions = kwargs.get('position_ids')
            if positions is None:
                if args.capture_no_positions is not None:
                    print('TRACE capturing first forward without position_ids', flush=True)
                    torch.save({k: v.detach().cpu() for k, v in kwargs.items() if isinstance(v, torch.Tensor)}, args.capture_no_positions)
                    raise RuntimeError('Intentional stop after capturing scoring input')
                return inputs, kwargs
            expected = torch.arange(positions.shape[-1], device=positions.device).expand_as(positions)
            mask = kwargs.get('attention_mask')
            if not torch.equal(positions, expected) or (mask is not None and
                    (not isinstance(mask, torch.Tensor) or not bool(mask.bool().all()))):
                raise RuntimeError('Refusing position workaround for padding or noncontiguous positions')
            updated = dict(kwargs)
            updated.pop('position_ids')
            return inputs, updated
        model.get_base_model().register_forward_pre_hook(remove_redundant_positions, with_kwargs=True)
    if args.trace_forward:
        counter = [0]
        def trace_forward(module, inputs, output):
            counter[0] += 1
            if counter[0] <= 3 or counter[0] % 16 == 0:
                mem_file = Path('/sys/fs/cgroup/memory.current')
                host_gib = int(mem_file.read_text().strip()) / 2**30 if mem_file.exists() else -1
                print(f"TRACE forward={counter[0]} gpu_allocated_GiB={torch.cuda.memory_allocated()/2**30:.2f} gpu_reserved_GiB={torch.cuda.memory_reserved()/2**30:.2f} cgroup_GiB={host_gib:.2f}", flush=True)
        def trace_input(module, inputs, kwargs):
            ids = kwargs.get('input_ids', inputs[0] if inputs else None)
            if counter[0] < 3 and ids is not None:
                print(f"TRACE begin_forward shape={tuple(ids.shape)} gpu_reserved_GiB={torch.cuda.memory_reserved()/2**30:.2f}", flush=True)
            if args.capture_input is not None:
                torch.save({k: v.detach().cpu() for k, v in kwargs.items() if isinstance(v, torch.Tensor)}, args.capture_input)
                raise RuntimeError('Intentional stop after capturing actual training input')
        model.get_base_model().register_forward_pre_hook(trace_input, with_kwargs=True)
        model.get_base_model().register_forward_hook(trace_forward)
    rows = load_jsonl(args.train_file)
    data = Dataset.from_list([{"prompt": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True),
                               "gold": r["gold"], "roster_name": r.get("roster_name", "id")} for r in rows])
    options = argparse.Namespace(output_dir=args.output_dir, max_steps=300, num_generations=4,
                                 max_completion_length=640, lr=1e-5, beta=0.04, save_steps=1, seed=42)
    config = GRPOConfig(**build_config_options(options))
    metrics = LiveMetricsCallback(args.run_name, table_name="lfm3-grpo-training-20261202", title="GRPO training metrics",
        metric_names=("loss", "grad_norm", "learning_rate", "epoch", "reward", "reward_std", "frac_reward_zero_std",
                      "kl", "entropy", "completions/mean_length", "completions/clipped_ratio", "clip_ratio/region_mean", "step_time"),
        required_finite=("loss", "grad_norm", "learning_rate", "reward", "kl"), max_degenerate_steps=10)
    trainer = CheckedResumeTrainer(model=model, processing_class=tok, reward_funcs=[make_reward_fn()],
        args=config, train_dataset=data, callbacks=[metrics, ResumeGate(expected_step, args.stop_after)])
    validate_sft_reference(model)
    if args.score_probe is not None:
        cpu_batch = torch.load(args.score_probe, weights_only=True)
        nonignored = (cpu_batch['labels'] != -100).nonzero()
        keep = cpu_batch['input_ids'].shape[1] - int(nonignored[:, 1].min())
        batch = {k: v.to(model.device) for k, v in cpu_batch.items()}
        print(f'SCORE_PROBE batch={tuple(batch["input_ids"].shape)} keep={keep}', flush=True)
        with torch.no_grad():
            values = trainer._get_per_token_logps_and_entropies(model, batch['input_ids'], batch['attention_mask'], keep, compute_entropy=True)
        print(f'SCORE_PROBE passed logp={tuple(values[0].shape)} finite={bool(torch.isfinite(values[0]).all())}', flush=True)
        return
    trainer.train(resume_from_checkpoint=str(args.resume))
    print(f"RESUME_RESULT global_step={trainer.state.global_step}", flush=True)
    if args.final_dir is not None and trainer.state.global_step >= 300:
        args.final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(args.final_dir), selected_adapters=["default"])
        tok.save_pretrained(str(args.final_dir))
        print(f"Saved final adapter to {args.final_dir}", flush=True)


if __name__ == "__main__":
    main()
