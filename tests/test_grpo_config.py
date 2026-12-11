"""CPU checks for GRPO CLI, reference integrity and live metrics handling."""
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_grpo import build_config_options, parse_args, validate_sft_reference


class AdapterFixture:
    def __init__(self):
        self.peft_config = {'default': object(), 'ref': object()}
        self.params = {
            'lora_A.default.weight': torch.nn.Parameter(torch.tensor([1.0, 2.0])),
            'lora_A.ref.weight': torch.nn.Parameter(torch.tensor([1.0, 2.0]), requires_grad=False),
        }

    def named_parameters(self):
        return self.params.items()


class GRPOConfigTests(unittest.TestCase):
    def test_small_cli_and_compatible_config(self):
        args = parse_args(['--sft-adapter', 'outputs/sft/final', '--max-steps', '2',
                           '--max-completion-length', '32', '--num-generations', '2', '--save-steps', '1'])
        options = build_config_options(args)
        self.assertEqual((options['max_steps'], options['max_completion_length']), (2, 32))
        self.assertEqual(options['warmup_steps'], 0)
        self.assertNotIn('warmup_ratio', options)
        self.assertEqual(options['generation_kwargs'], {'use_cache': False})
        self.assertEqual(options['logging_steps'], 1)
        self.assertEqual(options['save_steps'], 1)
        self.assertFalse(options['logging_nan_inf_filter'])
        self.assertEqual(options['gradient_accumulation_steps'] % options['num_generations'], 0)
        args_300 = parse_args(['--sft-adapter', 'x'])
        self.assertEqual(build_config_options(args_300)['warmup_steps'], 30)

    def test_invalid_batch_and_length_fail_before_loading_model(self):
        for flag, value in [('--num-generations', '3'), ('--num-generations', '1'),
                            ('--max-steps', '0'), ('--max-completion-length', '0'), ('--save-steps', '0')]:
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                parse_args(['--sft-adapter', 'x', flag, value])

    def test_frozen_reference_integrity(self):
        adapter = AdapterFixture()
        validate_sft_reference(adapter)
        adapter.params['lora_A.ref.weight'].data[0] += 1
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            validate_sft_reference(adapter)
        adapter.params['lora_A.ref.weight'].data[0] -= 1
        adapter.params['lora_A.ref.weight'].requires_grad = True
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            validate_sft_reference(adapter)
        del adapter.peft_config['ref']
        with self.assertRaisesRegex(RuntimeError, 'did not create'):
            validate_sft_reference(adapter)

    def test_live_metrics_optional_nan_and_required_nan(self):
        spec = importlib.util.spec_from_file_location('test_live_training', ROOT / 'src' / 'live_training.py')
        module = importlib.util.module_from_spec(spec)
        fake_transformers = types.ModuleType('transformers')
        fake_transformers.TrainerCallback = object
        class FakeTable:
            def __init__(self):
                self.writes = []
            async def write(self, rows, row_ids):
                self.writes.append((rows, row_ids))
                return {'table_id': 'test-table'}
        table = FakeTable()
        with patch.dict(sys.modules, {'transformers': fake_transformers}):
            spec.loader.exec_module(module)
        with patch.object(module.qualia, 'table', return_value=table):
            callback = module.LiveMetricsCallback('run', metric_names=('loss', 'entropy'), required_finite=('loss',))
            control = object()
            self.assertIs(callback.on_log(None, types.SimpleNamespace(global_step=1), control,
                                          {'loss': 0.5, 'entropy': math.nan}), control)
            self.assertEqual([r['metric'] for r in table.writes[0][0]], ['loss'])
            with self.assertRaisesRegex(RuntimeError, 'Non-finite loss'):
                callback.on_log(None, types.SimpleNamespace(global_step=2), control, {'loss': math.inf})
            guard = module.LiveMetricsCallback('guard', metric_names=('frac_reward_zero_std',),
                                               required_finite=(), max_degenerate_steps=2)
            guard.on_log(None, types.SimpleNamespace(global_step=1), control, {'frac_reward_zero_std': 1.0})
            guard.on_log(None, types.SimpleNamespace(global_step=2), control, {'frac_reward_zero_std': 0.0})
            guard.on_log(None, types.SimpleNamespace(global_step=3), control, {'frac_reward_zero_std': 1.0})
            with self.assertRaisesRegex(RuntimeError, 'Persistent frac_reward_zero_std'):
                guard.on_log(None, types.SimpleNamespace(global_step=4), control, {'frac_reward_zero_std': 1.0})


if __name__ == '__main__':
    unittest.main()
