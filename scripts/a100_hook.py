"""Run a script with the A100 safe_positions pre-hook on every PeftModel."""
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peft import PeftModel
from scripts.train_eggroll_a100 import safe_positions
_orig = PeftModel.from_pretrained.__func__
def _patched(cls, *args, **kwargs):
    model = _orig(cls, *args, **kwargs)
    model.get_base_model().register_forward_pre_hook(safe_positions, with_kwargs=True)
    return model
PeftModel.from_pretrained = classmethod(_patched)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
