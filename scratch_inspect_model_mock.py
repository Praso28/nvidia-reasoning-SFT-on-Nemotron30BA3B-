import sys
import importlib.util
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

# Define the mock modules we need
mock_names = [
    "mamba_ssm",
    "mamba_ssm.ops",
    "mamba_ssm.ops.triton",
    "mamba_ssm.ops.triton.layernorm_gated",
    "mamba_ssm.ops.triton.selective_state_update",
    "mamba_ssm.modules",
    "mamba_ssm.modules.mamba_simple",
    "mamba_ssm.modules.mamba2_simple",
    "mamba_ssm.ops.triton.ssd_combined",
    "causal_conv1d",
    "causal_conv1d.causal_conv1d_fn",
]

# Create MagicMocks with a dummy __spec__
for name in mock_names:
    mock_mod = MagicMock()
    mock_mod.__spec__ = ModuleSpec(name, None)
    sys.modules[name] = mock_mod

# Override find_spec to handle these mock modules
orig_find_spec = importlib.util.find_spec
def my_find_spec(name, package=None):
    if name in mock_names or any(name.startswith(m + ".") for m in mock_names):
        return ModuleSpec(name, None)
    try:
        return orig_find_spec(name, package)
    except Exception:
        return None

importlib.util.find_spec = my_find_spec

# Also mock transformers' package checks just in case
import transformers.utils.import_utils as import_utils
import_utils.is_mamba_2_ssm_available = lambda: True
import_utils.is_causal_conv1d_available = lambda: True

import torch
from transformers import AutoConfig, AutoModelForCausalLM

def main():
    model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print("Loading config...")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    print("Model type:", getattr(config, "model_type", None))
    print("Architectures:", getattr(config, "architectures", None))
    
    print("\nInstantiating model on meta device...")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    print("\nPrinting all named modules:")
    with open("nemotron_modules.txt", "w", encoding="utf-8") as f:
        for name, module in model.named_modules():
            f.write(f"{name} | {type(module).__name__}\n")
    print("Saved named modules to nemotron_modules.txt.")

if __name__ == "__main__":
    main()
