import sys
import os
import types
import importlib.util
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

# --- 1. Robust import-level mocking of mamba_ssm and causal_conv1d ---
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

# Set up dummy modules to satisfy imports without errors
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

# Define PyTorch fallback rmsnorm_fn
def rmsnorm_fn_pytorch(x, weight, bias=None, z=None, eps=1e-6, group_size=None, norm_before_gate=False):
    import torch
    import torch.nn.functional as F
    input_dtype = x.dtype
    x = x.to(torch.float32)
    if z is not None:
        z = z.to(torch.float32)
        
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
        
    if group_size is not None:
        shape = x.shape
        x = x.view(*shape[:-1], shape[-1] // group_size, group_size)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        x = x.view(*shape)
    else:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        
    if z is not None and norm_before_gate:
        x = x * F.silu(z)
        
    x = x * weight.to(torch.float32)
    if bias is not None:
        x = x + bias.to(torch.float32)
        
    return x.to(input_dtype)

# Inject mock rmsnorm_fn
layernorm_gated = types.ModuleType("mamba_ssm.ops.triton.layernorm_gated")
layernorm_gated.rmsnorm_fn = rmsnorm_fn_pytorch
sys.modules["mamba_ssm.ops.triton.layernorm_gated"] = layernorm_gated

# Patch import_utils flags to False to force PyTorch fallback path
try:
    import transformers.utils.import_utils as _iu
    _iu.is_mamba_2_ssm_available = lambda: False
    _iu.is_causal_conv1d_available = lambda: False
except Exception:
    pass

import torch
if not torch.cuda.is_available():
    class DummyStream:
        pass
    class DummyContext:
        def __enter__(self): return self
        def __exit__(self, exc_type, exc_val, exc_tb): pass
    torch.cuda.default_stream = lambda device=None: DummyStream()
    torch.cuda.stream = lambda stream: DummyContext()
    torch.cuda.is_bf16_supported = lambda: False

from transformers import AutoConfig, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType

def main():
    model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print(f"Loading config for {model_name}...")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    
    print("Instantiating meta model...")
    # Using device_map="meta" prevents loading weights or allocating memory
    with torch.device("meta"):
        base_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj", "lm_head"],
        bias="none"
    )
    
    print("Applying LoRA config on meta device...")
    model = get_peft_model(base_model, peft_config)
    
    print("\n--- LoRA Parameter Breakdown ---")
    counts = {"mamba": 0, "attention": 0, "moe": 0, "lm_head": 0}
    params = {"mamba": 0, "attention": 0, "moe": 0, "lm_head": 0}
    
    for name, param in model.named_parameters():
        if "lora_" in name:
            p_count = param.numel()
            if "lm_head" in name:
                counts["lm_head"] += 1
                params["lm_head"] += p_count
            elif "layers." in name:
                # Find layer index
                idx = int(name.split("layers.")[1].split(".")[0])
                b_type = config.layers_block_type[idx]
                counts[b_type] += 1
                params[b_type] += p_count
                
    total_lora_params = sum(params.values())
    print(f"Total Trainable Parameters: {total_lora_params:,}")
    print("LoRA parameters by block type:")
    for key in counts:
        percentage = (params[key] / total_lora_params * 100) if total_lora_params > 0 else 0
        # Since each adapter has lora_A and lora_B, the number of target modules is counts[key] / 2
        modules_count = counts[key] // 2
        print(f"  {key:<10} : Modules={modules_count:<5} | Params={params[key]:<12,} ({percentage:.2f}%)")

if __name__ == "__main__":
    main()
