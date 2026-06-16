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

import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType

def main():
    print("=== INITIALIZING DIAGNOSTICS & SMOKE TEST ===")
    
    model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print(f"Loading config for {model_name}...")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    
    # Configure tiny model parameters for local CPU execution
    config.num_hidden_layers = 6
    config.hidden_size = 128
    config.mamba_num_heads = 8
    config.mamba_head_dim = 32
    config.n_groups = 2
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.n_routed_experts = 4
    config.num_experts_per_tok = 2
    
    # Layer pattern: Mamba, MoE, Attention, Mamba, MoE, Attention
    config.hybrid_override_pattern = "MO*MO*"
    
    print("Instantiating tiny model from config on CPU...")
    base_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    # Apply LoRA config
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "in_proj", "out_proj", "up_proj", "down_proj", "lm_head"],
        bias="none"
    )
    model = get_peft_model(base_model, peft_config)
    
    # Replace metadata device attributes
    for name, module in model.named_modules():
        for attr_name, param in list(module._parameters.items()):
            if param is not None and param.device.type == "meta":
                module._parameters[attr_name] = nn.Parameter(torch.zeros_like(param, device="cpu"))
        for attr_name, buf in list(module._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                module._buffers[attr_name] = torch.zeros_like(buf, device="cpu")

    print("\n--- 1. LORA-INSTRUMENTED MODULE COUNTS & PARAMETERS ---")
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
    print("LoRA parameters by block type:")
    for key in counts:
        print(f"  {key:<10} : Modules={counts[key]:<3} | Params={params[key]:<12,} ({params[key]/total_lora_params*100:.2f}%)")

    # Generate static dummy input batch for the comparative training run
    overfit_inputs = torch.randint(0, config.vocab_size, (2, 32))
    overfit_labels = overfit_inputs.clone()
    
    # Save the initial model state to ensure exact same starting weights for both runs
    initial_weights = {k: v.clone() for k, v in model.state_dict().items()}
    
    print("\n--- 2. GRADIENT FLOW TEST & COMPARATIVE TRAINING (BYPASSED VS ACTIVE) ---")
    
    # -- RUN A: WITH IDENTITY BYPASS (Model A) --
    print("\n[RUN A] Training Model A (Mamba Bypassed) for 20 steps...")
    
    # Apply identity bypass
    for name, module in model.named_modules():
        if type(module).__name__ == "NemotronHMamba2Mixer":
            def dummy_forward(self, hidden_states, *args, **kwargs):
                return hidden_states
            module.forward = types.MethodType(dummy_forward, module)
            
    # Forward & Backward pass (to inspect grad existence)
    model.zero_grad()
    out_bypass = model(input_ids=overfit_inputs, labels=overfit_labels)
    out_bypass.loss.backward()
    
    # Check grads
    grad_attention = model.base_model.model.backbone.layers[2].mixer.q_proj.lora_A.default.weight.grad
    grad_mamba_in = model.base_model.model.backbone.layers[0].mixer.in_proj.lora_A.default.weight.grad
    grad_mamba_out = model.base_model.model.backbone.layers[0].mixer.out_proj.lora_A.default.weight.grad
    
    print("Gradient Norms (Bypassed):")
    print(f"  Attention q_proj.lora_A: {grad_attention.norm().item():.4e}" if grad_attention is not None else "  Attention q_proj: None")
    print(f"  Mamba in_proj.lora_A   : {grad_mamba_in.norm().item():.4e}" if grad_mamba_in is not None else "  Mamba in_proj: None")
    print(f"  Mamba out_proj.lora_A  : {grad_mamba_out.norm().item():.4e}" if grad_mamba_out is not None else "  Mamba out_proj: None")
    
    # Load initial state dict and setup optimizer for comparative loop
    model.load_state_dict({k: v.clone() for k, v in initial_weights.items()})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    losses_bypass = []
    for step in range(20):
        optimizer.zero_grad()
        out = model(input_ids=overfit_inputs, labels=overfit_labels)
        loss = out.loss
        loss.backward()
        optimizer.step()
        losses_bypass.append(loss.item())
        
    print(f"  Model A (Bypassed) Initial Loss: {losses_bypass[0]:.4f} -> Final Loss (Step 20): {losses_bypass[-1]:.4f}")
    
    # -- RUN B: WITHOUT BYPASS (Model B) --
    print("\n[RUN B] Training Model B (Mamba Active) for 20 steps...")
    
    # Restore Mamba mixer forward method to the original class method
    modeling_module = sys.modules[base_model.__module__]
    NemotronHMamba2Mixer = modeling_module.NemotronHMamba2Mixer
    for name, module in model.named_modules():
        if type(module).__name__ == "NemotronHMamba2Mixer":
            module.forward = types.MethodType(NemotronHMamba2Mixer.forward, module)
            
    # Load initial state dict and setup optimizer
    model.load_state_dict({k: v.clone() for k, v in initial_weights.items()})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    losses_active = []
    for step in range(20):
        optimizer.zero_grad()
        out = model(input_ids=overfit_inputs, labels=overfit_labels)
        loss = out.loss
        loss.backward()
        optimizer.step()
        losses_active.append(loss.item())
        
    print(f"  Model B (Active) Initial Loss: {losses_active[0]:.4f} -> Final Loss (Step 20): {losses_active[-1]:.4f}")
    
    print("\n--- 3. COMPARISON TABLE ---")
    print(f"  {'Step':<5} | {'Model A (Bypassed)':<20} | {'Model B (Active)':<20} | {'Loss Difference':<20}")
    print(f"  {'-'*5} + {'-'*20} + {'-'*20} + {'-'*20}")
    for i in range(20):
        diff = losses_bypass[i] - losses_active[i]
        print(f"  {i+1:02d}    | {losses_bypass[i]:<20.4f} | {losses_active[i]:<20.4f} | {diff:<20.4f}")
        
    print("\n--- 4. FINAL VERDICT ---")
    if losses_active[-1] < losses_bypass[-1]:
        gain = losses_bypass[-1] - losses_active[-1]
        print(f"Verdict: PASS (Active Mamba converges faster/better by a delta loss of {gain:.4f})")
    else:
        print("Verdict: FAIL (Active Mamba did not outperform Bypassed Mamba in convergence rate)")


if __name__ == "__main__":
    main()
