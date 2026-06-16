import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import types
import re

# 1. Pure PyTorch Fallback implementation
def rmsnorm_fn_pytorch(x, weight, bias=None, z=None, eps=1e-6, group_size=None, norm_before_gate=False):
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

# 2. Validation runner
def run_validation():
    print("=== STEP 1: COMPARING PYTORCH FALLBACK VS TRITON KERNEL ===")
    try:
        from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn as rmsnorm_fn_triton
        print("[OK] Imported Triton rmsnorm_fn successfully.")
    except ImportError:
        print("[FAIL] Could not import Triton rmsnorm_fn (this is expected if running offline on Blackwell without sm_120 compilation).")
        rmsnorm_fn_triton = None

    if rmsnorm_fn_triton is not None:
        # Configurations to test (including standard configurations in Nemotron-3-Nano)
        # Nemotron configuration: group_size = intermediate_size // n_groups = 4096 // 4 = 1024
        test_cases = [
            # (shape, eps, group_size, norm_before_gate)
            ((4, 512, 4096), 1e-5, 1024, False),
            ((2, 1024, 2048), 1e-6, 512, False),
            ((1, 128, 1024), 1e-5, None, False),
        ]
        
        for idx, (shape, eps, group_size, norm_before_gate) in enumerate(test_cases):
            print(f"\nTest Case {idx+1}: Shape={shape}, eps={eps}, group_size={group_size}, norm_before_gate={norm_before_gate}")
            
            # Generate identical inputs in BF16 (model's default dtype)
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            z = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            weight = torch.rand(shape[-1], device="cuda", dtype=torch.bfloat16)
            bias = torch.rand(shape[-1], device="cuda", dtype=torch.bfloat16) if random_bias else None
            
            # Run Triton
            out_triton = rmsnorm_fn_triton(
                x, weight, bias=bias, z=z, eps=eps, group_size=group_size, norm_before_gate=norm_before_gate
            )
            # Run PyTorch Fallback
            out_pytorch = rmsnorm_fn_pytorch(
                x, weight, bias=bias, z=z, eps=eps, group_size=group_size, norm_before_gate=norm_before_gate
            )
            
            # Compute differences
            diff = (out_triton.float() - out_pytorch.float()).abs()
            mean_err = diff.mean().item()
            max_err = diff.max().item()
            
            # Compute relative error
            rel_diff = diff / (out_triton.float().abs() + 1e-8)
            mean_rel_err = rel_diff.mean().item()
            
            print(f"  Mean Absolute Error: {mean_err:.2e}")
            print(f"  Max Absolute Error:  {max_err:.2e}")
            print(f"  Mean Relative Error: {mean_rel_err:.2e}")
            
            # BF16 machine epsilon is ~9.7e-4, so errors below 1e-4 are numerically identical
            if max_err < 1e-4:
                print("  Verdict: PASS (Numerically Identical)")
            else:
                print("  Verdict: WARNING (Numerical discrepancy found)")

    print("\n=== STEP 2: VERIFYING MAMBA MIXER FORWARD PASS & GRADIENT FLOW ===")
    from transformers import AutoConfig, AutoModelForCausalLM
    
    model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print(f"Loading config for {model_name}...")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    
    # Temporarily set up dummy environment to allow loading config class
    # but patch import_utils to return False so that the PyTorch fallback path is used
    try:
        import transformers.utils.import_utils as _iu
        _iu.is_mamba_2_ssm_available = lambda: False
        _iu.is_causal_conv1d_available = lambda: False
    except Exception:
        pass

    # Inject PyTorch fallback rmsnorm_fn into sys.modules so the model's import statement passes
    mamba_ssm_dummy = types.ModuleType("mamba_ssm")
    sys.modules["mamba_ssm"] = mamba_ssm_dummy
    mamba_ssm_dummy.ops = types.ModuleType("mamba_ssm.ops")
    sys.modules["mamba_ssm.ops"] = mamba_ssm_dummy.ops
    mamba_ssm_dummy.ops.triton = types.ModuleType("mamba_ssm.ops.triton")
    sys.modules["mamba_ssm.ops.triton"] = mamba_ssm_dummy.ops.triton
    mamba_ssm_dummy.ops.triton.layernorm_gated = types.ModuleType("mamba_ssm.ops.triton.layernorm_gated")
    sys.modules["mamba_ssm.ops.triton.layernorm_gated"] = mamba_ssm_dummy.ops.triton.layernorm_gated
    mamba_ssm_dummy.ops.triton.layernorm_gated.rmsnorm_fn = rmsnorm_fn_pytorch

    # Instantiate one model layer
    print("Instantiating NemotronHBlock...")
    from transformers.models.auto.auto_factory import get_class_from_dynamic_module
    # Find class reference
    class_ref = config.auto_map["AutoModelForCausalLM"]
    model_class = get_class_from_dynamic_module(class_ref, model_name)
    
    # Import the block and mixer classes directly from HF cache modules
    module_path = model_class.__module__
    modeling_module = sys.modules[module_path]
    NemotronHBlock = modeling_module.NemotronHBlock
    
    # Create block on CUDA in BF16
    block = NemotronHBlock(config, layer_idx=0).to(device="cuda", dtype=torch.bfloat16)
    block.train()
    
    # Generate random input tensor that requires grad
    x = torch.randn(2, 64, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    
    print("\nRunning forward pass through layer...")
    # Verify that the forward pass succeeds and outputs differ from inputs
    out = block(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    
    diff_from_input = (out - x).abs().mean().item()
    print(f"Mean diff from input: {diff_from_input:.4f} (verifies it is NOT an identity function)")
    
    # Verify gradient flow
    print("\nRunning backward pass and verifying gradients...")
    loss = out.sum()
    loss.backward()
    
    # Verify that block params (including Mamba weights) have non-zero grads
    mamba_grads = []
    for name, param in block.named_parameters():
        if "mixer" in name:
            if param.grad is not None:
                mamba_grads.append((name, param.grad.abs().mean().item()))
            else:
                mamba_grads.append((name, None))
                
    active_grads = [name for name, grad in mamba_grads if grad is not None and grad > 0]
    print(f"Mamba parameters with active gradients: {len(active_grads)} / {len(mamba_grads)}")
    if len(active_grads) == len(mamba_grads):
        print("Verdict: PASS (Gradients propagate normally through all Mamba params)")
    else:
        print("Verdict: FAIL (Some gradients are missing or zero)")

if __name__ == "__main__":
    run_validation()
