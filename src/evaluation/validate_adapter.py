"""Validation script for checking LoRA adapter compatibility with the competition runtime.

Statically checks the config and safetensors weight keys, shapes, and count.
Optionally runs offline vLLM engine initialization to guarantee loading compatibility.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

def print_result(name: str, passed: bool, message: str = "") -> None:
    status = "PASSED" if passed else "FAILED"
    color = "\033[92m" if passed else "\033[91m"
    reset = "\033[0m"
    print(f"[{color}{status}{reset}] {name:<30} {message}")

def validate_adapter_static(adapter_dir: Path, smoke_test: bool = False) -> bool:
    print(f"\n--- Statically Auditing Adapter at: {adapter_dir.resolve()} ---")
    
    config_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    
    # 1. Verify files exist
    files_ok = config_path.exists() and weights_path.exists()
    print_result("Files existence", files_ok, f"config: {config_path.exists()}, weights: {weights_path.exists()}")
    if not files_ok:
        return False
        
    # 2. Check config properties
    try:
        with open(config_path) as f:
            config = json.load(f)
    except Exception as e:
        print_result("Config loading", False, f"Error: {e}")
        return False
        
    rank = config.get("r", 0)
    rank_ok = rank <= 32
    print_result("LoRA Rank limit Check", rank_ok, f"Rank: {rank} (max 32)")
    
    target_modules = config.get("target_modules", [])
    expected_modules = {"in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"}
    modules_matched = expected_modules.issubset(set(target_modules))
    print_result("Target Modules Check", modules_matched, f"Found: {target_modules}")
    
    # 3. Read weights and keys
    try:
        from safetensors import safe_open
    except ImportError:
        print("\033[93mWarning: safetensors is not installed. Skipping deep weight key validation.\033[0m")
        return rank_ok and modules_matched
        
    keys = []
    try:
        with safe_open(weights_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
    except Exception as e:
        print_result("Safetensors loading", False, f"Error: {e}")
        return False
        
    print(f"Total tensors in adapter: {len(keys)}")
    
    # 4. Check for unconverted key prefixes
    # HF model wrapper adds `base_model.model.model.` instead of `base_model.model.backbone.`
    hf_style_keys = [k for k in keys if "base_model.model.model." in k]
    prefix_ok = len(hf_style_keys) == 0
    print_result("Key prefix mapping Check", prefix_ok, 
                 f"Found {len(hf_style_keys)} unconverted keys containing 'base_model.model.model'" if not prefix_ok 
                 else "All keys properly mapped to 'base_model.model.backbone'")
                 
    # 5. Check for unfused experts keys (only check if experts are targeted)
    expert_keys = [k for k in keys if ".experts." in k]
    if expert_keys:
        has_fused_experts = any(".experts.w1." in k or ".experts.w2." in k for k in expert_keys)
        has_unfused_experts = any(re.search(r"\.experts\.\d+\.", k) for k in expert_keys)
        expert_ok = has_unfused_experts and not has_fused_experts
        print_result("Expert Unfusing Check", expert_ok, 
                     f"Fused experts detected: {has_fused_experts}, Unfused experts detected: {has_unfused_experts}")
    else:
        expert_ok = True
        print_result("Expert Unfusing Check", True, "No experts targeted (skipped)")
                 
    # 6. Tensor count validation (depends on whether MoE experts are adapted)
    has_experts = len(expert_keys) > 0
    threshold = 100 if (smoke_test or not has_experts) else 10000
    count_ok = len(keys) >= threshold
    print_result("Tensor count threshold", count_ok, f"Count: {len(keys)} (expected >={threshold})")
    
    # 7. Check shape constraints for every weight
    shape_errors = []
    with safe_open(weights_path, framework="pt", device="cpu") as f:
        # Group by base name
        tensors = {}
        for key in keys:
            if not key.endswith((".lora_A.weight", ".lora_B.weight")):
                continue
            base = re.sub(r"\.lora_[AB]\.weight$", "", key)
            tensors.setdefault(base, {})[key.split(".")[-2]] = f.get_tensor(key)
            
        for base, matrices in tensors.items():
            if "lora_A" not in matrices or "lora_B" not in matrices:
                shape_errors.append(f"{base}: missing lora_A or lora_B")
                continue
            A = matrices["lora_A"]
            B = matrices["lora_B"]
            # lora_A should be (r, in_dim), lora_B should be (out_dim, r)
            if A.shape[0] != rank:
                shape_errors.append(f"{base}.lora_A shape error: {A.shape} (row count must match rank {rank})")
            if B.shape[1] != rank:
                shape_errors.append(f"{base}.lora_B shape error: {B.shape} (col count must match rank {rank})")
                
    shapes_ok = len(shape_errors) == 0
    print_result("Tensor Shapes compatibility Check", shapes_ok, f"{len(shape_errors)} shape errors" if not shapes_ok else "All shapes align with rank")
    
    overall_passed = rank_ok and modules_matched and prefix_ok and expert_ok and count_ok and shapes_ok
    print(f"\nStatic validation result: {'PASSED' if overall_passed else 'FAILED'}")
    return overall_passed

def validate_vllm_load(adapter_dir: Path, base_model: str) -> bool:
    print(f"\n--- Running Runtime vLLM Load Validation ---")
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError:
        print_result("vLLM Load test", False, "vllm package not installed. Skipping dynamic load validation.")
        return False
        
    try:
        # Cache environmental settings
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        
        print(f"Initializing offline vLLM engine with base model: {base_model}...")
        llm = LLM(
            model=base_model,
            tensor_parallel_size=1,
            trust_remote_code=True,
            enable_lora=True,
            max_lora_rank=32,
            gpu_memory_utilization=0.35, # Minimize memory footprint for validation
            max_model_len=1024
        )
        
        # Define a test prompt
        sampling_params = SamplingParams(temperature=0.0, max_tokens=10)
        prompts = ["Test query: 1 + 1 = ?"]
        
        print(f"Applying LoRA adapter from: {adapter_dir.resolve()}...")
        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            lora_request=LoRARequest("validation_adapter", 1, str(adapter_dir))
        )
        
        generated_text = outputs[0].outputs[0].text
        print(f"Inference output: {repr(generated_text)}")
        print_result("vLLM Load and Inference Check", True)
        return True
    except Exception as e:
        print_result("vLLM Load and Inference Check", False, f"Failed to load: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=str, required=True, help="Path to lora adapter directory")
    parser.add_argument("--base-model", type=str, default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
    parser.add_argument("--run-vllm", action="store_true", help="Run active loading test via vLLM")
    parser.add_argument("--smoke-test", action="store_true", help="Bypass large count constraints for smoke testing")
    args = parser.parse_args()
    
    adapter_dir = Path(args.adapter_dir)
    static_ok = validate_adapter_static(adapter_dir, smoke_test=args.smoke_test)
    
    if args.run_vllm:
        if static_ok:
            validate_vllm_load(adapter_dir, args.base_model)
        else:
            print("\nSkipping vLLM dynamic validation because static checks failed.")
            sys.exit(1)
            
    if not static_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
