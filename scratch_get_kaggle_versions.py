import os
import sys
import shutil
import glob
import json
import torch

def get_env_details():
    print("=== ENVIRONMENT DIAGNOSTICS ===")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_ok}")
    if cuda_ok:
        print(f"  Device Name:   {torch.cuda.get_device_name(0)}")
        print(f"  Capability:    {torch.cuda.get_device_capability(0)}")
        print(f"  BF16 Support:  {torch.cuda.is_bf16_supported()}")
        print(f"  CUDA Version:  {torch.version.cuda}")
        print(f"  Arch List:     {torch.cuda.get_arch_list()}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM:          {mem_gb:.1f} GB")
        
    # Check disk space
    total, used, free = shutil.disk_usage("/")
    print(f"Disk: {total/1e9:.0f} GB total, {free/1e9:.0f} GB free")

    # Critical packages check
    packages = [
        "transformers",
        "peft",
        "safetensors",
        "accelerate",
        "triton",
        "vllm",
        "mamba_ssm",
        "causal_conv1d",
        "numpy",
        "pandas",
        "jinja2"
    ]
    
    print("\n=== PACKAGE VERSIONS ===")
    for pkg in packages:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed (no __version__)")
            path = getattr(mod, "__file__", "builtin/unknown")
            print(f"  [OK] {pkg:<15} == {ver:<10}  ({path})")
        except ImportError:
            print(f"  [MISSING] {pkg:<15}")

    # Check CUDA execution details
    print("\n=== SYSTEM PATHS & BINARIES ===")
    for binary in ["nvcc", "ptxas"]:
        path = shutil.which(binary)
        if path:
            print(f"  {binary}: {path}")
            try:
                if binary == "nvcc":
                    out = torch.utils.cpp_extension.subprocess.check_output(["nvcc", "--version"], text=True)
                    print("    " + out.split("\n")[-2])
            except Exception as e:
                print(f"    Failed to run {binary}: {e}")
        else:
            print(f"  {binary}: NOT FOUND in PATH")

if __name__ == "__main__":
    get_env_details()
