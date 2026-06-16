import sys
from transformers import AutoConfig, AutoModelForCausalLM
import torch

def main():
    model_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print("Loading config...")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    print("Model type:", getattr(config, "model_type", None))
    print("Architectures:", getattr(config, "architectures", None))
    
    print("\nInstantiating model on meta device...")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    print("\nModel structure (top 4 levels):")
    for name, module in model.named_modules():
        parts = name.split('.')
        if len(parts) <= 4:
            print(f"  {name:<40} | {type(module).__name__}")

if __name__ == "__main__":
    main()
