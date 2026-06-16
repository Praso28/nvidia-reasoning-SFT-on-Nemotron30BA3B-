import json
import os
from pathlib import Path
import torch
from safetensors.torch import save_file

def main():
    mock_dir = Path("mock_adapter")
    mock_dir.mkdir(parents=True, exist_ok=True)
    
    # Define adapter_config.json
    config = {
        "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "r": 32,
        "lora_alpha": 64,
        "target_modules": [
            "gate_proj",
            "x_proj",
            "experts.w1",
            "experts.w2",
            "q_proj"
        ],
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM"
    }
    
    with open(mock_dir / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2)
        
    tensors = {}
    
    # Generate mock weights for 24 layers to exceed the 10,000 tensor count threshold
    for layer in range(24):
        tensors.update({
            f"base_model.model.model.layers.{layer}.mlp.experts.w1.lora_A.weight": torch.randn(1, 32, 256),
            f"base_model.model.model.layers.{layer}.mlp.experts.w1.lora_B.weight": torch.randn(128, 512, 32),
            
            f"base_model.model.model.layers.{layer}.mlp.experts.w2.lora_A.weight": torch.randn(128, 32, 512),
            f"base_model.model.model.layers.{layer}.mlp.experts.w2.lora_B.weight": torch.randn(1, 256, 32),
            
            f"base_model.model.model.layers.{layer}.mixer.gate_proj.lora_A.weight": torch.randn(32, 256),
            f"base_model.model.model.layers.{layer}.mixer.gate_proj.lora_B.weight": torch.randn(512, 32),
            
            f"base_model.model.model.layers.{layer}.mixer.x_proj.lora_A.weight": torch.randn(32, 256),
            f"base_model.model.model.layers.{layer}.mixer.x_proj.lora_B.weight": torch.randn(512, 32),
            
            f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_A.weight": torch.randn(32, 256),
            f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_B.weight": torch.randn(256, 32)
        })
    
    save_file(tensors, mock_dir / "adapter_model.safetensors")
    print(f"Mock adapter files for 24 layers successfully generated in {mock_dir}")

if __name__ == "__main__":
    main()
