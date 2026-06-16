import os
import json
from transformers import AutoTokenizer
from pathlib import Path

def analyze(path, tokenizer):
    print(f"Analyzing {path}...")
    lengths = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            # Tokenize prompt and completion
            prompt_len = len(tokenizer.encode(d["prompt"]))
            completion_len = len(tokenizer.encode(d["completion"]))
            lengths.append(prompt_len + completion_len)
            
    total = len(lengths)
    if total == 0:
        print("Empty dataset.")
        return
        
    gt_8192 = sum(1 for l in lengths if l > 8192)
    print(f"Dataset: {path}")
    print(f"  Total examples: {total}")
    print(f"  Max sequence length: {max(lengths)}")
    print(f"  Mean sequence length: {sum(lengths) / total:.1f}")
    print(f"  Examples > 8192 tokens: {gt_8192} ({gt_8192 / total * 100:.2f}%)")
    print(f"  Examples > 4096 tokens: {sum(1 for l in lengths if l > 4096)}")
    print(f"  Examples > 2048 tokens: {sum(1 for l in lengths if l > 2048)}")

def main():
    # Load tokenizer from Hugging Face Hub
    tokenizer_path = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, use_fast=False)
    
    v3_path = "project/training/sft_dataset_v3.jsonl"
    if os.path.exists(v3_path):
        analyze(v3_path, tokenizer)
    else:
        print(f"{v3_path} does not exist.")
        
    v4_path = "project/training/sft_dataset_v4.jsonl"
    if os.path.exists(v4_path):
        analyze(v4_path, tokenizer)
    else:
        print(f"{v4_path} does not exist.")

if __name__ == "__main__":
    main()
