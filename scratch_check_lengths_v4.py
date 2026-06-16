import os
import json
from tokenizers import Tokenizer
from pathlib import Path

def analyze(path):
    print(f"Analyzing {path}...")
    tokenizer_path = Path("nemotron/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    lengths = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            prompt_len = len(tokenizer.encode(d["prompt"]).ids)
            completion_len = len(tokenizer.encode(d["completion"]).ids)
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
    analyze("project/training/sft_dataset_v3.jsonl")
    v4_path = "project/training/sft_dataset_v4.jsonl"
    if os.path.exists(v4_path):
        analyze(v4_path)
    else:
        print("sft_dataset_v4.jsonl does not exist.")

if __name__ == "__main__":
    main()
