import json
import re
from pathlib import Path

def main():
    project_dir = Path(__file__).parent.resolve()
    v9_path = project_dir / "training/sft_dataset_v9.jsonl"
    
    with open(v9_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    mismatch_ids = ["real_2bca5e57", "aug_crypt_add_0186", "aug_crypt_add_0196", "aug_crypt_add_0233"]
    for e in entries:
        if e.get("id") in mismatch_ids:
            print(f"ID: {e.get('id')}")
            print(f"GT: {repr(e.get('ground_truth'))}")
            print(f"Completion: {repr(e.get('completion'))}")
            print("-" * 50)

if __name__ == "__main__":
    main()
