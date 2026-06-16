import json
from pathlib import Path
from collections import Counter

def main():
    project_dir = Path(__file__).parent.resolve()
    v9_path = project_dir / "training/sft_dataset_v9.jsonl"
    
    with open(v9_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Total entries: {len(entries)}")
    
    # Let's count how many cryptarithm entries contain backtracking assumptions
    backtrack_count = 0
    cryptarithm_total = 0
    fallback_count = 0
    
    for e in entries:
        if e.get("category") == "cryptarithm":
            cryptarithm_total += 1
            comp = e.get("completion", "")
            if "Assumption 1" in comp or "Let's backtrack" in comp:
                backtrack_count += 1
            if "Verification of the rule on the examples:" not in comp and "<think>" in comp:
                fallback_count += 1
                
    print(f"Cryptarithm total: {cryptarithm_total}")
    print(f"Cryptarithm with backtracking assumptions: {backtrack_count}")
    print(f"Cryptarithm using fallbacks (no verification block): {fallback_count}")

if __name__ == "__main__":
    main()
