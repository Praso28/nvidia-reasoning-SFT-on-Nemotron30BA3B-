import json
from pathlib import Path
from collections import Counter
import sys

def main():
    # Paths
    v3_path = Path("training/sft_dataset_v3.jsonl")
    v4_path = Path("training/sft_dataset_v4.jsonl")
    
    if not v3_path.exists():
        v3_path = Path("project/training/sft_dataset_v3.jsonl")
    if not v4_path.exists():
        v4_path = Path("project/training/sft_dataset_v4.jsonl")
    v5_path = v4_path.parent / "sft_dataset_v5.jsonl"
        
    print(f"Loading V3 completions from {v3_path}...")
    v3_completions = {}
    v3_categories = {}
    with open(v3_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                pid = entry["id"]  # e.g., 'real_00457d26'
                v3_completions[pid] = entry["completion"]
                v3_categories[pid] = entry["category"]
                
    print(f"Loaded {len(v3_completions)} V3 completions.")
    
    print(f"Loading V4 dataset and merging into V5...")
    v5_entries = []
    replacement_counts = Counter()
    
    with open(v4_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                pid = entry["id"]
                if pid in v3_completions:
                    cat = v3_categories[pid]
                    # Replace with correct reasoning trace from V3
                    entry["completion"] = v3_completions[pid]
                    replacement_counts[cat] += 1
                v5_entries.append(entry)
                
    print(f"Replacement Stats by Category:")
    for cat, count in sorted(replacement_counts.items()):
        print(f"  - {cat}: {count} replacements")
        
    print(f"Writing {len(v5_entries)} merged entries to {v5_path}...")
    with open(v5_path, "w", encoding="utf-8") as f:
        for entry in v5_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print(f"Success! Generated: {v5_path.resolve()}")

if __name__ == "__main__":
    main()
