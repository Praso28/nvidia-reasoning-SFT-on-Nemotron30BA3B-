import json
from pathlib import Path
from collections import Counter

def check_dataset(path):
    print(f"\nChecking: {path}")
    if not path.exists():
        print("File does not exist.")
        return
    
    count = 0
    categories = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
                try:
                    entry = json.loads(line)
                    cat = entry.get("category", "unknown")
                    categories[cat] += 1
                except Exception as e:
                    pass
    print(f"Total entries: {count}")
    print("Categories:")
    for cat, c in categories.items():
        print(f"  - {cat}: {c}")

check_dataset(Path("project/training/sft_dataset_v5.jsonl"))
check_dataset(Path("project/training/sft_dataset_v6.jsonl"))
