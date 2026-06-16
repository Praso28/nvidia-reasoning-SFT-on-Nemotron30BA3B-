import json
from pathlib import Path

def main():
    v5_path = Path("project/training/sft_dataset_v5.jsonl")
    v6_path = Path("project/training/sft_dataset_v6.jsonl")
    
    v5_lens = {}
    with open(v5_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                v5_lens[entry["id"]] = len(entry["completion"])
                
    diff_count = 0
    diffs = []
    with open(v6_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                pid = entry["id"]
                l5 = v5_lens.get(pid, 0)
                l6 = len(entry["completion"])
                if l5 != l6:
                    diff_count += 1
                    diffs.append((pid, l5, l6))
                    
    print(f"Total entries with different completion lengths: {diff_count}")
    print("Top 10 differences (ID, v5_len, v6_len):")
    for d in diffs[:10]:
        print(d)

if __name__ == "__main__":
    main()
