import json
from pathlib import Path

def clean_print(text):
    print(text.encode('ascii', errors='backslashreplace').decode('ascii'))

def main():
    v5_path = Path("project/training/sft_dataset_v5.jsonl")
    v6_path = Path("project/training/sft_dataset_v6.jsonl")
    
    with open(v5_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry["id"] == "real_01ef1e3e":
                    print("=== V5 COMPLETION ===")
                    clean_print(entry["completion"])
                    break
                    
    with open(v6_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry["id"] == "real_01ef1e3e":
                    print("\n=== V6 COMPLETION ===")
                    clean_print(entry["completion"])
                    break

if __name__ == "__main__":
    main()
