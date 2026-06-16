import json
from pathlib import Path

def main():
    v5_path = Path("project/training/sft_dataset_v5.jsonl")
    v6_path = Path("project/training/sft_dataset_v6.jsonl")
    
    # Load v6 and find a cryptarithm entry
    crypt_entry = None
    with open(v6_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry.get("category") == "cryptarithm":
                    crypt_entry = entry
                    break
                    
    if not crypt_entry:
        print("No cryptarithm found in v6.")
        return
        
    pid = crypt_entry["id"]
    print(f"Found cryptarithm ID: {pid}")
    
    # Find matching entry in v5
    v5_entry = None
    with open(v5_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry["id"] == pid:
                    v5_entry = entry
                    break
                    
    if not v5_entry:
        print("Entry not found in v5.")
        return
        
    print("\n--- V5 COMPLETION LENGTH:", len(v5_entry["completion"]))
    print("First 200 chars of V5:")
    print(v5_entry["completion"][:200])
    print("Last 200 chars of V5:")
    print(v5_entry["completion"][-200:])
    
    print("\n--- V6 COMPLETION LENGTH:", len(crypt_entry["completion"]))
    print("First 200 chars of V6:")
    print(crypt_entry["completion"][:200])
    print("Last 200 chars of V6:")
    print(crypt_entry["completion"][-200:])

if __name__ == "__main__":
    main()
