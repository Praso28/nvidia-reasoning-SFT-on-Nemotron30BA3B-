import json

count = 0
with open("project/training/sft_dataset_v9.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("category") == "cryptarithm":
            print(f"=== ENTRY ID: {obj.get('id')} ===")
            print("PROMPT:")
            print(obj["prompt"])
            print("COMPLETION:")
            print(obj["completion"][:800])
            print("=" * 60)
            count += 1
            if count >= 2:
                break
