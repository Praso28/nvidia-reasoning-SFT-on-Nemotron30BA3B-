import json
from collections import Counter

lengths = Counter()

with open("project/training/sft_dataset_v9.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("category") == "cryptarithm":
            # Let's inspect the examples input lengths
            # Parse prompt
            from src.parsers.prompt_parser import parse_prompt
            parsed = parse_prompt(obj["prompt"])
            for ex in parsed["examples"]:
                inp = str(ex["input_value"])
                lengths[len(inp)] += 1

print("INPUT LENGTHS IN DATASET V9:")
for length, count in sorted(lengths.items()):
    print(f"Length {length}: {count} occurrences")
