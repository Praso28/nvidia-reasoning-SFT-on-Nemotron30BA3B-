import json
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import is_concat

count = 0
with open("project/training/sft_dataset_v9.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("category") == "cryptarithm":
            parsed = parse_prompt(obj["prompt"])
            examples_parsed = []
            for ex in parsed["examples"]:
                inp = str(ex["input_value"])
                out = str(ex["output_value"])
                if len(inp) == 5:
                    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
            
            # Check if non-concat exists
            nonconcat = False
            for ex in examples_parsed:
                if not is_concat(ex):
                    nonconcat = True
            
            if nonconcat:
                print(f"=== ENTRY ID: {obj.get('id')} ===")
                print("PROMPT:")
                print(obj["prompt"])
                print("COMPLETION:")
                print(obj["completion"])
                print("=" * 60)
                count += 1
                if count >= 2:
                    break
