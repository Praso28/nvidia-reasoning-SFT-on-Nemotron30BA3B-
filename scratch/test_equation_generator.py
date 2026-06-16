import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.traces.equation_trace import generate_equation_trace

count = 0
with open("project/training/sft_dataset_v9.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("category") == "equation":
            print(f"=== ENTRY ID: {obj.get('id')} ===")
            print("PROMPT:")
            print(obj["prompt"])
            print("RUNNING GENERATOR...")
            trace = generate_equation_trace(obj["prompt"])
            if trace:
                print("GENERATED TRACE:")
                print(trace[:800])
            else:
                print("Trace generation FAILED (returned None)")
            print("=" * 60)
            count += 1
            if count >= 2:
                break
