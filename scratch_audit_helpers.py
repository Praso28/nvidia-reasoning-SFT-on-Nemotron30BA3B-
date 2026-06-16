import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt

def get_category_and_type(entry_id, prompt):
    if entry_id.startswith("real_"):
        parsed = parse_prompt(prompt)
        return parsed["category"], "Core"
        
    # Helper task (augmentations)
    if "x: not matched anywhere" in prompt:
        return "matching", "Helper"
    elif "This is a sample input." in prompt:
        if "【" not in prompt:
            return "spelling", "Helper"
        
        # Check first line under sample input
        for line in prompt.split("\n"):
            if line.startswith("00 "):
                content = line[3:]
                if content.count("【") > 1:
                    return "concatenation", "Helper"
                elif content.startswith("【 "):
                    return "lstrip", "Helper"
                else:
                    return "splitting", "Helper"
                    
    return "unknown_helper", "Helper"

def main():
    v7_path = Path("training/sft_dataset_v7.jsonl")
    if not v7_path.exists():
        v7_path = Path("project/training/sft_dataset_v7.jsonl")
        
    print(f"Loading entries from {v7_path}...")
    with open(v7_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Loaded {len(entries)} entries. Auditing helpers...")
    
    kept_core = []
    kept_helpers = []
    discarded_helpers = []
    
    helper_stats = {}
    
    for entry in entries:
        pid = entry["id"]
        prompt = entry["prompt"]
        completion = entry["completion"].strip()
        
        cat, task_type = get_category_and_type(pid, prompt)
        
        if task_type == "Core":
            kept_core.append(entry)
        else:
            if cat not in helper_stats:
                helper_stats[cat] = {"kept": 0, "discarded_len": 0, "discarded_format": 0}
                
            # Quality checks
            is_valid = True
            discard_reason = None
            
            if len(completion) < 80:
                is_valid = False
                discard_reason = "len"
                helper_stats[cat]["discarded_len"] += 1
            elif not completion.endswith("</think>"):
                is_valid = False
                discard_reason = "format"
                helper_stats[cat]["discarded_format"] += 1
                
            if is_valid:
                kept_helpers.append(entry)
                helper_stats[cat]["kept"] += 1
            else:
                discarded_helpers.append((entry, discard_reason))
                
    print("\n--- Helper Audit Results ---")
    print(f"Total Core entries:    {len(kept_core)}")
    print(f"Total Helpers:         {len(kept_helpers) + len(discarded_helpers)}")
    print(f"  - Kept:              {len(kept_helpers)}")
    print(f"  - Discarded:         {len(discarded_helpers)}")
    
    print("\nBreakdown by Helper Category:")
    for cat, stats in sorted(helper_stats.items()):
        total = stats["kept"] + stats["discarded_len"] + stats["discarded_format"]
        print(f"  - {cat:<15}: Kept {stats['kept']:4d} / {total:4d} (Discarded: len={stats['discarded_len']}, format={stats['discarded_format']})")
        
    # Save clean helpers temporarily
    temp_output = Path("training/sft_dataset_v7_clean_helpers.jsonl")
    with open(temp_output, "w", encoding="utf-8") as f:
        for entry in kept_helpers:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\nClean helpers saved to {temp_output}")

if __name__ == "__main__":
    main()
