import json
import sys
from pathlib import Path
from collections import Counter

# Reconfigure stdout to use UTF-8 to prevent encoding crashes on Windows
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

# Add project root to sys.path so we can import parse_prompt
sys.path.append(str(Path(__file__).resolve().parent))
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

def audit_dataset():
    dataset_path = Path("training/sft_dataset_v4.jsonl")
    if not dataset_path.exists():
        dataset_path = Path("project/training/sft_dataset_v4.jsonl")
    
    if not dataset_path.exists():
        print(f"Error: {dataset_path} does not exist.")
        return
        
    print(f"=== Auditing SFT Dataset: {dataset_path.resolve()} ===")
    
    total_examples = 0
    malformed_count = 0
    empty_prompt_count = 0
    empty_completion_count = 0
    
    # Track core vs helper issues
    core_missing_end_think = 0
    core_missing_boxed = 0
    core_unclosed_boxed = 0
    
    helper_missing_end_think = 0
    helper_has_boxed = 0
    
    categories = Counter()
    seen_prompts = set()
    duplicate_count = 0
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            try:
                entry = json.loads(line)
            except Exception as e:
                print(f"Line {idx}: Malformed JSON - {e}")
                malformed_count += 1
                continue
                
            total_examples += 1
            
            prompt = entry.get("prompt", "")
            completion = entry.get("completion", "")
            entry_id = entry.get("id", "")
            
            # Identify category dynamically
            cat, task_type = get_category_and_type(entry_id, prompt)
            categories[cat] += 1
            
            # 1. Check for duplicates
            if prompt in seen_prompts:
                duplicate_count += 1
            else:
                seen_prompts.add(prompt)
                
            # 2. Check for empty inputs/outputs
            if not prompt or not prompt.strip():
                print(f"Line {idx} [ID: {entry_id}]: Empty prompt for category {cat}")
                empty_prompt_count += 1
            if not completion or not completion.strip():
                print(f"Line {idx} [ID: {entry_id}]: Empty completion for category {cat}")
                empty_completion_count += 1
                continue
                
            # 3. Format audit by category type
            is_core = (task_type == "Core")
            
            if is_core:
                # Core task format should end with </think>\n\boxed{answer}
                if "</think>" not in completion:
                    core_missing_end_think += 1
                    if core_missing_end_think <= 10:
                        print(f"Line {idx} [Core - {cat}]: Missing '</think>' tag")
                
                if "\\boxed{" not in completion:
                    core_missing_boxed += 1
                    if core_missing_boxed <= 10:
                        print(f"Line {idx} [Core - {cat}]: Missing '\\boxed{{}}' answer")
                elif not completion.strip().endswith("}"):
                    core_unclosed_boxed += 1
                    if core_unclosed_boxed <= 10:
                        print(f"Line {idx} [Core - {cat}]: Boxed answer not at the very end: {repr(completion[-30:])}")
            else:
                # Helper task (augmentations) should end with </think> and have no \boxed{}
                if not completion.strip().endswith("</think>"):
                    helper_missing_end_think += 1
                    if helper_missing_end_think <= 10:
                        print(f"Line {idx} [Helper - {cat}]: Does not end with '</think>'")
                
                if "\\boxed{" in completion:
                    helper_has_boxed += 1
                    if helper_has_boxed <= 10:
                        print(f"Line {idx} [Helper - {cat}]: Unexpected '\\boxed{{}}' found")

    print("\n" + "="*50)
    print("                AUDIT SUMMARY")
    print("="*50)
    print(f"Total parsed examples     : {total_examples}")
    print(f"Unique prompts            : {len(seen_prompts)}")
    print(f"Duplicate prompts         : {duplicate_count} ({duplicate_count/total_examples*100:.2f}%)")
    print(f"Malformed JSON lines      : {malformed_count}")
    print(f"Empty prompts             : {empty_prompt_count}")
    print(f"Empty completions         : {empty_completion_count}")
    
    print("\n--- Core Task Format Violations ---")
    print(f"Missing '</think>'        : {core_missing_end_think}")
    print(f"Missing '\\boxed{{}}'       : {core_missing_boxed}")
    print(f"Unclosed/Non-trailing boxed: {core_unclosed_boxed}")
    
    print("\n--- Helper Task Format Violations ---")
    print(f"Does not end with '</think>': {helper_missing_end_think}")
    print(f"Contains unexpected boxed  : {helper_has_boxed}")
    
    print("\nCategory Breakdown:")
    # Group categories by type
    CORE_CATEGORIES = {
        "bit_manipulation", "cipher", "cryptarithm", "equation", 
        "gravity", "numeral", "unit_conversion"
    }
    for cat, count in sorted(categories.items()):
        is_c = "Core" if cat in CORE_CATEGORIES else "Helper"
        print(f"  - {cat:<20} ({is_c:<6}): {count}")

if __name__ == "__main__":
    audit_dataset()
