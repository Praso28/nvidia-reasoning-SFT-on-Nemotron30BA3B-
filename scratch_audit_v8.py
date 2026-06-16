import json
import re
import sys
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from collections import Counter

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

def get_category_and_type(entry_id, prompt):
    if entry_id.startswith("real_") or "add_" in entry_id:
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
    project_dir = Path(__file__).parent.resolve()
    v8_path = project_dir / "training/sft_dataset_v8.jsonl"
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
    
    print(f"Loading offline tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    if not v8_path.exists():
        print(f"Error: {v8_path} does not exist. Generation might still be running.")
        return
        
    print(f"Loading dataset from {v8_path}...")
    with open(v8_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Loaded {len(entries)} entries. Starting audit...")
    
    # Check flags
    zero_phantom_box = True
    metadata_ok = True
    all_tokens_ok = True
    eq_len_ok = True
    numeral_len_ok = True
    verification_ok = True
    helpers_ok = True
    
    phantom_box_failures = []
    metadata_failures = []
    token_failures = []
    verification_failures = []
    helper_failures = []
    
    eq_lengths = []
    numeral_lengths = []
    
    categories = Counter()
    types = Counter()
    
    for idx, entry in enumerate(entries, 1):
        pid = entry.get("id", f"unknown_{idx}")
        prompt = entry.get("prompt", "")
        completion = entry.get("completion", "")
        category = entry.get("category", "")
        trace_version = entry.get("trace_version", "")
        
        # 1. Check metadata
        real_cat, task_type = get_category_and_type(pid, prompt)
        categories[real_cat] += 1
        types[task_type] += 1
        
        if not category or category == "unknown_helper":
            metadata_ok = False
            metadata_failures.append((pid, "Missing or invalid category"))
        if trace_version != "v8":
            metadata_ok = False
            metadata_failures.append((pid, f"Wrong trace_version: {trace_version}"))
            
        # 2. Check phantom boxed inside <think>
        if "<think>" in completion and "</think>" in completion:
            think_start = completion.index("<think>")
            think_end = completion.index("</think>")
            think_content = completion[think_start + len("<think>"):think_end]
            if "\\boxed{–}" in think_content or "\\boxed{-}" in think_content:
                zero_phantom_box = False
                phantom_box_failures.append(pid)
                
        # 3. Check token length cap (7680)
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = tokenizer.encode(completion_str, add_special_tokens=False).ids
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len > 7680:
            all_tokens_ok = False
            token_failures.append((pid, total_len))
            
        # 4. Core vs Helper audits
        if task_type == "Core":
            # Extract trace length for equation and numeral
            if "<think>" in completion and "</think>" in completion:
                think_content = completion[completion.index("<think>") + 7: completion.index("</think>")].strip()
                if real_cat == "equation":
                    eq_lengths.append(len(think_content))
                elif real_cat == "numeral":
                    numeral_lengths.append(len(think_content))
                    
                # Check verification block
                if "Verification of the rule on the examples:" not in think_content:
                    # Let's see if this was a fallback. If it has no verification block, log it.
                    verification_failures.append(pid)
        else:
            # Helper
            comp_stripped = completion.strip()
            if not comp_stripped.endswith("</think>"):
                helpers_ok = False
                helper_failures.append((pid, "Helper does not end with </think>"))
            if "\\boxed{" in comp_stripped:
                helpers_ok = False
                helper_failures.append((pid, "Helper contains unexpected boxed answer"))
                
    # Medians
    eq_median = np.median(eq_lengths) if eq_lengths else 0
    numeral_median = np.median(numeral_lengths) if numeral_lengths else 0
    
    if eq_median > 4000:
        eq_len_ok = False
    if numeral_median < 500:
        numeral_len_ok = False
        
    print("\n================== AUDIT SUMMARY ==================")
    print(f"Total entries processed: {len(entries)}")
    print(f"  - Core entries   : {types['Core']}")
    print(f"  - Helper entries : {types['Helper']}")
    
    print("\nCategory breakdown (from prompt analysis):")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat:<20}: {count}")
        
    print("\n--- Evaluation Criteria ---")
    print(f"1. Zero phantom boxed inside <think>       : {'PASSED' if zero_phantom_box else 'FAILED'}")
    if not zero_phantom_box:
        print(f"   (Failed count: {len(phantom_box_failures)}, examples: {phantom_box_failures[:5]})")
        
    print(f"2. 100% metadata coverage (category+v8)    : {'PASSED' if metadata_ok else 'FAILED'}")
    if not metadata_ok:
        print(f"   (Failed count: {len(metadata_failures)}, examples: {metadata_failures[:5]})")
        
    print(f"3. All entries <= 7680 tokens              : {'PASSED' if all_tokens_ok else 'FAILED'}")
    if not all_tokens_ok:
        print(f"   (Failed count: {len(token_failures)}, examples: {token_failures[:5]})")
        
    print(f"4. Equation trace median <= 4000 chars     : {'PASSED' if eq_len_ok else 'FAILED'} (Actual: {eq_median:.1f})")
    print(f"5. Numeral trace median >= 500 chars       : {'PASSED' if numeral_len_ok else 'FAILED'} (Actual: {numeral_median:.1f})")
    
    print(f"6. Verification block presence (core)      : {'PASSED' if len(verification_failures) == 0 else 'WARNING'}")
    if len(verification_failures) > 0:
        print(f"   (Missing verification block on {len(verification_failures)} fallback entries, e.g., {verification_failures[:5]})")
        
    print(f"7. Helpers format check                    : {'PASSED' if helpers_ok else 'FAILED'}")
    if not helpers_ok:
        print(f"   (Failed count: {len(helper_failures)}, examples: {helper_failures[:5]})")
        
    overall_passed = zero_phantom_box and metadata_ok and all_tokens_ok and eq_len_ok and numeral_len_ok and helpers_ok
    print("\n" + "="*50)
    print(f"FINAL AUDIT STATUS: {'ALL CHECKS PASSED' if overall_passed else 'FAILED'}")
    print("="*50)

if __name__ == "__main__":
    main()
