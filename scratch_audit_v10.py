import json
import re
import sys
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from collections import Counter, defaultdict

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

def extract_boxed_answer(text: str) -> str | None:
    clean = text.strip()
    if clean.endswith('<|im_end|>'):
        clean = clean[: -len('<|im_end|>')].strip()

    idx = clean.rfind(r"\boxed{")
    if idx == -1:
        return None

    content = clean[idx + len(r"\boxed{"):]
    if not content.endswith('}'):
        return None

    return content[:-1].strip()

def safe_print(text: str):
    try:
        print(text)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or 'utf-8'
        print(text.encode(enc, errors='replace').decode(enc))

def main():
    project_dir = Path(__file__).parent.resolve()
    v10_path = project_dir / "training/sft_dataset_v10.jsonl"
    v9_path = project_dir / "training/sft_dataset_v9.jsonl"
    
    print("Loading tokenizer via HuggingFace AutoTokenizer...")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("unsloth/Nemotron-3-Nano-30B-A3B", trust_remote_code=True)
        print("Tokenizer loaded successfully.")
        use_exact = True
    except Exception as e:
        print(f"[WARN] Failed to load HuggingFace tokenizer ({e}). Using char-based token estimator (char_count / 3.5).")
        class ApproxTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [0] * (int(len(text) / 3.5) + 1)
        tokenizer = ApproxTokenizer()
        use_exact = False
    
    if not v10_path.exists():
        print(f"Error: {v10_path} does not exist.")
        return
        
    print(f"Loading v10 dataset from {v10_path}...")
    with open(v10_path, "r", encoding="utf-8") as f:
        v10_entries = [json.loads(line) for line in f if line.strip()]
        
    v10_by_id = {e["id"]: e for e in v10_entries}
    
    print(f"Loaded {len(v10_entries)} entries from v10.")
    
    v9_by_id = {}
    if v9_path.exists():
        print(f"Loading v9 dataset from {v9_path} to compare...")
        with open(v9_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    v9_by_id[e["id"]] = e
        print(f"Loaded {len(v9_by_id)} entries from v9.")
    else:
        print("[WARN] v9 dataset not found, cannot compare completions directly.")


    # Auditing variables
    categories = Counter()
    types = Counter()
    
    zero_phantom_box = True
    metadata_ok = True
    all_tokens_ok = True
    helpers_ok = True
    answers_match_gt = True
    
    phantom_box_failures = []
    metadata_failures = []
    token_failures = []
    helper_failures = []
    gt_mismatches = []
    missing_think = []
    missing_boxed = []
    mangled_boxed = []
    
    trace_lengths_by_cat = defaultdict(list)
    comp_tokens_by_cat = defaultdict(list)
    total_tokens_by_cat = defaultdict(list)
    
    regenerated_count = 0
    kept_count = 0
    
    for idx, entry in enumerate(v10_entries, 1):
        pid = entry.get("id", f"unknown_{idx}")
        prompt = entry.get("prompt", "")
        completion = entry.get("completion", "")
        category = entry.get("category", "")
        trace_version = entry.get("trace_version", "")
        gt = str(entry.get("ground_truth", "")).strip()
        
        real_cat, task_type = get_category_and_type(pid, prompt)
        categories[real_cat] += 1
        types[task_type] += 1
        
        # Check if actually regenerated
        was_regenerated = False
        if pid in v9_by_id:
            v9_comp = v9_by_id[pid]["completion"]
            if v9_comp != completion:
                was_regenerated = True
                regenerated_count += 1
            else:
                kept_count += 1
        else:
            if trace_version == "v10":
                was_regenerated = True
                regenerated_count += 1
            else:
                kept_count += 1
                
        # 1. Metadata check
        if not category or category == "unknown_helper":
            metadata_ok = False
            metadata_failures.append((pid, "Missing or invalid category"))
        if was_regenerated and trace_version != "v10":
            metadata_ok = False
            metadata_failures.append((pid, f"Regenerated entry has wrong trace_version: {trace_version}"))
            
        # 2. Think block check
        has_think = "<think>" in completion and "</think>" in completion
        if task_type == "Core" and not has_think:
            missing_think.append(pid)
            
        # 3. Phantom boxed check
        if has_think:
            think_start = completion.index("<think>")
            think_end = completion.index("</think>")
            think_content = completion[think_start + len("<think>"):think_end]
            if "\\boxed{–}" in think_content or "\\boxed{-}" in think_content:
                zero_phantom_box = False
                phantom_box_failures.append(pid)
                
        # 4. Answers extraction and verification
        pred_ans = extract_boxed_answer(completion)
        if task_type == "Core":
            if pred_ans is None:
                # check if boxed is completely missing or mangled
                if "\\boxed{" not in completion:
                    missing_boxed.append(pid)
                else:
                    mangled_boxed.append(pid)
            else:
                if gt and pred_ans.lower() != gt.lower():
                    answers_match_gt = False
                    gt_mismatches.append((pid, gt, pred_ans))
                    
        # 5. Token length check
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        comp_ids = tokenizer.encode(completion_str, add_special_tokens=False)
        total_len = len(prompt_ids) + len(comp_ids)
        comp_len = len(comp_ids)
        
        comp_tokens_by_cat[real_cat].append(comp_len)
        total_tokens_by_cat[real_cat].append(total_len)
        
        if total_len > 7682:
            all_tokens_ok = False
            token_failures.append((pid, "total_tokens", total_len))
        elif comp_len > 7680:
            all_tokens_ok = False
            token_failures.append((pid, "comp_tokens", comp_len))
            
        # 6. Helper specific checks
        if task_type == "Helper":
            comp_stripped = completion.strip()
            if not comp_stripped.endswith("</think>"):
                helpers_ok = False
                helper_failures.append((pid, "Helper does not end with </think>"))
            if "\\boxed{" in comp_stripped:
                helpers_ok = False
                helper_failures.append((pid, "Helper contains unexpected boxed answer"))
                
        # Record trace length (char count of think block)
        if has_think:
            think_content = completion[completion.index("<think>") + 7: completion.index("</think>")].strip()
            trace_lengths_by_cat[real_cat].append(len(think_content))
            
    print("\n================== AUDIT SUMMARY ==================")
    print(f"Total entries processed: {len(v10_entries)}")
    print(f"  - Core entries   : {types['Core']}")
    print(f"  - Helper entries : {types['Helper']}")
    print(f"  - Regenerated (v10): {regenerated_count}")
    print(f"  - Kept from v9     : {kept_count}")
    
    print("\nCategory breakdown (from prompt analysis):")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat:<20}: {count}")
        
    print("\n--- Evaluation Criteria ---")
    print(f"1. Zero phantom boxed inside <think>       : {'PASSED' if zero_phantom_box else 'FAILED'}")
    if not zero_phantom_box:
        print(f"   (Failed count: {len(phantom_box_failures)}, examples: {phantom_box_failures[:5]})")
        
    print(f"2. 100% metadata coverage (category)       : {'PASSED' if metadata_ok else 'FAILED'}")
    if not metadata_ok:
        print(f"   (Failed count: {len(metadata_failures)}, examples: {metadata_failures[:5]})")
        
    print(f"3. All entries within token limits         : {'PASSED' if all_tokens_ok else 'FAILED'}")
    if not all_tokens_ok:
        print(f"   (Failed count: {len(token_failures)}, examples: {token_failures[:5]})")
        
    print(f"4. Core answers match Ground Truth         : {'PASSED' if not gt_mismatches else 'FAILED'}")
    if gt_mismatches:
        print(f"   (Failed count: {len(gt_mismatches)}, examples: {gt_mismatches[:5]})")
        
    print(f"5. Core entries missing <think>            : {'PASSED' if not missing_think else 'FAILED'}")
    if missing_think:
        print(f"   (Failed count: {len(missing_think)}, examples: {missing_think[:5]})")
        
    print(f"6. Core entries missing or mangled boxed   : {'PASSED' if not (missing_boxed or mangled_boxed) else 'FAILED'}")
    if missing_boxed:
        print(f"   (Missing boxed count: {len(missing_boxed)}, examples: {missing_boxed[:5]})")
    if mangled_boxed:
        print(f"   (Mangled boxed count: {len(mangled_boxed)}, examples: {mangled_boxed[:5]})")
        
    print(f"7. Helpers format check                    : {'PASSED' if helpers_ok else 'FAILED'}")
    if not helpers_ok:
        print(f"   (Failed count: {len(helper_failures)}, examples: {helper_failures[:5]})")
        
    # Analyze trace char lengths and token stats per category
    print("\nTrace and Token Length Statistics per Category:")
    print(f"{'Category':<20} | {'Count':<6} | {'Think Chars Median':<18} | {'Comp Tokens P90':<15} | {'Max Comp Tokens':<15}")
    print("-" * 85)
    for cat in sorted(categories.keys()):
        ch_lens = trace_lengths_by_cat.get(cat, [])
        comp_toks = comp_tokens_by_cat.get(cat, [])
        median_ch = np.median(ch_lens) if ch_lens else 0
        p90_tok = np.percentile(comp_toks, 90) if comp_toks else 0
        max_tok = max(comp_toks) if comp_toks else 0
        print(f"{cat:<20} | {len(comp_toks):<6} | {median_ch:<18.1f} | {p90_tok:<15.1f} | {max_tok:<15}")

    overall_passed = zero_phantom_box and metadata_ok and all_tokens_ok and not gt_mismatches and not missing_think and not (missing_boxed or mangled_boxed) and helpers_ok
    print("\n" + "="*50)
    print(f"FINAL AUDIT STATUS: {'ALL CHECKS PASSED' if overall_passed else 'FAILED'}")
    print("="*50)

    # Let's inspect some regenerated vs original completions for cryptarithms and equations
    print("\n--- SAMPLE REGENERATED EXAMPLES (v9 vs v10) ---")
    printed = 0
    for pid, entry in v10_by_id.items():
        if pid in v9_by_id:
            v9_comp = v9_by_id[pid]["completion"]
            v10_comp = entry["completion"]
            if v9_comp != v10_comp and entry.get("category") in ("cryptarithm", "equation"):
                safe_print(f"\nID: {pid} (Category: {entry.get('category')})")
                safe_print("Prompt:")
                safe_print(entry["prompt"])
                safe_print("-" * 40)
                safe_print("v9 Completion (Start/End excerpt):")
                v9_lines = v9_comp.split("\n")
                if len(v9_lines) > 20:
                    safe_print("\n".join(v9_lines[:10]))
                    safe_print("...")
                    safe_print("\n".join(v9_lines[-10:]))
                else:
                    safe_print(v9_comp)
                safe_print("-" * 40)
                safe_print("v10 Completion (Start/End excerpt):")
                v10_lines = v10_comp.split("\n")
                if len(v10_lines) > 20:
                    safe_print("\n".join(v10_lines[:10]))
                    safe_print("...")
                    safe_print("\n".join(v10_lines[-10:]))
                else:
                    safe_print(v10_comp)
                safe_print("=" * 60)
                printed += 1
                if printed >= 4:
                    break

if __name__ == "__main__":
    main()
