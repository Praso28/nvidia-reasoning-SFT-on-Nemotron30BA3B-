import json
import re
import sys
import os
import random
import time
from pathlib import Path
from multiprocessing import Pool
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.traces.gravity_trace import generate_gravity_trace
from src.traces.unit_conversion_trace import generate_unit_conversion_trace
from src.traces.numeral_trace import generate_numeral_trace
from src.traces.cipher_trace import generate_cipher_trace
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.traces.equation_trace import generate_equation_trace
from src.traces.bit_trace import generate_bit_trace

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

# Global variables in workers
_tokenizer = None

def init_worker(tokenizer_path_str):
    global _tokenizer
    from tokenizers import Tokenizer
    _tokenizer = Tokenizer.from_file(tokenizer_path_str)

def clean_v7_completion(completion: str, ans: str) -> str:
    """Removes \boxed{–} phantom inside <think> blocks for fallback completions."""
    if "<think>" in completion and "</think>" in completion:
        think_start = completion.index("<think>")
        think_end = completion.index("</think>")
        think_content = completion[think_start + len("<think>"):think_end]
        
        phantom1 = "I will now return the answer in \\boxed{}\n"
        phantom2 = "I will now return the answer in \\boxed{}"
        think_content = think_content.replace(phantom1, "").replace(phantom2, "")
        
        # Replace: The answer in \boxed{–} is \boxed{ans} -> Therefore the answer is ans.
        pattern = rf"The answer in \\boxed{{–}} is \\boxed{{{re.escape(ans)}}}"
        think_content = re.sub(pattern, lambda m: f"Therefore the answer is {ans}.", think_content)
        
        # General backup pattern
        think_content = re.sub(r"The answer in \\boxed\{–\} is \\boxed\{[^\}]+\}", lambda m: f"Therefore the answer is {ans}.", think_content)
        
        # Clean any consecutive empty lines
        think_content = re.sub(r"\n\s*\n\s*\n", "\n\n", think_content)
        
        return completion[:think_start + len("<think>")] + think_content + completion[think_end:]
    return completion

def extract_boxed_answer(trace: str) -> str:
    idx = trace.rfind(r"\boxed{")
    if idx == -1:
        return None
    end_idx = trace.rfind("}", idx)
    if end_idx == -1:
        return None
    return trace[idx + len(r"\boxed{"):end_idx].strip()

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

def process_entry(args):
    entry, cat, task_type = args
    pid = entry["id"]
    prompt = entry["prompt"]
    completion_v7 = entry["completion"]
    
    if task_type != "Core":
        entry_helper = dict(entry)
        entry_helper["category"] = cat
        entry_helper["trace_version"] = "v8"
        return entry_helper, "helper"
        
    gt_ans = entry.get("ground_truth")
    if gt_ans is None:
        gt_ans = extract_boxed_answer(completion_v7)
    if gt_ans is None:
        entry_cleaned = dict(entry)
        entry_cleaned["completion"] = clean_v7_completion(completion_v7, "")
        entry_cleaned["category"] = cat
        entry_cleaned["trace_version"] = "v8"
        return entry_cleaned, "fallback"
        
    gt_ans = str(gt_ans).strip()
    
    # Clean prompt to run through generators
    clean_prompt = prompt
    suffix1 = "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
    suffix2 = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    if prompt.endswith(suffix1):
        clean_prompt = prompt[:-len(suffix1)]
    elif prompt.endswith(suffix2):
        clean_prompt = prompt[:-len(suffix2)]
        
    trace = None
    try:
        if cat == "gravity":
            trace = generate_gravity_trace(clean_prompt)
        elif cat == "unit_conversion":
            trace = generate_unit_conversion_trace(clean_prompt)
        elif cat == "numeral":
            trace = generate_numeral_trace(clean_prompt)
        elif cat == "cipher":
            trace = generate_cipher_trace(clean_prompt)
        elif cat == "cryptarithm":
            trace = generate_crypt_trace(clean_prompt, gt_ans=gt_ans)
        elif cat == "equation":
            trace = generate_equation_trace(clean_prompt)
        elif cat == "bit_manipulation":
            trace = generate_bit_trace(clean_prompt)
    except Exception:
        trace = None
        
    use_fallback = True
    if trace is not None:
        completion_v8 = f"<think>\n{trace}\n</think>\n\\boxed{{{gt_ans}}}"
        
        # Check token length
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion_v8
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = _tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = _tokenizer.encode(completion_str, add_special_tokens=False).ids
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len <= 7680:
            entry_v8 = dict(entry)
            entry_v8["completion"] = completion_v8
            entry_v8["category"] = cat
            entry_v8["ground_truth"] = gt_ans
            entry_v8["trace_version"] = "v8"
            return entry_v8, "regenerated"
            
    if use_fallback:
        # Fallback to cleaned v7 completion
        completion_cleaned = clean_v7_completion(completion_v7, gt_ans)
        
        # Verify token length of cleaned v7 completion
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion_cleaned
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = _tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = _tokenizer.encode(completion_str, add_special_tokens=False).ids
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len <= 7680:
            entry_v8 = dict(entry)
            entry_v8["completion"] = completion_cleaned
            entry_v8["category"] = cat
            entry_v8["ground_truth"] = gt_ans
            entry_v8["trace_version"] = "v8"
            return entry_v8, "fallback"
        else:
            return None, "skipped"

def main():
    project_dir = Path(__file__).parent.resolve()
    v7_path = project_dir / "training/sft_dataset_v7.jsonl"
    v8_path = project_dir / "training/sft_dataset_v8.jsonl"
    synthetic_additions_path = project_dir / "training/synthetic_v8_additions.jsonl"
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
    train_csv_path = Path("f:/D_backup/Work/Nemotron/train.csv")
    
    print(f"Loading train.csv from {train_csv_path}...")
    df = pd.read_csv(train_csv_path)
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    
    print(f"Loading SFT dataset from {v7_path}...")
    with open(v7_path, "r", encoding="utf-8") as f:
        v7_entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Loaded {len(v7_entries)} entries. Preparing inputs...")
    
    # Prepare inputs for pool
    pool_inputs = []
    for entry in v7_entries:
        pid = entry["id"]
        prompt = entry["prompt"]
        cat, task_type = get_category_and_type(pid, prompt)
        pool_inputs.append((entry, cat, task_type))
        
    print("Starting process pool for parallel generation...")
    t0 = time.time()
    
    v8_entries = []
    skipped_count = 0
    regenerated_count = 0
    fallback_count = 0
    helper_count = 0
    
    # Use CPU count minus 1 (or all of them)
    num_workers = os.cpu_count() or 4
    print(f"Using {num_workers} parallel workers.")
    
    with Pool(processes=num_workers, initializer=init_worker, initargs=(str(tokenizer_path),)) as pool:
        # Use imap or map to process in parallel
        results = pool.map(process_entry, pool_inputs)
        
    for res, res_type in results:
        if res_type == "helper":
            v8_entries.append(res)
            helper_count += 1
        elif res_type == "regenerated":
            v8_entries.append(res)
            regenerated_count += 1
        elif res_type == "fallback":
            v8_entries.append(res)
            fallback_count += 1
        elif res_type == "skipped":
            skipped_count += 1
            
    print(f"\nRegeneration Summary (Time: {time.time() - t0:.1f}s):")
    print(f"  - Core regenerated: {regenerated_count}")
    print(f"  - Core fallbacks  : {fallback_count}")
    print(f"  - Core skipped    : {skipped_count}")
    print(f"  - Helpers kept    : {helper_count}")
    
    # Load synthetic additions
    if synthetic_additions_path.exists():
        print(f"Loading synthetic additions from {synthetic_additions_path}...")
        with open(synthetic_additions_path, "r", encoding="utf-8") as f:
            syn_additions = [json.loads(line) for line in f if line.strip()]
        print(f"Loaded {len(syn_additions)} synthetic additions.")
        
        # Tag and add
        for entry in syn_additions:
            entry["trace_version"] = "v8"
            v8_entries.append(entry)
            
    # Shuffle all entries with seed 42
    print("Shuffling final dataset (seed 42)...")
    random.seed(42)
    random.shuffle(v8_entries)
    
    print(f"Writing {len(v8_entries)} entries to {v8_path}...")
    v8_path.parent.mkdir(parents=True, exist_ok=True)
    with open(v8_path, "w", encoding="utf-8") as f:
        for entry in v8_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print("V8 dataset generation complete!")

if __name__ == "__main__":
    main()
