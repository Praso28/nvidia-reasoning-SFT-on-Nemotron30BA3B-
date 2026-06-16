import json
import re
import sys
import os
import random
import time
from pathlib import Path
from multiprocessing import Pool

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.traces.equation_trace import generate_equation_trace

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

def init_worker(*args, **kwargs):
    pass

def extract_boxed_answer(trace: str) -> str:
    # First, try to match the special pattern for phantom empty boxes with } at the start
    match = re.search(r"is\s+\\boxed\{(.*?)\}\n</think>", trace, re.DOTALL)
    if match:
        val = match.group(1).strip()
        if val not in ("", "-", "–", "your answer", "your_answer"):
            return val
            
    idx = trace.rfind(r"\boxed{")
    if idx == -1:
        return None
    end_idx = trace.rfind("}", idx)
    if end_idx == -1:
        return None
    return trace[idx + len(r"\boxed{"):end_idx].strip()

def extract_trace_answer(trace: str) -> str:
    match = re.search(r"Therefore\s+the\s+answer\s+is\s+(.+?)\.?\s*$", trace, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip('.')
    match = re.search(r"Therefore,\s+the\s+final\s+result\s+is\s+(.+?)\.?\s*$", trace, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip('.')
    return None

def standardize_entry(completion: str, gt_ans: str) -> str:
    comp = completion.strip()
    if comp.endswith("<|im_end|>"):
        comp = comp[:-len("<|im_end|>")].strip()
        
    think_content = ""
    if "<think>" in comp:
        parts = comp.split("<think>", 1)
        rest = parts[1]
        if "</think>" in rest:
            think_parts = rest.split("</think>", 1)
            think_content = think_parts[0].strip()
        else:
            think_content = rest.strip()
    elif "</think>" in comp:
        parts = comp.split("</think>", 1)
        think_content = parts[0].strip()
    else:
        # Raw trace (no think tags): use the full content as-is.
        # Do NOT truncate at \boxed{ — that string may appear inside template
        # rule text (e.g. "RULE 3: Final answer in \boxed{}") and has nothing
        # to do with the final answer, which is stated as "Therefore the answer
        # is X." at the end of the trace.
        think_content = comp
            
    def repl_boxed(match):
        content = match.group(1).strip()
        if content in ("", "your answer", "your_answer"):
            return ""
        if content in ("–", "-"):
            return content
        return f"Therefore the answer is {content}."
        
    think_content = re.sub(r"\\boxed\{([^{}]+)\}", repl_boxed, think_content)
    
    # Remove consecutive duplicate "Therefore the answer is" sentences
    think_content = re.sub(r"(Therefore\s+the\s+answer\s+is\s+.+?\.?\s*)\1+", r"\1", think_content, flags=re.IGNORECASE)
    
    standardized = f"<think>\n{think_content}\n</think>\n\\boxed{{{gt_ans}}}"
    return standardized

def process_entry(entry):
    pid = entry["id"]
    prompt = entry["prompt"]
    completion_v9 = entry["completion"]
    category = entry.get("category", "unknown")
    
    is_core = pid.startswith("real_") or "add_" in pid
    is_math = category in ("cryptarithm", "equation")
    
    if not (is_core and is_math):
        if is_core:
            gt_ans = entry.get("ground_truth")
            if not gt_ans:
                gt_ans = extract_boxed_answer(completion_v9)
            if gt_ans:
                standardized_comp = standardize_entry(completion_v9, str(gt_ans).strip())
                if standardized_comp != completion_v9:
                    entry_v10 = dict(entry)
                    entry_v10["completion"] = standardized_comp
                    entry_v10["trace_version"] = "v10"
                    return entry_v10, "standardized"
        return entry, "kept"
        
    gt_ans = entry.get("ground_truth")
    if not gt_ans:
        gt_ans = extract_boxed_answer(completion_v9)
    if not gt_ans:
        raise ValueError(f"Core math entry {pid} has no extractable ground truth answer!")
        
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
        if category == "cryptarithm":
            trace = generate_crypt_trace(clean_prompt, gt_ans=gt_ans)
        elif category == "equation":
            trace = generate_equation_trace(clean_prompt, gt_ans=gt_ans)
    except Exception as e:
        raise ValueError(f"Trace generation failed for entry {pid}: {e}")
        
    if trace is None:
        raise ValueError(f"Trace generation returned None for entry {pid}!")
        
    if "Due to complex constraints" in trace or "Analyzing the cryptarithm structure" in trace:
        raise ValueError(f"Entry {pid} generated a fallback trace! We need 0% fallbacks.")
        
    # Verify concluded answer
    trace_ans = extract_trace_answer(trace)
    if trace_ans is None:
        raise ValueError(f"Could not extract concluded answer from trace for {pid}!")
    if trace_ans.lower() != gt_ans.lower():
        raise ValueError(f"Trace answer '{trace_ans}' does not match ground truth '{gt_ans}' for {pid}!")
        
    # Standardize the regenerated completion
    completion_v10 = standardize_entry(trace, gt_ans)
    
    # Token length verification using character approximation (char_count / 3.0)
    prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    completion_str = completion_v10
    if not completion_str.endswith("<|im_end|>"):
        completion_str += "<|im_end|>"
        
    approx_len = int((len(prompt_str) + len(completion_str)) / 3.0)
    
    if approx_len > 7680:
        raise ValueError(f"Entry {pid} approx length {approx_len} exceeds 7680 limit!")
        
    entry_v10 = dict(entry)
    entry_v10["completion"] = completion_v10
    entry_v10["ground_truth"] = gt_ans
    entry_v10["trace_version"] = "v10"
    return entry_v10, "regenerated"

def main():
    project_dir = Path(__file__).parent.resolve()
    v9_path = project_dir / "training/sft_dataset_v9.jsonl"
    v10_path = project_dir / "training/sft_dataset_v10.jsonl"
    print(f"Loading SFT dataset v9 from {v9_path}...")
    with open(v9_path, "r", encoding="utf-8") as f:
        v9_entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Loaded {len(v9_entries)} entries. Preparing parallel processing...")
    
    pool_inputs = v9_entries
    
    t0 = time.time()
    num_workers = os.cpu_count() or 4
    print(f"Using {num_workers} parallel workers.")
    
    v10_entries = []
    kept_count = 0
    regenerated_count = 0
    standardized_count = 0
    
    with Pool(processes=num_workers, initializer=init_worker) as pool:
        for i, (res, res_type) in enumerate(pool.imap(process_entry, pool_inputs)):
            v10_entries.append(res)
            if res_type == "kept":
                kept_count += 1
            elif res_type == "standardized":
                standardized_count += 1
                kept_count += 1
            elif res_type == "regenerated":
                regenerated_count += 1
                print(f"[{i+1}/{len(pool_inputs)}] Regenerated {res['id']} ({res['category']}). Total: {regenerated_count}")
            
            if (i + 1) % 500 == 0:
                print(f"Progress: {i+1}/{len(pool_inputs)} entries processed... Kept/Standardized: {kept_count} (Standardized: {standardized_count}), Regenerated: {regenerated_count}")
                
    print(f"\nRegeneration Summary (Time: {time.time() - t0:.1f}s):")
    print(f"  - Core regenerated  : {regenerated_count}")
    print(f"  - Kept/Standardized : {kept_count} (Standardized: {standardized_count})")
    print(f"  - Total entries     : {len(v10_entries)}")
    
    # Shuffle final dataset with seed 42 to match standard pipeline
    print("Shuffling final dataset (seed 42)...")
    random.seed(42)
    random.shuffle(v10_entries)
    
    print(f"Writing {len(v10_entries)} entries to {v10_path}...")
    v10_path.parent.mkdir(parents=True, exist_ok=True)
    with open(v10_path, "w", encoding="utf-8") as f:
        for entry in v10_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print("V10 dataset generation complete!")

if __name__ == "__main__":
    main()
