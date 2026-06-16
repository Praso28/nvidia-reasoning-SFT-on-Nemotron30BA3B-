import json
import sys
import os
import random
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.generation import generate_crypt
from src.generation import generate_equation
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.traces.equation_trace import generate_equation_trace

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

def main():
    project_dir = Path(__file__).parent.resolve()
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
    output_path = project_dir / "training/synthetic_v8_additions.jsonl"
    
    print(f"Loading offline tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    # Target counts
    N_CRYPT = 500
    N_EQ = 250
    
    crypt_entries = []
    eq_entries = []
    
    # Set seeds
    random.seed(42)
    
    print(f"Generating {N_CRYPT} synthetic cryptarithm entries...")
    pbar = tqdm(total=N_CRYPT, desc="Cryptarithms")
    idx = 0
    attempts = 0
    while len(crypt_entries) < N_CRYPT:
        attempts += 1
        # Difficulty 2 or 3
        difficulty = random.choice([2, 3])
        sample = generate_crypt.generate_one(difficulty=difficulty, seed=attempts * 100)
        
        prompt = sample["prompt"]
        ans = sample["answer"]
        
        try:
            trace = generate_crypt_trace(prompt, gt_ans=ans)
        except Exception:
            trace = None
            
        if trace is None:
            continue
            
        # Format completion
        completion = f"<think>\n{trace}\n</think>\n\\boxed{{{ans}}}"
        
        # Measure token length
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = tokenizer.encode(completion_str, add_special_tokens=False).ids
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len <= 7680:
            crypt_entries.append({
                "id": f"aug_crypt_add_{idx:04d}",
                "prompt": prompt,
                "completion": completion,
                "category": "cryptarithm",
                "ground_truth": ans
            })
            idx += 1
            pbar.update(1)
            
    pbar.close()
    
    print(f"Generating {N_EQ} synthetic equation entries...")
    pbar = tqdm(total=N_EQ, desc="Equations")
    idx = 0
    attempts = 0
    while len(eq_entries) < N_EQ:
        attempts += 1
        difficulty = random.choice([2, 3])
        sample = generate_equation.generate_one(difficulty=difficulty, seed=attempts * 100)
        
        prompt = sample["prompt"]
        ans = sample["answer"]
        
        try:
            trace = generate_equation_trace(prompt)
        except Exception:
            trace = None
            
        if trace is None:
            continue
            
        # Format completion
        completion = f"<think>\n{trace}\n</think>\n\\boxed{{{ans}}}"
        
        # Measure token length
        prompt_str = f"<|im_start|>user\n{prompt}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion_str = completion
        if not completion_str.endswith("<|im_end|>"):
            completion_str += "<|im_end|>"
            
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = tokenizer.encode(completion_str, add_special_tokens=False).ids
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len <= 7680:
            eq_entries.append({
                "id": f"aug_eq_add_{idx:04d}",
                "prompt": prompt,
                "completion": completion,
                "category": "equation",
                "ground_truth": ans
            })
            idx += 1
            pbar.update(1)
            
    pbar.close()
    
    print(f"Writing {len(crypt_entries) + len(eq_entries)} entries to {output_path}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in crypt_entries + eq_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print("Synthetic generation complete!")

if __name__ == "__main__":
    main()
