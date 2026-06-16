import json
import re
import sys
import os
import time
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from tokenizers import Tokenizer

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

def compare_answers(gt: str, pred: str) -> bool:
    gt_clean = str(gt).strip().lower()
    pred_clean = str(pred).strip().lower()
    if gt_clean == pred_clean:
        return True
    if re.fullmatch(r"[01]+", gt_clean):
        return gt_clean == pred_clean
    try:
        gt_val = float(gt_clean)
        pred_val = float(pred_clean)
        if gt_val == 0:
            return abs(pred_val) < 1e-6
        return abs(gt_val - pred_val) / abs(gt_val) < 1e-3
    except ValueError:
        return gt_clean == pred_clean

def extract_boxed_answer(trace: str) -> str:
    idx = trace.rfind(r"\boxed{")
    if idx == -1:
        return None
    end_idx = trace.rfind("}", idx)
    if end_idx == -1:
        return None
    return trace[idx + len(r"\boxed{"):end_idx].strip()

def main():
    script_dir = Path(__file__).parent.resolve()
    v6_path = script_dir / "training/sft_dataset_v6.jsonl"
    v7_path = script_dir / "training/sft_dataset_v7.jsonl"
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")

    print(f"Loading offline tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # 1. Load train.csv and identify all cryptarithm IDs
    print("Loading train.csv to identify cryptarithm IDs...")
    df = pd.read_csv(script_dir.parent / "train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_ids = set(df[df["category"] == "cryptarithm"]["id"])
    print(f"Found {len(crypt_ids)} cryptarithms in train.csv.")

    # 2. Load v6 dataset
    print(f"Loading SFT dataset from {v6_path}...")
    with open(v6_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(entries)} entries. Filtering by token length <= 7682...")

    t0 = time.time()
    v7_entries = []
    skipped_count = 0
    cryptarithms_count = 0
    others_count = 0

    for entry in tqdm(entries, desc="Processing"):
        pid = entry["id"]
        is_crypt = False
        
        if pid.startswith("real_"):
            real_id = pid[5:]
            if real_id in crypt_ids:
                is_crypt = True

        if is_crypt:
            cryptarithms_count += 1
        else:
            others_count += 1

        # Tokenize and compute sequence length
        # Simulate chat template tokenization
        prompt_str = f"<|im_start|>user\n{entry['prompt']}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        
        completion = entry["completion"]
        if completion.startswith("<think>\n"):
            completion = completion[len("<think>\n"):]
        elif completion.startswith("<think>"):
            completion = completion[len("<think>"):]
        if not completion.endswith("<|im_end|>"):
            completion += "<|im_end|>"
            
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        comp_ids = tokenizer.encode(completion, add_special_tokens=False).ids
        
        total_len = len(prompt_ids) + len(comp_ids)
        
        if total_len <= 7682:
            v7_entries.append(entry)
        else:
            skipped_count += 1
            print(f"Skipping ID {pid} due to length: {total_len} tokens")

    print(f"\nProcessing Summary (Time: {time.time() - t0:.1f}s):")
    print("-" * 60)
    print(f"Total entries loaded: {len(entries)}")
    print(f"Cryptarithms in v6:   {cryptarithms_count}")
    print(f"Others in v6:         {others_count}")
    print(f"Entries skipped (>7682 tokens): {skipped_count}")
    print(f"V7 entries remaining: {len(v7_entries)}")
    print("-" * 60)

    print(f"Writing {len(v7_entries)} entries to {v7_path}...")
    v7_path.parent.mkdir(parents=True, exist_ok=True)
    with open(v7_path, "w", encoding="utf-8") as f:
        for entry in v7_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("Successfully generated SFT dataset v7!")

if __name__ == "__main__":
    main()
