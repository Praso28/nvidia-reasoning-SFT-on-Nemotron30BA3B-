import json
import re
import sys
import os
import time
from pathlib import Path
from tqdm import tqdm
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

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
    v5_path = Path("training/sft_dataset_v5.jsonl")
    v6_path = Path("training/sft_dataset_v6.jsonl")

    # 1. Load train.csv and identify all cryptarithm IDs
    print("Loading train.csv to identify cryptarithm IDs...")
    df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_ids = set(df[df["category"] == "cryptarithm"]["id"])
    print(f"Found {len(crypt_ids)} cryptarithms in train.csv.")

    # 2. Load v5 dataset
    print(f"Loading SFT dataset from {v5_path}...")
    with open(v5_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(entries)} entries. Upgrading cryptarithm traces sequentially...")

    t0 = time.time()
    upgraded_entries = []
    stats = {"cryptarithm": 0, "others": 0}
    upgraded_counts = {"cryptarithm": 0, "others": 0}

    for entry in tqdm(entries, desc="Upgrading"):
        pid = entry["id"]
        if not pid.startswith("real_"):
            upgraded_entries.append(entry)
            stats["others"] += 1
            continue

        real_id = pid[5:]
        if real_id not in crypt_ids:
            upgraded_entries.append(entry)
            stats["others"] += 1
            continue

        # This is a real cryptarithm! Upgrade it!
        stats["cryptarithm"] += 1
        prompt = entry["prompt"]
        clean_prompt = prompt
        suffix1 = "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
        suffix2 = "\nPlease reason step by step, and put your final answer within \\boxed{}."
        if prompt.endswith(suffix1):
            clean_prompt = prompt[:-len(suffix1)]
        elif prompt.endswith(suffix2):
            clean_prompt = prompt[:-len(suffix2)]

        gt_ans = entry.get("ground_truth")
        if gt_ans is None:
            gt_ans = extract_boxed_answer(entry["completion"])
        if gt_ans is None:
            upgraded_entries.append(entry)
            continue
        gt_ans = str(gt_ans).strip()

        # Generate trace
        try:
            trace = generate_crypt_trace(clean_prompt, gt_ans=gt_ans)
        except Exception:
            trace = None

        if trace is None:
            upgraded_entries.append(entry)
            continue

        trace_ans = extract_boxed_answer(trace)
        if trace_ans is None:
            upgraded_entries.append(entry)
            continue

        if not compare_answers(gt_ans, trace_ans):
            upgraded_entries.append(entry)
            continue

        # Successfully solved! Update completion
        new_completion = f"<think>\n{trace}\n</think>\n\\boxed{{{gt_ans}}}"
        new_entry = dict(entry)
        new_entry["completion"] = new_completion
        new_entry["category"] = "cryptarithm"
        new_entry["ground_truth"] = gt_ans

        if entry["completion"] != new_completion:
            upgraded_counts["cryptarithm"] += 1
        upgraded_entries.append(new_entry)

    print(f"\nUpgrade Summary (Time: {time.time() - t0:.1f}s):")
    print("-" * 60)
    for cat in sorted(stats.keys()):
        upgraded = upgraded_counts.get(cat, 0)
        total = stats[cat]
        print(f"  - {cat:20s}: {upgraded:4d} upgraded / {total:4d} total")
    print("-" * 60)

    print(f"Writing {len(upgraded_entries)} entries to {v6_path}...")
    v6_path.parent.mkdir(parents=True, exist_ok=True)
    with open(v6_path, "w", encoding="utf-8") as f:
        for entry in upgraded_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("Successfully completed SFT dataset upgrade!")

if __name__ == "__main__":
    main()
