import pandas as pd
import sys
import re
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.training.prepare_dataset_v2 import compare_answers, extract_boxed_answer

def main():
    df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_df = df[df["category"] == "cryptarithm"]
    
    details_df = pd.read_csv("reports/solver_benchmark_details.csv")
    correct_ids = set(details_df[details_df["is_correct"] == True]["id"])
    
    skipped_reasons = []
    
    count = 0
    for _, row in crypt_df.iterrows():
        pid = row["id"]
        if pid not in correct_ids:
            continue
            
        prompt = row["prompt"]
        gt_ans = str(row["answer"]).strip()
        
        trace = generate_crypt_trace(prompt)
        if trace is None:
            skipped_reasons.append((pid, gt_ans, "Trace is None"))
            continue
            
        trace_ans = extract_boxed_answer(trace)
        if trace_ans is None:
            skipped_reasons.append((pid, gt_ans, "No boxed answer found"))
            continue
            
        if not compare_answers(gt_ans, trace_ans):
            skipped_reasons.append((pid, gt_ans, f"Mismatch: gt='{gt_ans}' vs trace='{trace_ans}'"))
            
    print(f"Total correct cryptarithm examples analyzed: {len(correct_ids)}")
    print(f"Total skipped cases: {len(skipped_reasons)}")
    
    # Print the first 20 reasons
    for i, (pid, gt, reason) in enumerate(skipped_reasons[:20]):
        print(f"ID: {pid} | GT: {gt} | Reason: {reason}")

if __name__ == '__main__':
    main()
