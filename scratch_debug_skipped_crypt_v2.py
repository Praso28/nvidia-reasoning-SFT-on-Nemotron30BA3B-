import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.training.prepare_dataset_v2 import compare_answers, extract_boxed_answer

def main():
    df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_df = df[df["category"] == "cryptarithm"]
    
    details_df = pd.read_csv("reports/solver_benchmark_details.csv")
    # Cast details_df["id"] to string and pad to 8 chars
    details_df["id_str"] = details_df["id"].astype(str).str.zfill(8)
    correct_ids = set(details_df[details_df["is_correct"] == True]["id_str"])
    
    ok_count = 0
    none_count = 0
    mismatch_count = 0
    skipped_reasons = []
    
    for _, row in crypt_df.iterrows():
        pid = str(row["id"]).zfill(8)
        if pid not in correct_ids:
            continue
            
        prompt = row["prompt"]
        gt_ans = str(row["answer"]).strip()
        
        trace = generate_crypt_trace(prompt, gt_ans=gt_ans)
        if trace is None:
            none_count += 1
            skipped_reasons.append((pid, gt_ans, "Trace is None"))
        else:
            ok_count += 1
                
        total_processed = ok_count + none_count + mismatch_count
        print(f"Processed: {total_processed} | ID: {pid} | Status: {'OK' if trace is not None else 'None'}", flush=True)
            
        if total_processed >= 25:
            break
            
    print(f"Total correct analyzed: {len(correct_ids)}")
    print(f"OK: {ok_count}, None: {none_count}, Mismatch: {mismatch_count}")
    print(f"Total skipped/mismatch cases: {len(skipped_reasons)}")
    for pid, gt, reason in skipped_reasons[:20]:
        print(f"ID: {pid} | GT: {gt} | Reason: {reason}")

if __name__ == '__main__':
    main()
