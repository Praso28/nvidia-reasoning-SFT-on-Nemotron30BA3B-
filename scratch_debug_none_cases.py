import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import pandas as pd
from collections import Counter
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import is_concat, Solver
from src.traces.crypt_trace_v2 import TracingSolver

def diagnose_prompt(prompt, gt_ans):
    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]
    if not examples or not question:
        return "Missing examples/question"
        
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
        
    q = str(question)
    if len(q) != 5:
        return "Invalid question len"
    query = (q[0], q[1], q[2], q[3], q[4])
    if gt_ans is not None:
        examples_parsed.append((query[0], query[1], query[2], query[3], query[4], tuple(gt_ans)))
        
    # Count frequency of each symbol across all examples and query
    symbol_counts = Counter()
    for ex in examples_parsed:
        s0, s1, _, s3, s4, rsyms = ex
        for s in [s0, s1, s3, s4] + list(rsyms):
            symbol_counts[s] += 1
    for s in [query[0], query[1], query[3], query[4]]:
        symbol_counts[s] += 1
        
    num_unique_symbols = len(symbol_counts)
    
    # Concat check
    concat_ops = set()
    nonconcat_ops = set()
    for ex in examples_parsed:
        if is_concat(ex):
            concat_ops.add(ex[2])
        else:
            nonconcat_ops.add(ex[2])
    q_op = query[2]
    if (not nonconcat_ops) or (q_op in concat_ops and q_op not in nonconcat_ops):
        return f"Concat path (unique symbols: {num_unique_symbols})"
        
    arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
    
    # Try unique=True
    solver = TracingSolver(arith_examples, query, unique=True, gt_ans=gt_ans)
    ans, info = solver.solve()
    if ans is not None and info:
        return f"Succeeded with unique=True (unique symbols: {num_unique_symbols}, backtracking calls: {solver.calls})"
        
    # Try unique=False
    solver2 = TracingSolver(arith_examples, query, unique=False, gt_ans=gt_ans)
    ans2, info2 = solver2.solve()
    if ans2 is not None and info2:
        return f"Succeeded with unique=False (unique symbols: {num_unique_symbols}, backtracking calls: {solver2.calls})"
        
    return f"Failed both unique/non-unique (unique symbols: {num_unique_symbols}, backtracking calls unique/non-unique: {solver.calls}/{solver2.calls})"

def main():
    df = pd.read_csv("f:/D_backup\Work/Nemotron/train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_df = df[df["category"] == "cryptarithm"]
    
    details_df = pd.read_csv("reports/solver_benchmark_details.csv")
    details_df["id_str"] = details_df["id"].astype(str).str.zfill(8)
    correct_ids = set(details_df[details_df["is_correct"] == True]["id_str"])
    
    count = 0
    for _, row in crypt_df.iterrows():
        pid = str(row["id"]).zfill(8)
        if pid not in correct_ids:
            continue
            
        prompt = row["prompt"]
        gt_ans = str(row["answer"]).strip()
        
        print(f"Processing {pid}...", flush=True)
        diag = diagnose_prompt(prompt, gt_ans)
        print(f"ID: {pid} | Ans: {gt_ans} | {diag}", flush=True)
        
        count += 1
        if count >= 30:
            break

if __name__ == '__main__':
    main()
