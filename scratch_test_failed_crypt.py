import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.training.prepare_dataset_v2 import compare_answers, extract_boxed_answer

df = pd.read_csv("../train.csv")
details = pd.read_csv("reports/solver_benchmark_details.csv")

# We want to test on some failed cryptarithms:
failed_ids = ["012cab1f", "2d3547af", "035c4c40", "0454705a", "053b4c86"]

print("Testing trace generation on previously failed cases:")
for pid in failed_ids:
    row = df[df["id"] == pid].iloc[0]
    prompt = row["prompt"]
    gt_ans = str(row["answer"]).strip()
    
    trace = generate_crypt_trace(prompt, gt_ans=gt_ans)
    if trace is None:
        print(f"ID={pid} | GT={gt_ans} | RESULT: Trace is None (FAILED)")
    else:
        trace_ans = extract_boxed_answer(trace)
        if compare_answers(gt_ans, trace_ans):
            print(f"ID={pid} | GT={gt_ans} | RESULT: Trace generated and correct (SUCCESS)")
        else:
            print(f"ID={pid} | GT={gt_ans} | RESULT: Trace generated but incorrect trace_ans='{trace_ans}' (FAILED)")
