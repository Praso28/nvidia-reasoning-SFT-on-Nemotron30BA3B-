"""Compare project and reference bit solvers on train.csv."""
import sys
sys.path.append("f:/D_backup/Work/Nemotron/nemotron")

import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.bit_solver import BitSolver
from reasoners.bit_manipulation import reasoning_bit_manipulation
from reasoning import extract_answer, compare_answer
from reasoners.store_types import Problem, Example

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")

project_solver = BitSolver()

diff_count = 0
match_count = 0
for idx, row in df.iterrows():
    prompt = row["prompt"]
    parsed = parse_prompt(prompt)
    if parsed["category"] != "bit_manipulation":
        continue
        
    gt = str(row["answer"]).strip()
    pid = row["id"]
    
    # 1. Project solver
    res_proj = project_solver.solve(prompt)
    pred_proj = res_proj["answer"]
    correct_proj = pred_proj == gt
    
    # 2. Reference solver
    examples = [Example(ex["input_value"], ex["output_value"]) for ex in parsed["examples"]]
    prob = Problem(id=pid, category="bit_manipulation", examples=examples, question=parsed["question"], answer=gt)
    
    reasoning_text = reasoning_bit_manipulation(prob)
    if reasoning_text is not None:
        pred_ref = extract_answer(reasoning_text)
        correct_ref = compare_answer(gt, pred_ref)
    else:
        pred_ref = ""
        correct_ref = False
        
    match_count += 1
    if correct_ref != correct_proj:
        diff_count += 1
        if diff_count <= 10:
            print(f"Diff #{diff_count}: ID={pid}")
            print(f"  GT: {gt}")
            print(f"  Project prediction: {pred_proj} (Correct: {correct_proj})")
            print(f"  Reference prediction: {pred_ref} (Correct: {correct_ref})")
            print(f"  Project rules: {res_proj.get('metadata', {}).get('rules')}")
            # If reference succeeded but project failed, let's see why
            if correct_ref and not correct_proj:
                print("  --> Reference succeeded, Project failed.")
            print("-" * 40)

print(f"Total processed: {match_count}")
print(f"Total differences in correctness: {diff_count}")
