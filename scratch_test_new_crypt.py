import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver
import traceback

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
solver = CryptarithmSolver()

crypt_rows = []
for idx, row in df.iterrows():
    prompt = row["prompt"]
    parsed = parse_prompt(prompt)
    if parsed["category"] == "cryptarithm":
        crypt_rows.append((idx, row))

print(f"Total cryptarithm rows to evaluate: {len(crypt_rows)}")

correct = 0
failed = 0
errors = 0

for i, (idx, row) in enumerate(crypt_rows):
    prompt = row["prompt"]
    gt = str(row["answer"]).strip()
    
    try:
        res = solver.solve(prompt)
        pred = res["answer"]
        is_correct = (pred.lower() == gt.lower()) if pred else False
        if is_correct:
            correct += 1
        elif not pred:
            failed += 1
    except Exception as e:
        errors += 1
        print(f"\n--- ERROR at index {idx} (cryptarithm #{i}) ---")
        print(f"Prompt: {prompt[:200]}...")
        traceback.print_exc()
        # Don't stop, keep going to find all errors

print(f"\nEvaluation completed:")
print(f"Total: {len(crypt_rows)}")
print(f"Correct: {correct} ({correct/len(crypt_rows)*100:.2f}%)")
print(f"Failed (no answer): {failed}")
print(f"Errors (crashed): {errors}")
