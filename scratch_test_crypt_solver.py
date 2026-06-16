import pandas as pd
import sys
sys.path.append("f:/D_backup/Work/Nemotron/nemotron")

from src.parsers.prompt_parser import parse_prompt
from investigators.cryptarithm_deduce import solve_problem

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")

correct = 0
wrong = 0
failed = 0
total = 0

for idx, row in df.iterrows():
    prompt = row["prompt"]
    parsed = parse_prompt(prompt)
    if parsed["category"] != "cryptarithm":
        continue
        
    gt = str(row["answer"]).strip()
    pid = row["id"]
    
    # Run the solver
    data = {
        "examples": parsed["examples"],
        "question": parsed["question"],
        "answer": gt
    }
    
    try:
        predicted, info = solve_problem(data)
    except Exception as e:
        predicted = None
        
    total += 1
    if predicted is None:
        failed += 1
    elif predicted == gt:
        correct += 1
    else:
        wrong += 1

print(f"Total processed: {total}")
print(f"Correct: {correct} ({100*correct/total:.2f}%)")
print(f"Wrong: {wrong}")
print(f"Failed: {failed}")
