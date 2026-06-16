import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver, Solver
import traceback

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
ids = ["2d3547af", "035c4c40", "0454705a"]

for pid in ids:
    print("\n" + "="*50)
    print(f"Debugging ID: {pid}")
    print("="*50)
    row = df[df["id"] == pid].iloc[0]
    prompt = row["prompt"]
    gt_ans = str(row["answer"]).strip()
    
    print(f"Ground Truth: {gt_ans}")
    parsed = parse_prompt(prompt)
    print(f"Parsed category: {parsed['category']}")
    print(f"Parsed examples: {parsed['examples']}")
    print(f"Parsed question: {parsed['question']}")
    
    # Run solving manually step-by-step
    solver = CryptarithmSolver()
    try:
        res = solver.solve(prompt, gt_ans=gt_ans)
        print("Solver response:")
        print(res)
    except Exception as e:
        print("Exception during solve:")
        traceback.print_exc()
