import time
import json
import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver

df = pd.read_csv("train.csv")
row = df.iloc[601]
prompt = row["prompt"]

print("Prompt:")
print(prompt)
print("\nRunning solver...")
start = time.time()
ans = CryptarithmSolver().solve(prompt)
elapsed = time.time() - start
print(f"Time: {elapsed:.3f}s, Answer: {ans.get('answer')}, Metadata: {ans.get('metadata')}")
