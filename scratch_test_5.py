import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver
import sys

print("Loading CSV...", flush=True)
df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
print("CSV Loaded.", flush=True)

solver = CryptarithmSolver()

crypt_rows = []
for idx, row in df.iterrows():
    prompt = row["prompt"]
    parsed = parse_prompt(prompt)
    if parsed["category"] == "cryptarithm":
        crypt_rows.append((idx, row))

print(f"Total cryptarithm rows: {len(crypt_rows)}", flush=True)

for i in range(5):
    idx, row = crypt_rows[i]
    prompt = row["prompt"]
    gt = str(row["answer"]).strip()
    print(f"[{i}] Solving index {idx}...", flush=True)
    res = solver.solve(prompt)
    print(f"[{i}] Done index {idx}. Answer: {res['answer']}", flush=True)
