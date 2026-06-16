import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver

df = pd.read_csv("../train.csv")
solver = CryptarithmSolver()

for pid in ["035c4c40", "0454705a"]:
    row = df[df["id"] == pid].iloc[0]
    prompt = row["prompt"]
    gt = str(row["answer"]).strip()
    res = solver.solve(prompt, gt_ans=gt)
    print(f"ID={pid} | Answer={res.get('answer')} | Metadata={res.get('metadata')}")
