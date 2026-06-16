import time
import json
from src.solvers.cryptarithm_solver import CryptarithmSolver

with open("nemotron/problems/012cab1f.jsonl") as f:
    data = json.loads(f.readline())
    prompt = data["prompt"]

print("Prompt:")
print(prompt)

print("\nSolving...")
start = time.time()
ans = CryptarithmSolver().solve(prompt)
print(f"Time: {time.time() - start:.3f}s")
print("Answer:", ans)
