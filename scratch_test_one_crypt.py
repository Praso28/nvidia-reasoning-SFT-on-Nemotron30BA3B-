import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

df = pd.read_csv("train.csv")
row = df[df["id"] == "2d3547af"].iloc[0]
prompt = row["prompt"]
gt = str(row["answer"]).strip()

print(f"ID: {row['id']}")
print(f"Prompt:\n{prompt}")
print(f"GT: {gt}")

parsed = parse_prompt(prompt)
print("Parsed category:", parsed["category"])
print("Question:", parsed["question"])
print("Examples:")
for ex in parsed["examples"]:
    print(f"  inp={repr(ex['input_value'])} -> out={repr(ex['output_value'])}")

from src.solvers.cryptarithm_solver import CryptarithmSolver, is_concat
examples_parsed = []
for ex in parsed["examples"]:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    # Wait, what is the length of inp?
    print(f"inp: {repr(inp)}, len={len(inp)}")
    if len(inp) != 5:
        print("SKIPPED: len != 5")
        continue
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

print("Total examples parsed:", len(examples_parsed))

from src.traces.crypt_trace_v2 import TracingSolver
arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
print("Arith examples count:", len(arith_examples))

q = str(parsed["question"])
query = (q[0], q[1], q[2], q[3], q[4]) if len(q) == 5 else None
print("Query:", query)

if query:
    solver = TracingSolver(arith_examples, query, unique=True, gt_ans=gt)
    ans, info = solver.solve()
    print("Unique solve ans:", ans)
    print("Calls:", solver.calls)
    if ans is None:
        solver_non_unique = TracingSolver(arith_examples, query, unique=False, gt_ans=gt)
        ans2, info2 = solver_non_unique.solve()
        print("Non-unique solve ans:", ans2)
        print("Calls:", solver_non_unique.calls)
else:
    print("Query has invalid length")
