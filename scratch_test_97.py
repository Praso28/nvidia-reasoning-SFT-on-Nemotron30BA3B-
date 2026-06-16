import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver, is_concat

df = pd.read_csv("train.csv")
row = df.iloc[97]
prompt = row["prompt"]
gt = str(row["answer"]).strip()
parsed = parse_prompt(prompt)

print("ID:", row["id"])
print("Prompt:")
print(prompt)

examples = parsed["examples"]
question = parsed["question"]

examples_parsed = []
for ex in examples:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

q = str(question)
query = (q[0], q[1], q[2], q[3], q[4])

print("\nExamples:")
for ex in examples_parsed:
    print(ex)
print("Query:", query)

# Solve with CryptarithmSolver
res = CryptarithmSolver().solve(prompt)
print("\nSolver Prediction:", res["answer"])
print("GT:", gt)
print("Metadata:", res["metadata"])
