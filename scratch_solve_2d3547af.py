import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import is_concat

df = pd.read_csv("../train.csv")
row = df[df["id"] == "2d3547af"].iloc[0]
prompt = row["prompt"]
parsed = parse_prompt(prompt)

examples = parsed["examples"]
question = parsed["question"]

examples_parsed = []
for ex in examples:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

q = str(question)
query = (q[0], q[1], q[2], q[3], q[4])

print("Parsed Examples:")
for ex in examples_parsed:
    print(ex)
print("Query:", query)

# Let's count unique symbols
all_syms = set()
for ex in examples_parsed:
    s0, s1, _, s3, s4, rsyms = ex
    all_syms.update([s0, s1, s3, s4])
    all_syms.update(rsyms)
all_syms.update([query[0], query[1], query[3], query[4]])
print("Unique symbols (excluding operators):", sorted(list(all_syms)))
print("Count:", len(all_syms))
