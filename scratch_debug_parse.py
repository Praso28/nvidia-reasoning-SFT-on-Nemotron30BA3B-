import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("train.csv")
row = df[df["id"] == "2d3547af"].iloc[0]
prompt = row["prompt"]
print("Prompt:")
print(repr(prompt))

parsed = parse_prompt(prompt)
print("\nParsed:")
import pprint
pprint.pprint(parsed)

print("\nInput lengths:")
for ex in parsed["examples"]:
    inp = ex["input_value"]
    print(f"  inp={repr(inp)} (len={len(inp)})")
