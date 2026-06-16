import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("train.csv")
row = df[df["id"] == "2d3547af"].iloc[0]
prompt = row["prompt"]
parsed = parse_prompt(prompt)
print(f"ID 2d3547af Prompt:")

print(prompt)
print("\nParsed examples:")
for ex in parsed["examples"]:
    print(ex)
print(f"Parsed question: {parsed['question']}")
