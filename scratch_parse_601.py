import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("train.csv")
row = df.iloc[601]
prompt = row["prompt"]
parsed = parse_prompt(prompt)
print(f"Index 601 Prompt Category: {parsed.get('category')}")
print("Examples:")
for ex in parsed.get("examples", []):
    print(f"  {ex}")
print(f"Question: {parsed.get('question')}")
