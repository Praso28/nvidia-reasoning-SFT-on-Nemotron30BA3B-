import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
prompt = df[df["id"]=="2d3547af"]["prompt"].values[0]
p = parse_prompt(prompt)
q = p["question"]
print("Raw question:", repr(q))
print("Chars:", [ord(c) for c in q])
