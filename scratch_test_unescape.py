import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")

def unescape_string(s: str) -> str:
    # First replace double backslashes with a special character
    s = s.replace("\\\\", "\x00")
    s = s.replace("\\'", "'")
    s = s.replace('\\"', '"')
    s = s.replace("\x00", "\\")
    return s

lengths = []
for idx, row in df.iterrows():
    p = parse_prompt(row["prompt"])
    if p["category"] == "cryptarithm":
        q = unescape_string(p["question"])
        lengths.append(len(q))
        if len(q) != 5:
            print(f"ID={row['id']}, raw={repr(p['question'])}, unescaped={repr(q)}, len={len(q)}")

print("Set of lengths:", set(lengths))
