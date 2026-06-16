import pandas as pd
from collections import Counter
from src.parsers.prompt_parser import parse_prompt
from tqdm import tqdm

print("Loading dataset...")
df = pd.read_csv("train.csv")
print(f"Total rows: {len(df)}")

cats = []
for p in tqdm(df["prompt"]):
    cats.append(parse_prompt(p)["category"])

counts = Counter(cats)
print("\nCategory counts:")
for cat, count in counts.items():
    print(f"  {cat}: {count}")
