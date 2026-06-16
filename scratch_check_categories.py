import json
from collections import Counter
from tokenizers import Tokenizer
from pathlib import Path

tokenizer_path = Path("../nemotron/tokenizer.json")
tokenizer = Tokenizer.from_file(str(tokenizer_path))

dataset_path = Path("kaggle_upload/sft_dataset_v3.jsonl")

total = Counter()
exc_7168 = Counter()
exc_6144 = Counter()

with open(dataset_path, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        d = json.loads(line)
        cat = d["category"]
        total[cat] += 1
        
        # Calculate tokens
        prompt_len = len(tokenizer.encode(d["prompt"]).ids)
        completion_len = len(tokenizer.encode(d["completion"]).ids)
        length = prompt_len + completion_len
        
        if length > 7168:
            exc_7168[cat] += 1
        if length > 6144:
            exc_6144[cat] += 1

print("Category | Total | Exceed 7168 | Exceed 6144 | % Exceed 7168")
print("-" * 65)
for cat in sorted(total.keys()):
    t = total[cat]
    e7 = exc_7168[cat]
    e6 = exc_6144[cat]
    p7 = (e7 / t) * 100
    print(f"{cat:<20} | {t:<5} | {e7:<11} | {e6:<11} | {p7:.1f}%")
