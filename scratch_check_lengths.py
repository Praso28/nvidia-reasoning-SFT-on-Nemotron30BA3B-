import json
from tokenizers import Tokenizer
from pathlib import Path

# Load tokenizer directly using tokenizers library
tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
tokenizer = Tokenizer.from_file(str(tokenizer_path))

# SFT dataset path
dataset_path = Path("f:/D_backup/Work/Nemotron/project/training/sft_dataset_v3.jsonl")

lengths = []
with open(dataset_path, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        prompt_len = len(tokenizer.encode(d["prompt"]).ids)
        completion_len = len(tokenizer.encode(d["completion"]).ids)
        lengths.append(prompt_len + completion_len)

print(f"Dataset size: {len(lengths)}")
print(f"Max sequence length: {max(lengths)}")
print(f"Mean sequence length: {sum(lengths) / len(lengths):.1f}")
print(f"Number of examples > 2048 tokens: {sum(1 for l in lengths if l > 2048)}")
print(f"Number of examples > 4096 tokens: {sum(1 for l in lengths if l > 4096)}")
