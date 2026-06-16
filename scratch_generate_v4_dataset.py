import csv
import json
import re
from pathlib import Path

# Paths
TRAIN_CSV = Path("train.csv")
REASONING_DIR = Path("nemotron/reasoning")
AUGMENTATIONS_DIR = Path("nemotron/augmentations")
OUTPUT_JSONL = Path("project/training/sft_dataset_v4.jsonl")

# Load real prompts
prompts = {}
answers = {}
with open(TRAIN_CSV, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        pid = row["id"]
        prompts[pid] = row["prompt"]
        answers[pid] = row["answer"]

entries = []

# Process real prompts with reasoning files
for pid in sorted(prompts.keys()):
    reasoning_file = REASONING_DIR / f"{pid}.txt"
    if reasoning_file.exists():
        reasoning_text = reasoning_file.read_text(encoding="utf-8").rstrip("\n")
        # Extract boxed answer or fallback to answer
        boxed_match = re.findall(r"\\boxed\{([^}]*)\}", reasoning_text)
        reasoning_answer = boxed_match[-1] if boxed_match else answers[pid]
        
        prompt = prompts[pid]
        completion = f"{reasoning_text}\n</think>\n\\boxed{{{reasoning_answer}}}"
        
        entries.append({
            "id": f"real_{pid}",
            "prompt": prompt,
            "completion": completion
        })
    else:
        print(f"Warning: reasoning file not found for {pid}")

# Process augmentations
if AUGMENTATIONS_DIR.exists():
    for aug_path in sorted(AUGMENTATIONS_DIR.glob("*.txt")):
        text = aug_path.read_text(encoding="utf-8")
        try:
            category = text.split("[category]\n", 1)[1].split("\n[prompt]\n", 1)[0].strip()
            prompt_text = text.split("[prompt]\n", 1)[1].split("\n[completion]\n", 1)[0].strip()
            completion_text = text.split("\n[completion]\n", 1)[1].rstrip("\n")
            
            prompt = prompt_text
            completion = f"{completion_text}\n</think>"
            
            entries.append({
                "id": f"aug_{aug_path.stem}",
                "prompt": prompt,
                "completion": completion
            })
        except Exception as e:
            print(f"Error parsing {aug_path.name}: {e}")

# Write to sft_dataset_v4.jsonl
OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
    for entry in entries:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Generated {len(entries)} entries -> {OUTPUT_JSONL}")
