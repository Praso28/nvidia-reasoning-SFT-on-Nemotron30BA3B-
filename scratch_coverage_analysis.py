import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
from pathlib import Path
from collections import Counter
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from src.parsers.prompt_parser import parse_prompt

# Load train.csv to get ground truth categories
df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')
df['category'] = df['prompt'].apply(lambda p: parse_prompt(p)['category'])
print(f'=== TRAIN.CSV CATEGORY DISTRIBUTION ===')
print(f'Total train examples: {len(df)}')
print(dict(Counter(df['category'])))

# Check how many unique real IDs exist in train.csv
print(f'Unique IDs: {df["id"].nunique()}')

# Load v7 dataset
v7_path = Path('training/sft_dataset_v7.jsonl')
entries_v7 = []
with open(v7_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries_v7.append(json.loads(line))

# Map real IDs in v7 to categories from train.csv
id_to_cat = dict(zip(df['id'], df['category']))
real_v7 = [e for e in entries_v7 if e['id'].startswith('real_')]
print(f'\n=== COVERAGE: real entries in V7 by category ===')
cats_in_v7 = Counter()
for e in real_v7:
    real_id = e['id'][5:]
    cat = id_to_cat.get(real_id, 'UNKNOWN')
    cats_in_v7[cat] += 1
print(dict(cats_in_v7))

# Total in train.csv per category
train_cats = Counter(df['category'])

print(f'\n=== COVERAGE RATIO (V7 real / train.csv total) ===')
for cat in sorted(train_cats.keys()):
    total = train_cats[cat]
    covered = cats_in_v7.get(cat, 0)
    pct = covered / total * 100
    print(f'  {cat:<20} {covered:>5} / {total:>5}  ({pct:.1f}%)')

# Synthetic entries breakdown
synth_v7 = [e for e in entries_v7 if not e['id'].startswith('real_')]
print(f'\n=== SYNTHETIC ENTRY COUNT ===')
print(f'Total synthetic: {len(synth_v7)}')

# Helper task type estimation from IDs
aug_ids = Counter(e['id'].split('_')[0] for e in synth_v7)
print(f'ID prefixes: {dict(aug_ids)}')

# Check completion length per category for real entries
from collections import defaultdict
cat_lengths = defaultdict(list)
for e in real_v7:
    real_id = e['id'][5:]
    cat = id_to_cat.get(real_id, 'UNKNOWN')
    cat_lengths[cat].append(len(e['completion']))

print(f'\n=== COMPLETION CHAR LENGTH BY CATEGORY (real entries) ===')
for cat in sorted(cat_lengths.keys()):
    ls = sorted(cat_lengths[cat])
    n = len(ls)
    print(f'  {cat:<20} n={n:>4}, min={ls[0]:>5}, med={ls[n//2]:>6}, max={ls[-1]:>6}')
