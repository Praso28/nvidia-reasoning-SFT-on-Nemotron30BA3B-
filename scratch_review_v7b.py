import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
from pathlib import Path
from collections import Counter
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from src.parsers.prompt_parser import parse_prompt

v7_path = Path('training/sft_dataset_v7.jsonl')
v6_path = Path('training/sft_dataset_v6.jsonl')

entries_v7 = []
with open(v7_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries_v7.append(json.loads(line))

entries_v6 = []
with open(v6_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries_v6.append(json.loads(line))

v7_ids = set(e['id'] for e in entries_v7)
dropped = [e for e in entries_v6 if e['id'] not in v7_ids]

print(f'=== 24 DROPPED ENTRIES ANALYSIS ===')
# Parse their categories
df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')
df['category'] = df['prompt'].apply(lambda p: parse_prompt(p)['category'])
id_to_cat = dict(zip(df['id'], df['category']))

for e in dropped:
    real_id = e['id'][5:]  # strip 'real_'
    cat = id_to_cat.get(real_id, 'UNKNOWN')
    comp_len = len(e['completion'])
    print(f"  ID={e['id']}, cat={cat}, completion_chars={comp_len}")

print()

# Token length analysis — let's estimate from chars (rough)
# We know v7 filtered at >7682 tokens. Let's check how many v7 entries
# are near the limit (e.g., between 6000-7682 tokens)
# Rough estimate: ~4 chars per token for these completions
print('=== V7 TOKEN LENGTH DISTRIBUTION (rough estimate) ===')
# We stored char lengths; let's bucket them
PROMPT_SUFFIX = '\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`'
PROMPT_TEMPLATE = '<|im_start|>user\n{prompt}' + PROMPT_SUFFIX + '<|im_end|>\n<|im_start|>assistant\n<think>\n'

char_buckets = Counter()
for e in entries_v7:
    prompt_str = PROMPT_TEMPLATE.format(prompt=e['prompt'])
    completion = e['completion']
    if completion.startswith('<think>\n'):
        completion = completion[len('<think>\n'):]
    elif completion.startswith('<think>'):
        completion = completion[len('<think>'):]
    total_chars = len(prompt_str) + len(completion)
    # rough: 1 token ~ 3.5 chars
    rough_tokens = total_chars / 3.5
    if rough_tokens < 1000:
        char_buckets['<1k'] += 1
    elif rough_tokens < 2000:
        char_buckets['1k-2k'] += 1
    elif rough_tokens < 4000:
        char_buckets['2k-4k'] += 1
    elif rough_tokens < 6000:
        char_buckets['4k-6k'] += 1
    elif rough_tokens < 7682:
        char_buckets['6k-7682'] += 1
    else:
        char_buckets['>7682'] += 1

print(dict(sorted(char_buckets.items())))

# Check: what % of entries have the new prompt suffix
new_suffix = 'Please put your final answer inside `\\boxed{}`'
old_suffix = 'Please reason step by step, and put your final answer within \\boxed{}'
has_new = sum(1 for e in entries_v7 if new_suffix in e['prompt'])
has_old = sum(1 for e in entries_v7 if old_suffix in e['prompt'])
neither = sum(1 for e in entries_v7 if new_suffix not in e['prompt'] and old_suffix not in e['prompt'])
print(f'\n=== PROMPT SUFFIX AUDIT ===')
print(f'Has NEW suffix: {has_new}')
print(f'Has OLD suffix: {has_old}')
print(f'Has NEITHER suffix: {neither}')
