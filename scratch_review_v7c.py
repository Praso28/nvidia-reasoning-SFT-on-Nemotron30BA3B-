import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import json
from pathlib import Path
from collections import Counter

v7_path = Path('training/sft_dataset_v7.jsonl')
entries_v7 = []
with open(v7_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            entries_v7.append(json.loads(line))

PROMPT_SUFFIX_NEW = 'Please put your final answer inside'
PROMPT_SUFFIX_OLD = 'Please reason step by step'

has_new = sum(1 for e in entries_v7 if PROMPT_SUFFIX_NEW in e['prompt'])
has_old = sum(1 for e in entries_v7 if PROMPT_SUFFIX_OLD in e['prompt'])
neither = len(entries_v7) - has_new - has_old
print(f'Has NEW suffix: {has_new}')
print(f'Has OLD suffix: {has_old}')
print(f'Has NEITHER suffix: {neither}')

synth = [e for e in entries_v7 if not e['id'].startswith('real_')]
print(f'Synthetic entries: {len(synth)}')
ends_think = sum(1 for e in synth if e['completion'].strip().endswith('</think>'))
starts_think = sum(1 for e in synth if e['completion'].startswith('<think>'))
print(f'Synthetic ends with </think>: {ends_think}')
print(f'Synthetic starts with <think>: {starts_think}')

s = synth[0]
print(f'Synth sample ID: {s["id"]}')
print(f'Prompt (first 150): {repr(s["prompt"][:150])}')
print(f'Completion (first 200): {repr(s["completion"][:200])}')
print(f'Completion (last 100): {repr(s["completion"][-100:])}')

# Check real entries
real = [e for e in entries_v7 if e['id'].startswith('real_')]
print(f'\nReal entries: {len(real)}')
ends_right = sum(1 for e in real if e['completion'].strip().endswith('}'))
print(f'Real ends with boxed closing brace: {ends_right}')

# Check for entries where completion has boxed BEFORE </think>
wrong_order = 0
for e in real:
    comp = e['completion']
    boxed_idx = comp.rfind(r'\boxed{')
    think_close_idx = comp.rfind('</think>')
    if boxed_idx != -1 and think_close_idx != -1 and boxed_idx < think_close_idx:
        wrong_order += 1
print(f'Real entries with boxed BEFORE </think> (wrong order): {wrong_order}')

# Sample a real entry to see format
import random
random.seed(7)
s2 = random.choice(real)
print(f'\nReal sample ID: {s2["id"]}')
print(f'Prompt (first 120): {s2["prompt"][:120]}')
print(f'Completion (last 200): {s2["completion"][-200:]}')
