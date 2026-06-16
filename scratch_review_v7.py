import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
from pathlib import Path
from collections import Counter

def analyze_quick(path, label):
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    print(f'=== {label} ===')
    print(f'Total entries: {len(entries)}')
    cats = Counter(e.get('category', 'N/A') for e in entries)
    id_prefixes = Counter('real' if e['id'].startswith('real_') else 'synth' for e in entries)
    missing_think_close = sum(1 for e in entries if '</think>' not in e['completion'])
    missing_boxed = sum(1 for e in entries if r'\boxed{' not in e['completion'])
    starts_with_think = sum(1 for e in entries if e['completion'].startswith('<think>'))
    print(f'ID prefixes: {dict(id_prefixes)}')
    print(f'Categories: {dict(cats)}')
    print(f'Missing </think>: {missing_think_close}')
    print(f'Missing boxed: {missing_boxed}')
    print(f'Starts with <think>: {starts_with_think}')
    lengths = [len(e['completion']) for e in entries]
    lengths.sort()
    n = len(lengths)
    print(f'Char length: min={lengths[0]}, p25={lengths[n//4]}, median={lengths[n//2]}, p75={lengths[3*n//4]}, max={lengths[-1]}')
    print()
    return entries

v7_path = Path('training/sft_dataset_v7.jsonl')
v6_path = Path('training/sft_dataset_v6.jsonl')

v7 = analyze_quick(v7_path, 'V7')
v6 = analyze_quick(v6_path, 'V6')

print(f'=== DELTA: V7 vs V6 ===')
v7_ids = set(e['id'] for e in v7)
v6_ids = set(e['id'] for e in v6)
dropped = v6_ids - v7_ids
added = v7_ids - v6_ids
print(f'V6 count: {len(v6)}, V7 count: {len(v7)}, Net dropped: {len(v6)-len(v7)}')
print(f'IDs only in V6 (dropped): {len(dropped)}')
print(f'IDs only in V7 (added):   {len(added)}')

dropped_cats = Counter(e.get('category','N/A') for e in v6 if e['id'] not in v7_ids)
print(f'Categories of dropped entries: {dict(dropped_cats)}')

# Check: are any dropped entries cryptarithms specifically?
dropped_ids_list = [e['id'] for e in v6 if e['id'] not in v7_ids]
print(f'Sample of dropped IDs: {dropped_ids_list[:10]}')

# Check for helper (synthetic) entries
synth_v6 = [e for e in v6 if not e['id'].startswith('real_')]
synth_v7 = [e for e in v7 if not e['id'].startswith('real_')]
print(f'\nSynthetic (helper) entries: V6={len(synth_v6)}, V7={len(synth_v7)}')

# Check helper format (should end with </think>, no \boxed)
helper_no_end_think = sum(1 for e in synth_v7 if not e['completion'].strip().endswith('</think>'))
helper_has_boxed = sum(1 for e in synth_v7 if r'\boxed{' in e['completion'])
print(f'Helper missing </think> end: {helper_no_end_think}')
print(f'Helper has boxed (unexpected): {helper_has_boxed}')

# Check core (real) format
real_v7 = [e for e in v7 if e['id'].startswith('real_')]
core_missing_boxed = sum(1 for e in real_v7 if r'\boxed{' not in e['completion'])
core_missing_think_close = sum(1 for e in real_v7 if '</think>' not in e['completion'])
print(f'\nCore (real) entries: {len(real_v7)}')
print(f'Core missing boxed: {core_missing_boxed}')
print(f'Core missing </think>: {core_missing_think_close}')

# Check for duplicate prompts
all_prompts = [e['prompt'] for e in v7]
unique_prompts = set(all_prompts)
print(f'\nTotal prompts: {len(all_prompts)}, Unique: {len(unique_prompts)}, Dupes: {len(all_prompts)-len(unique_prompts)}')

# Check for garbled characters in completions (unicode replacement char)
garbled = sum(1 for e in v7 if '\ufffd' in e['completion'])
print(f'Entries with garbled unicode (replacement char): {garbled}')

# Depth: check boxed answer at very end for real entries
wrong_end = 0
for e in real_v7:
    comp = e['completion'].strip()
    if r'\boxed{' in comp:
        # Should end with }
        if not comp.endswith('}'):
            wrong_end += 1
print(f'Core entries with boxed not at end: {wrong_end}')
