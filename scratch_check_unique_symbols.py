import pandas as pd
import collections
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv("../train.csv")
details = pd.read_csv("reports/solver_benchmark_details.csv")
failed = details[(details['category']=='cryptarithm') & (details['is_correct']==False)]

print('Total failed:', len(failed))

counts = []
examples_skipped_count = 0
for idx, row in failed.iterrows():
    p = parse_prompt(df[df['id']==row['id']]['prompt'].values[0])
    exs = p['examples']
    q = p['question']
    
    # Check if any input value length is not 5
    invalid_len = False
    for ex in exs:
        if len(ex['input_value']) != 5:
            invalid_len = True
            break
    if len(q) != 5:
        invalid_len = True
        
    if invalid_len:
        examples_skipped_count += 1
        continue

    syms = set()
    for ex in exs:
        inp=str(ex['input_value'])
        out=str(ex['output_value'])
        # Add s0, s1, s3, s4 (excluding op inp[2])
        syms.update([inp[0], inp[1], inp[3], inp[4]])
        syms.update(list(out))
    syms.update([q[0], q[1], q[3], q[4]])
    counts.append(len(syms))

print("Skipped due to length != 5:", examples_skipped_count)
print("Unique symbol counts distribution:")
print(collections.Counter(counts))
