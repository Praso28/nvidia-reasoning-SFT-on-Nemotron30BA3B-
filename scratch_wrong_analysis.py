"""
Investigate what's happening with the 267 wrong-answer cases.
The solver finds SOMETHING but it's wrong. 
Are these all coming from the non-unique fallback (confidence 0.8)?
"""
import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df_res = pd.read_csv('reports/solver_benchmark_details.csv')
df_train = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')

crypt = df_res[df_res['category'] == 'cryptarithm']
wrong = crypt[(crypt['is_correct'] == False) & 
              (crypt['prediction'].notna()) & 
              (crypt['prediction'].astype(str).str.strip() != '') &
              (crypt['error'].isna())]

correct = crypt[crypt['is_correct'] == True]

print(f"Wrong answers: {len(wrong)}")
print(f"Correct answers: {len(correct)}")

# Look at GT and Pred lengths for wrong answers
wrong_copy = wrong.copy()
wrong_copy['gt_len'] = wrong_copy['ground_truth'].astype(str).str.len()
wrong_copy['pred_len'] = wrong_copy['prediction'].astype(str).str.len()
wrong_copy['same_len'] = wrong_copy['gt_len'] == wrong_copy['pred_len']

print(f"\nOf wrong answers:")
print(f"  Same length GT/Pred: {wrong_copy['same_len'].sum()}")
print(f"  Different length: {(~wrong_copy['same_len']).sum()}")

print("\nGT length distribution:")
print(wrong_copy['gt_len'].value_counts().sort_index())

# Check how many wrong answers differ by just 1 symbol vs completely wrong
off_by_one = 0
for _, row in wrong_copy.iterrows():
    gt = str(row['ground_truth'])
    pred = str(row['prediction'])
    if len(gt) == len(pred):
        diffs = sum(1 for a, b in zip(gt, pred) if a != b)
        if diffs == 1:
            off_by_one += 1

print(f"\nOff by exactly 1 symbol: {off_by_one}")

# Sample some specific wrong answers for manual inspection
print("\n--- Sample wrong answers with same length ---")
same_len_wrong = wrong_copy[wrong_copy['same_len']].head(10)
for _, row in same_len_wrong.iterrows():
    print(f"  {row['id']}  GT: {repr(row['ground_truth'])}  Pred: {repr(row['prediction'])}")
