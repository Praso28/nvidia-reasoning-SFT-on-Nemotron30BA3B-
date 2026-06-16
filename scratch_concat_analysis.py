"""
The reference solver ONLY does concatenation.
Let's check what fraction of ALL 823 cryptarithms are pure concat puzzles,
and what fraction of failures are concatenation puzzles we're missing.
"""
import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import is_concat

df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')
res_df = pd.read_csv('reports/solver_benchmark_details.csv')
crypt_res = res_df[res_df['category'] == 'cryptarithm']
fail_ids = set(crypt_res[crypt_res['is_correct'] == False]['id'])
correct_ids = set(crypt_res[crypt_res['is_correct'] == True]['id'])

all_concat = 0
all_non_concat = 0
fail_concat = 0
fail_non_concat = 0
correct_concat = 0
correct_non_concat = 0

for _, row in df.iterrows():
    parsed = parse_prompt(row['prompt'])
    if parsed['category'] != 'cryptarithm':
        continue
    
    pid = row['id']
    
    examples_parsed = []
    for ex in parsed['examples']:
        inp = str(ex['input_value'])
        out = str(ex['output_value'])
        if len(inp) == 5:
            tup = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
            examples_parsed.append(tup)
    
    is_all_concat = all(is_concat(ex) for ex in examples_parsed) if examples_parsed else False
    has_any_concat = any(is_concat(ex) for ex in examples_parsed) if examples_parsed else False
    
    if is_all_concat:
        all_concat += 1
    else:
        all_non_concat += 1
    
    if pid in fail_ids:
        if is_all_concat:
            fail_concat += 1
        else:
            fail_non_concat += 1
    elif pid in correct_ids:
        if is_all_concat:
            correct_concat += 1
        else:
            correct_non_concat += 1

print(f"=== All 823 cryptarithms ===")
print(f"Pure concat (all examples are concat): {all_concat}")
print(f"Non-concat (at least one non-concat): {all_non_concat}")

print(f"\n=== 228 Correct answers ===")
print(f"Concat solved correctly: {correct_concat}")
print(f"Non-concat solved correctly: {correct_non_concat}")

print(f"\n=== 595 Failures ===")
print(f"Concat failures (we should solve these!): {fail_concat}")
print(f"Non-concat failures: {fail_non_concat}")

print(f"\n=== Opportunity ===")
print(f"If we fix all concat failures: {228 + fail_concat}/{823} = {(228 + fail_concat)/823*100:.1f}%")
