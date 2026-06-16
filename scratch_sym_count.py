"""Check how many unique symbols each failing cryptarithm has."""
import pandas as pd
from src.parsers.prompt_parser import parse_prompt

df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')

# Load the benchmark results
res_df = pd.read_csv('reports/solver_benchmark_details.csv')
crypt_fails = res_df[(res_df['category'] == 'cryptarithm') & (res_df['is_correct'] == False)]

sym_count_dist = {}
too_many_syms = 0
fail_ids = set(crypt_fails['id'].tolist())

for pid in fail_ids:
    rows = df[df['id'] == pid]
    if len(rows) == 0:
        continue
    row = rows.iloc[0]
    parsed = parse_prompt(row['prompt'])
    
    all_syms = set()
    for ex in parsed['examples']:
        inp = str(ex['input_value'])
        out = str(ex['output_value'])
        if len(inp) == 5:
            all_syms.update([inp[0], inp[1], inp[3], inp[4]])
            all_syms.update(out)
    q = str(parsed['question'])
    if len(q) == 5:
        all_syms.update([q[0], q[1], q[3], q[4]])
    
    n = len(all_syms)
    sym_count_dist[n] = sym_count_dist.get(n, 0) + 1
    if n > 10:
        too_many_syms += 1

print("Symbol count distribution across failing cryptarithms:")
for k in sorted(sym_count_dist.keys()):
    print(f"  {k} symbols: {sym_count_dist[k]} puzzles")

print(f"\nTotal failures: {len(fail_ids)}")
print(f"Puzzles with >10 symbols (solver gives up immediately): {too_many_syms}")

# What fraction of failures have >10 symbols?
print(f"Fraction: {too_many_syms/len(fail_ids)*100:.1f}%")
