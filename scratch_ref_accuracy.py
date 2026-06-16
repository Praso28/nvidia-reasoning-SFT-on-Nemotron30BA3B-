"""Compare our equation solver vs reference to find what cases we miss."""
import json
import pandas as pd
from collections import Counter

# Load reference results
entries = {e['id']: e for e in (json.loads(l) for l in open('f:/D_backup/Work/Nemotron/nemotron/problems.jsonl'))}

# Load our results
our_results = pd.read_csv('f:/D_backup/Work/Nemotron/project/reports/solver_benchmark_details.csv')

# Filter to equation category
eq_ref = {k: v for k, v in entries.items() if 'equation' in v['category']}
eq_ours = our_results[our_results['category'] == 'equation']

print(f"Reference equation problems: {len(eq_ref)}")
print(f"Our equation problems: {len(eq_ours)}")

# Find cases where reference solves but we don't
ref_solved_we_failed = 0
we_solved_ref_failed = 0
both_solved = 0
both_failed = 0

ref_solved_ids = set()
our_solved_ids = set()

for eid, edata in eq_ref.items():
    if edata.get('status') == 'rule_found':
        ref_solved_ids.add(eid)

for _, row in eq_ours.iterrows():
    if row['is_correct']:
        our_solved_ids.add(row['id'])

ref_solved_we_failed_ids = ref_solved_ids - our_solved_ids
we_solved_ref_failed_ids = our_solved_ids - ref_solved_ids
both_solved_ids = ref_solved_ids & our_solved_ids
both_failed_ids = set(eq_ref.keys()) - ref_solved_ids - our_solved_ids

print(f"\nRef solves, we fail: {len(ref_solved_we_failed_ids)}")
print(f"We solve, ref fails: {len(we_solved_ref_failed_ids)}")
print(f"Both solve: {len(both_solved_ids)}")
print(f"Both fail: {len(both_failed_ids)}")

# Show some cases where ref solves but we fail
print(f"\n=== CASES REF SOLVES BUT WE FAIL (first 20) ===")
count = 0
for eid in list(ref_solved_we_failed_ids)[:20]:
    edata = entries[eid]
    our_row = eq_ours[eq_ours['id'] == eid]
    pred = our_row.iloc[0]['prediction'] if len(our_row) > 0 else '?'
    gt = edata.get('answer', '?')
    sub = edata.get('submission', '?')
    cat = edata['category']
    print(f"  ID={eid}, cat={cat}, answer={gt}, ref_submission={sub}, our_pred={pred}")
    count += 1
