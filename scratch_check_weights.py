import pandas as pd
from typing import List, Tuple, Dict, Any
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import _all_candidates_with_reversals, is_concat

df = pd.read_csv("train.csv")
row = df.iloc[97]
prompt = row["prompt"]
parsed = parse_prompt(prompt)

examples = parsed["examples"]
question = parsed["question"]

examples_parsed = []
for ex in examples:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

q = str(question)
query = (q[0], q[1], q[2], q[3], q[4])

from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

def prioritized_all_candidates_with_reversals(a: int, b: int, sa: str, sb: str) -> List[Tuple[str, str]]:
    out = []
    reversal_combos = [
        (True, True),
        (False, False),
        (True, False),
        (False, True),
    ]
    for rev_ops, rev_res in reversal_combos:
        cta = sa[::-1] if rev_ops else sa
        ctb = sb[::-1] if rev_ops else sb
        for name, res in _common_candidates(int(cta), int(ctb), cta, ctb):
            fin = _rev(res) if rev_res else res
            out.append((f"{name}_{rev_ops}_{rev_res}", fin))
    for rev_ops, rev_res in reversal_combos:
        cta = sa[::-1] if rev_ops else sa
        ctb = sb[::-1] if rev_ops else sb
        for name, res in _rare_candidates(int(cta), int(ctb), cta, ctb):
            fin = _rev(res) if rev_res else res
            out.append((f"{name}_{rev_ops}_{rev_res}", fin))
    return out

# Override the function globally for testing
import scratch_test_advanced_pruning
scratch_test_advanced_pruning._all_candidates_with_reversals = prioritized_all_candidates_with_reversals

from scratch_test_advanced_pruning import AdvancedSolver

solver = AdvancedSolver(examples_parsed, query, unique=True)
ans = solver.solve()

# Sort answers by weight descending
sorted_answers = sorted(ans.items(), key=lambda x: x[1], reverse=True)

print("Top 15 answers by weight:")
for i, (a, w) in enumerate(sorted_answers[:15]):
    info = solver.answer_info[a]
    print(f"  {i+1}. Answer: {repr(a):<10} | Weight: {w:<5} | Operators: {info[1]}")


