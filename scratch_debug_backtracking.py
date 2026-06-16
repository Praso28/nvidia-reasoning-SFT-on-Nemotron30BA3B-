import sys
import traceback
from pathlib import Path
from collections import Counter

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.traces.crypt_trace_v2 import generate_crypt_trace, TracingSolver
from src.parsers.prompt_parser import parse_prompt

import pandas as pd
df = pd.read_csv("train.csv")
row = df[df["id"] == "02e871e4"].iloc[0]
prompt = row["prompt"]
gt_ans = str(row["answer"]).strip()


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

arith_examples = [ex for ex in examples_parsed]

from src.solvers.cryptarithm_solver import Solver

solver = TracingSolver(arith_examples, query, unique=True, gt_ans=gt_ans)
print("Ordered symbols:", solver.ordered_symbols)

print("\nRunning TracingSolver...")
ans, info = solver.solve()
print("TracingSolver result:", ans)

class FullSolver(Solver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # override ordered_symbols to include ALL symbols
        symbol_counts = Counter()
        for ex in arith_examples:
            s0, s1, _, s3, s4, rsyms = ex
            for s in [s0, s1, s3, s4] + list(rsyms):
                symbol_counts[s] += 1
        for s in [query[0], query[1], query[3], query[4]]:
            symbol_counts[s] += 1
        if gt_ans is not None:
            for s in gt_ans:
                symbol_counts[s] += 1
        self.ordered_symbols = [s for s, _ in symbol_counts.most_common()]
        self.symbol_to_idx = {s: i for i, s in enumerate(self.ordered_symbols)}
        
        # Re-compute check groups
        self.depth_to_partial_checks = [[] for _ in range(len(self.ordered_symbols))]
        self.depth_to_full_checks = [[] for _ in range(len(self.ordered_symbols))]
        
        # Precompute trigger depths for all unique symbols
        self.example_input_trigger_depth = []
        for ex in arith_examples:
            s0, s1, _, s3, s4, rsyms = ex
            max_idx = max(self.symbol_to_idx[s] for s in (s0, s1, s3, s4))
            self.example_input_trigger_depth.append(max_idx)
            
        self.example_full_trigger_depth = []
        for ex in arith_examples:
            s0, s1, _, s3, s4, rsyms = ex
            max_idx = max(self.symbol_to_idx[s] for s in [s0, s1, s3, s4] + list(rsyms))
            self.example_full_trigger_depth.append(max_idx)
            
        for ex_idx in range(len(arith_examples)):
            p_depth = self.example_input_trigger_depth[ex_idx]
            f_depth = self.example_full_trigger_depth[ex_idx]
            if p_depth < f_depth:
                self.depth_to_partial_checks[p_depth].append(ex_idx)
            self.depth_to_full_checks[f_depth].append(ex_idx)

print("\nRunning FullSolver (no truncation)...")
full_solver = FullSolver(arith_examples, query, unique=True, gt_ans=gt_ans)
full_ans, full_info = full_solver.solve()
print("FullSolver result:", full_ans)
print("FullSolver mapping/ops:", full_info)



