import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import pandas as pd
from collections import Counter
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import is_concat, Solver

def main():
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
    
    print("Examples parsed:", examples_parsed)
    print("Query:", query)
    print("GT ans:", gt_ans)
    
    # Let's run a custom backtracking solver that prints failures
    class DebugSolver(Solver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # No symbol truncation
            symbol_counts = Counter()
            for ex in examples_parsed:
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
            
            self.example_input_trigger_depth = []
            for ex in examples_parsed:
                s0, s1, _, s3, s4, rsyms = ex
                max_idx = max(self.symbol_to_idx[s] for s in (s0, s1, s3, s4))
                self.example_input_trigger_depth.append(max_idx)
                
            self.example_full_trigger_depth = []
            for ex in examples_parsed:
                s0, s1, _, s3, s4, rsyms = ex
                max_idx = max(self.symbol_to_idx[s] for s in [s0, s1, s3, s4] + list(rsyms))
                self.example_full_trigger_depth.append(max_idx)
                
            for ex_idx in range(len(examples_parsed)):
                p_depth = self.example_input_trigger_depth[ex_idx]
                f_depth = self.example_full_trigger_depth[ex_idx]
                if p_depth < f_depth:
                    self.depth_to_partial_checks[p_depth].append(ex_idx)
                self.depth_to_full_checks[f_depth].append(ex_idx)
                
        def _backtrack(self, depth: int) -> None:
            self.calls += 1
            if self.calls > 500000:
                raise Exception("Limit exceeded")
                
            if depth == len(self.ordered_symbols):
                self._compute_query()
                return
                
            sym = self.ordered_symbols[depth]
            digits = [d for d in range(10) if d not in self.used] if self.unique else list(range(10))
            
            for d in digits:
                self.mapping[sym] = d
                if self.unique:
                    self.used.add(d)
                    
                consistent = True
                for ex_idx in self.depth_to_partial_checks[depth]:
                    if not self._check_partial_example(ex_idx):
                        consistent = False
                        break
                        
                if consistent:
                    self._check_full_examples_and_continue(self.depth_to_full_checks[depth], 0, depth)
                    
                if self.unique:
                    self.used.remove(d)
                del self.mapping[sym]
                
    solver = Solver(examples_parsed, query, unique=True, gt_ans=gt_ans)
    ans, info = solver.solve()
    print("Result:", ans)
    print("Calls:", solver.calls)

if __name__ == '__main__':
    main()
