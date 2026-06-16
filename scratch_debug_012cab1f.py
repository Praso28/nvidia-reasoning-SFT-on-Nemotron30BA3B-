import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import Solver, is_concat, _get_candidates_cached

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
#}`)$ = }\\
$<(>/ = (^/
!}&#< = $)^}
>\\`## = )$<
Now, determine the result for: \\$&\\\\"""

parsed = parse_prompt(prompt)
examples = parsed["examples"]
question = parsed["question"]

examples_parsed = []
for ex in examples:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

query = (question[0], question[1], question[2], question[3], question[4])
arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]

class OptimizedSolver(Solver):
    def _check_partial_example(self, ex_idx: int) -> bool:
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        candidates = _get_candidates_cached(a_val, b_val, self.rev_ops, self.rev_res)
        allowed_ops = [self.op_assign[op_sym]] if op_sym in self.op_assign else None
        
        possible_ops_count = 0
        for name, res_str in candidates:
            if allowed_ops is not None and name not in allowed_ops:
                continue
            if len(res_str) != len(rsyms) or not res_str.isdigit():
                continue
                
            consistent = True
            for i, r in enumerate(rsyms):
                if r in self.mapping:
                    if self.mapping[r] != ord(res_str[i]) - 48:
                        consistent = False
                        break
                elif self.unique:
                    rdig = ord(res_str[i]) - 48
                    if rdig in self.used:
                        consistent = False
                        break
            if consistent:
                possible_ops_count += 1
                if allowed_ops is not None:
                    break
                    
        return possible_ops_count > 0

    def _backtrack(self, depth: int) -> None:
        self.calls += 1
        limit = 1000000
        if self.calls > limit:
            raise Exception("Limit Exceeded")
            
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

    def _compute_query(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        d0, d1, d3, d4 = self.mapping[qs0], self.mapping[qs1], self.mapping[qs3], self.mapping[qs4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        candidates = _get_candidates_cached(a_val, b_val, self.rev_ops, self.rev_res)
        op_candidates = [self.op_assign[qop]] if qop in self.op_assign else [c[0] for c in candidates]

        d2s = {d: s for s, d in self.mapping.items()}

        for idx, (name, res_str) in enumerate(candidates):
            if name not in op_candidates:
                continue
            if not res_str.isdigit():
                continue

            parts = []
            for d_char in res_str:
                d = int(d_char)
                if d in d2s:
                    parts.append(d2s[d])
                else:
                    unassigned_syms = [s for s in self.all_symbols if s not in self.mapping]
                    unused_digits = [dig for dig in range(10) if dig not in self.mapping.values()]
                    
                    if len(unassigned_syms) == 1 and len(unused_digits) == 1:
                        resolved_sym = unassigned_syms[0]
                        d2s[d] = resolved_sym
                        self.mapping[resolved_sym] = unused_digits[0]
                        parts.append(resolved_sym)
                    elif len(unassigned_syms) > 0 and d in unused_digits:
                        resolved_sym = unassigned_syms[0]
                        d2s[d] = resolved_sym
                        parts.append(resolved_sym)
                    else:
                        parts.append('^' if d == 0 else '_')

            ans = "".join(parts)
            if '_' in ans or '^' in ans:
                continue
            
            # Semantic symbol match score
            symbol_score = 0.0
            from src.solvers.cryptarithm_solver import score_operator_symbol
            for op_sym, op_name in self.op_assign.items():
                sc = score_operator_symbol(op_sym, op_name)
                symbol_score += sc
            if qop not in self.op_assign:
                sc = score_operator_symbol(qop, name)
                symbol_score += sc
                
            weight = 1000 - idx + symbol_score
            self.answers[ans] = weight
            self.answer_info[ans] = (dict(self.mapping), dict(self.op_assign))
            print(f"[{self.calls}] SUCCESS: Saved answer {ans} with weight {weight}")

# Run with unique=False
print("Unique = False:")
solver = OptimizedSolver(arith_examples, query, unique=False)
start_time = time.time()
try:
    ans, info = solver.solve()
    print("Final Answer:", ans)
    print("Final Info:", info)
except Exception as e:
    print("Error:", e)
print(f"Duration: {time.time() - start_time:.3f}s, total calls: {solver.calls}")
