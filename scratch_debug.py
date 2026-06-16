import pandas as pd
from typing import List, Tuple, Dict, Any
from functools import lru_cache
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev
from src.solvers.cryptarithm_solver import is_concat
@lru_cache(maxsize=None)
def _get_candidates_cached(sa: str, sb: str, rev_ops: bool, rev_res: bool) -> List[Tuple[str, str]]:
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta) if cta.isdigit() else 0
    ctb_val = int(ctb) if ctb.isdigit() else 0
    out = []
    for name, res in _common_candidates(cta_val, ctb_val, cta, ctb):
        fin = _rev(res) if rev_res else res
        out.append((name, fin))
    for name, res in _rare_candidates(cta_val, ctb_val, cta, ctb):
        fin = _rev(res) if rev_res else res
        out.append((name, fin))
    return out

def score_operator_symbol(op_sym: str, op_name: str) -> float:
    score = 0.0
    op_name_lower = op_name.lower()
    if op_sym == "+":
        if any(w in op_name_lower for w in ["add", "sum"]):
            score += 15.0
        elif any(w in op_name_lower for w in ["sub", "diff", "mul", "prod", "div"]):
            score -= 15.0
    elif op_sym == "-":
        if any(w in op_name_lower for w in ["sub", "diff", "mod", "div"]):
            score += 15.0
        elif any(w in op_name_lower for w in ["add", "sum", "mul", "prod"]):
            score -= 15.0
    elif op_sym == "*":
        if any(w in op_name_lower for w in ["mul", "prod", "cross"]):
            score += 15.0
        elif any(w in op_name_lower for w in ["add", "sum", "sub", "diff", "div"]):
            score -= 15.0
    return score

class GlobalComboSolver:
    def __init__(self, examples: List[Tuple], query: Tuple[str, str, str, str, str], unique: bool = True):
        self.examples = examples
        self.query = query
        self.unique = unique
        
        all_syms = set()
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            all_syms.add(s0)
            all_syms.add(s1)
            all_syms.add(s3)
            all_syms.add(s4)
            for r in rsyms:
                all_syms.add(r)
        
        qs0, qs1, _, qs3, qs4 = query
        all_syms.update([qs0, qs1, qs3, qs4])
        self.all_symbols = list(all_syms)
        self.ordered_symbols = self._order_symbols()
        self.symbol_to_idx = {s: i for i, s in enumerate(self.ordered_symbols)}
        
        # Precompute which symbols are inputs for each example
        self.example_inputs = []
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            self.example_inputs.append({s0, s1, s3, s4})
            
        # Precompute trigger depth: when all inputs are assigned
        self.example_input_trigger_depth = []
        for inputs in self.example_inputs:
            max_idx = max(self.symbol_to_idx[s] for s in inputs)
            self.example_input_trigger_depth.append(max_idx)
            
        # Precompute final trigger depth: when all inputs AND outputs are assigned
        self.example_full_trigger_depth = []
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            ex_syms = {s0, s1, s3, s4} | set(rsyms)
            max_idx = max(self.symbol_to_idx[s] for s in ex_syms)
            self.example_full_trigger_depth.append(max_idx)
            
        # Group checks by depth
        self.depth_to_partial_checks = [[] for _ in range(len(self.ordered_symbols))]
        self.depth_to_full_checks = [[] for _ in range(len(self.ordered_symbols))]
        
        for ex_idx in range(len(examples)):
            p_depth = self.example_input_trigger_depth[ex_idx]
            f_depth = self.example_full_trigger_depth[ex_idx]
            if p_depth < f_depth:
                self.depth_to_partial_checks[p_depth].append(ex_idx)
            self.depth_to_full_checks[f_depth].append(ex_idx)

    def _order_symbols(self) -> List[str]:
        ordered = []
        seen = set()
        for ex in self.examples:
            s0, s1, _, s3, s4, rsyms = ex
            ex_syms = [s0, s1, s3, s4] + list(rsyms)
            for s in ex_syms:
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)
        for s in self.all_symbols:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        return ordered

    def solve(self) -> Tuple[Any, Any]:
        if self.unique and len(self.ordered_symbols) > 10:
            return None, ({}, {})
            
        reversal_combos = [
            (True, True),
            (False, False),
            (True, False),
            (False, True),
        ]
        
        self.answers = {}
        self.answer_info = {}
        
        for rev_ops, rev_res in reversal_combos:
            self.mapping = {}
            self.used = set()
            self.op_assign = {}
            self.calls = 0
            self.rev_ops = rev_ops
            self.rev_res = rev_res
            
            try:
                self._backtrack(0)
            except Exception as e:
                pass
                
        if self.answers:
            best = max(self.answers.items(), key=lambda x: x[1])[0]
            best_count = self.answers[best]
            total = sum(self.answers.values())
            if not self.unique and total > 1 and best_count < total * 0.3:
                return None, ({}, {})
            return best, self.answer_info.get(best, ({}, {}))
        return None, ({}, {})

    def _backtrack(self, depth: int) -> None:
        self.calls += 1
        limit = 100000 if self.unique else 5000
        if self.calls > limit:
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

    def _check_partial_example(self, ex_idx: int) -> bool:
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        if op_sym not in self.op_assign:
            return True
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        sa = f"{d0}{d1}"
        sb = f"{d3}{d4}"
        
        candidates = _get_candidates_cached(sa, sb, self.rev_ops, self.rev_res)
        
        possible_ops = []
        op_list = [self.op_assign[op_sym]]
        
        for name, res_str in candidates:
            if name not in op_list or len(res_str) != len(rsyms) or not res_str.isdigit():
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
                possible_ops.append(name)
                
        return len(possible_ops) > 0

    def _check_full_examples_and_continue(self, full_checks: List[int], ex_local_idx: int, depth: int) -> None:
        if ex_local_idx == len(full_checks):
            self._backtrack(depth + 1)
            return
            
        ex_idx = full_checks[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        sa = f"{d0}{d1}"
        sb = f"{d3}{d4}"
        
        expected_res_str = "".join(str(self.mapping[r]) for r in rsyms)
        candidates = _get_candidates_cached(sa, sb, self.rev_ops, self.rev_res)
        
        if op_sym in self.op_assign:
            required_op = self.op_assign[op_sym]
            valid = False
            for name, res_str in candidates:
                if name == required_op and res_str == expected_res_str:
                    valid = True
                    break
            if valid:
                self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
        else:
            possible_ops = []
            for name, res_str in candidates:
                if res_str == expected_res_str:
                    possible_ops.append(name)
                    
            for op_name in possible_ops:
                self.op_assign[op_sym] = op_name
                self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
                del self.op_assign[op_sym]

    def _compute_query(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        d0, d1, d3, d4 = self.mapping[qs0], self.mapping[qs1], self.mapping[qs3], self.mapping[qs4]
        sa = f"{d0}{d1}"
        sb = f"{d3}{d4}"
        
        candidates = _get_candidates_cached(sa, sb, self.rev_ops, self.rev_res)
        op_candidates = [self.op_assign[qop]] if qop in self.op_assign else [c[0] for c in candidates]

        d2s = {d: s for s, d in self.mapping.items()}

        for idx, (name, res_str) in enumerate(candidates):
            if name not in op_candidates or not res_str.isdigit():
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
            for op_sym, op_name in self.op_assign.items():
                sc = score_operator_symbol(op_sym, op_name)
                symbol_score += sc
            if qop not in self.op_assign:
                sc = score_operator_symbol(qop, name)
                symbol_score += sc
                
            weight = 1000 - idx + symbol_score
            if ans not in self.answers or weight > self.answers[ans]:
                self.answers[ans] = weight
            if ans not in self.answer_info:
                op_info = dict(self.op_assign)
                if qop not in op_info:
                    op_info[qop] = name
                self.answer_info[ans] = (
                    dict(self.mapping),
                    op_info,
                )

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
crypt_indices = [i for i, row in enumerate(df["prompt"]) if parse_prompt(row)["category"] == "cryptarithm"]

correct = 0
total_evaluated = 0

for i in range(50):
    idx = crypt_indices[i]
    row = df.iloc[idx]
    prompt = row["prompt"]
    gt = str(row["answer"]).strip()
    
    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]
    
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
        
    q = str(question)
    query = (q[0], q[1], q[2], q[3], q[4])
    
    # Check concat operator fast-path
    concat_ops = set()
    nonconcat_ops = set()
    for ex in examples_parsed:
        if is_concat(ex):
            concat_ops.add(ex[2])
        else:
            nonconcat_ops.add(ex[2])
            
    q_op = query[2]
    
    pred = ""
    if (not nonconcat_ops) or (q_op in concat_ops and q_op not in nonconcat_ops):
        # Concat path
        for ex in examples_parsed:
            if ex[2] == q_op and is_concat(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    pred = query[0] + query[1] + query[3] + query[4]
                else:
                    pred = query[3] + query[4] + query[0] + query[1]
                break
        if not pred:
            pred = query[0] + query[1] + query[3] + query[4]
    else:
        # GlobalComboSolver
        arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
        solver = GlobalComboSolver(arith_examples, query, unique=True)
        ans, info = solver.solve()
        if ans is not None:
            pred = ans
        else:
            solver2 = GlobalComboSolver(arith_examples, query, unique=False)
            ans2, info2 = solver2.solve()
            if ans2 is not None:
                pred = ans2
                
    total_evaluated += 1
    is_correct = (pred.lower() == gt.lower())
    if is_correct:
        correct += 1
    print(f"Index {idx:4d} | Pred: {repr(pred):<10} | GT: {repr(gt):<10} | Correct: {is_correct}")

print(f"\nAccuracy: {correct}/{total_evaluated} = {correct/total_evaluated*100:.2f}%")
