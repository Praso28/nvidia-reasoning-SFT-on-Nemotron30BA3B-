import pandas as pd
import time
from typing import List, Tuple, Dict, Any
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _all_candidates, _rev
from src.solvers.cryptarithm_solver import _all_candidates_with_reversals, is_concat

class LimitExceeded(Exception):
    pass

class NewSolver:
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
        
        self.example_trigger_depth = []
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            ex_syms = {s0, s1, s3, s4} | set(rsyms)
            max_idx = max(self.symbol_to_idx[s] for s in ex_syms)
            self.example_trigger_depth.append(max_idx)
            
        self.depth_to_examples = [[] for _ in range(len(self.ordered_symbols))]
        for ex_idx, depth in enumerate(self.example_trigger_depth):
            self.depth_to_examples[depth].append(ex_idx)
            
        self.answers = {}
        self.answer_info = {}
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        self.calls = 0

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
            
        try:
            self._backtrack(0)
        except LimitExceeded:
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
        if self.calls > 3000:
            raise LimitExceeded()
            
        if depth == len(self.ordered_symbols):
            self._compute_query()
            return
            
        sym = self.ordered_symbols[depth]
        
        if self.unique:
            digits = [d for d in range(10) if d not in self.used]
        else:
            digits = list(range(10))
            
        for d in digits:
            self.mapping[sym] = d
            if self.unique:
                self.used.add(d)
                
            examples_to_check = self.depth_to_examples[depth]
            self._check_examples_and_continue(examples_to_check, 0, depth)
                
            if self.unique:
                self.used.remove(d)
            del self.mapping[sym]

    def _check_examples_and_continue(self, examples_to_check: List[int], ex_local_idx: int, depth: int) -> None:
        if ex_local_idx == len(examples_to_check):
            self._backtrack(depth + 1)
            return
            
        ex_idx = examples_to_check[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        lv = d0 * 10 + d1
        sa = f"{d0}{d1}"
        rv = d3 * 10 + d4
        sb = f"{d3}{d4}"
        
        expected_res_str = "".join(str(self.mapping[r]) for r in rsyms)
        
        candidates = _all_candidates_with_reversals(lv, rv, sa, sb)
        
        if op_sym in self.op_assign:
            required_op = self.op_assign[op_sym]
            valid = False
            for name, res_str in candidates:
                if name == required_op and res_str == expected_res_str:
                    valid = True
                    break
            if valid:
                self._check_examples_and_continue(examples_to_check, ex_local_idx + 1, depth)
        else:
            possible_ops = []
            for name, res_str in candidates:
                if res_str == expected_res_str:
                    possible_ops.append(name)
                    
            for op_name in possible_ops:
                self.op_assign[op_sym] = op_name
                self._check_examples_and_continue(examples_to_check, ex_local_idx + 1, depth)
                del self.op_assign[op_sym]

    def _compute_query(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return

        d0, d1, d3, d4 = self.mapping[qs0], self.mapping[qs1], self.mapping[qs3], self.mapping[qs4]
        lv = d0 * 10 + d1
        sa = f"{d0}{d1}"
        rv = d3 * 10 + d4
        sb = f"{d3}{d4}"
        
        candidates = _all_candidates_with_reversals(lv, rv, sa, sb)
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
            weight = 1000 - idx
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

df = pd.read_csv("../train.csv")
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
    
    # Check concat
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
    from src.solvers.cryptarithm_solver import CryptarithmSolver
    res = CryptarithmSolver().solve(prompt)
    pred = res["answer"]
    meta = res["metadata"]
    rule_type = meta.get("rule", "backtrack")
    if "non_unique" in meta:
        rule_type += "_nonunique"
    elif "error" in meta:
        rule_type += f"_error ({meta['error']})"
        
    total_evaluated += 1
    is_correct = (pred.lower() == gt.lower())
    if is_correct:
        correct += 1
    print(f"Index {idx:4d} | Rule: {rule_type:<30} | Pred: {repr(pred):<10} | GT: {repr(gt):<10} | Correct: {is_correct}")

print(f"\nAccuracy: {correct}/{total_evaluated} = {correct/total_evaluated*100:.2f}%")
