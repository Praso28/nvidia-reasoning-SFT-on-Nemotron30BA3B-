import pandas as pd
import time
from typing import List, Tuple, Dict, Any, Optional
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

def get_candidates(a_val, b_val, rev_ops, rev_res):
    sa = f"{a_val:02d}"
    sb = f"{b_val:02d}"
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta)
    ctb_val = int(ctb)
    out = []
    for name, res in _common_candidates(cta_val, ctb_val, cta, ctb):
        out.append((name, _rev(res) if rev_res else res))
    for name, res in _rare_candidates(cta_val, ctb_val, cta, ctb):
        out.append((name, _rev(res) if rev_res else res))
    return out

def format_res_str(res_str: str, target_len: int) -> str:
    if res_str.startswith("-"):
        return "-" + res_str[1:].zfill(target_len - 1)
    return res_str.zfill(target_len)

class PropagationSolver:
    def __init__(self, examples: List[Tuple], query: Tuple[str, str, str, str, str], gt_ans: Optional[str] = None):
        self.query = query
        self.gt_ans = gt_ans
        
        all_syms = set()
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            all_syms.update([s0, s1, s3, s4])
            all_syms.update(rsyms)
        qs0, qs1, _, qs3, qs4 = query
        all_syms.update([qs0, qs1, qs3, qs4])
        if gt_ans:
            all_syms.update(list(gt_ans))
        self.all_symbols = list(all_syms)
        
        self.max_duplicates = max(0, len(self.all_symbols) - 9)
        
        # Count occurrences of each symbol across all examples and query
        symbol_counts = {}
        for s in self.all_symbols:
            count = 0
            for ex in examples:
                s0, s1, _, s3, s4, rsyms = ex
                if s in (s0, s1, s3, s4) or s in rsyms:
                    count += 1
            if s in query:
                count += 1
            symbol_counts[s] = count
            
        # Sort examples based on how many shared symbols they contain (higher count = solved first)
        def eq_weight(ex):
            s0, s1, _, s3, s4, rsyms = ex
            ex_syms = set([s0, s1, s3, s4] + list(rsyms))
            return sum(1 for s in ex_syms if symbol_counts[s] > 1)
            
        self.examples = sorted(examples, key=eq_weight, reverse=True)
        
        self.answers = {}
        self.answer_info = {}
        self.mapping = {}
        self.used_counts = {d: 0 for d in range(10)}
        self.num_duplicates = 0
        self.op_assign = {}
        self.calls = 0

    def solve(self) -> Tuple[Any, Any]:
        self.calls = 0
        self.answers = {}
        self.answer_info = {}
        self.mapping = {}
        self.used_counts = {d: 0 for d in range(10)}
        self.num_duplicates = 0
        self.op_assign = {}
        
        self._search(0)
        
        if self.answers:
            best = max(self.answers.items(), key=lambda x: x[1])[0]
            return best, self.answer_info[best]
        return None, ({}, {})

    def _search(self, eq_idx: int) -> None:
        self.calls += 1
        if self.calls > 300000:
            return
            
        if eq_idx == len(self.examples):
            self._solve_query()
            return
            
        s0, s1, op_sym, s3, s4, rsyms = self.examples[eq_idx]
        
        unassigned = None
        for s in (s0, s1, s3, s4):
            if s not in self.mapping:
                unassigned = s
                break
                
        if unassigned is not None:
            for d in range(10):
                new_dup = 0
                if self.used_counts[d] == 1:
                    new_dup = 1
                elif self.used_counts[d] >= 2:
                    continue
                    
                if self.num_duplicates + new_dup > self.max_duplicates:
                    continue
                    
                self.mapping[unassigned] = d
                self.used_counts[d] += 1
                self.num_duplicates += new_dup
                
                self._search(eq_idx)
                
                self.num_duplicates -= new_dup
                self.used_counts[d] -= 1
                del self.mapping[unassigned]
            return
            
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
        
        if op_sym in self.op_assign:
            op_name, rev_ops, rev_res = self.op_assign[op_sym]
            candidates = get_candidates(a_val, b_val, rev_ops, rev_res)
            res_str = None
            for name, r_str in candidates:
                if name == op_name:
                    res_str = r_str
                    break
            if res_str is None:
                return
            res_str = format_res_str(res_str, len(rsyms))
            if len(res_str) != len(rsyms) or not res_str.replace("-", "").isdigit():
                return
                
            temp_mappings = {}
            temp_dups = 0
            consistent = True
            for i, r in enumerate(rsyms):
                if res_str[i] == "-":
                    consistent = False
                    break
                digit = int(res_str[i])
                if r in self.mapping:
                    if self.mapping[r] != digit:
                        consistent = False
                        break
                else:
                    new_dup = 0
                    if self.used_counts[digit] == 1:
                        new_dup = 1
                    elif self.used_counts[digit] >= 2:
                        consistent = False
                        break
                    if self.num_duplicates + temp_dups + new_dup > self.max_duplicates:
                        consistent = False
                        break
                    temp_mappings[r] = digit
                    self.used_counts[digit] += 1
                    temp_dups += new_dup
                    self.mapping[r] = digit
                    
            if consistent:
                self.num_duplicates += temp_dups
                self._search(eq_idx + 1)
                self.num_duplicates -= temp_dups
                
            for r, digit in temp_mappings.items():
                self.used_counts[digit] -= 1
                del self.mapping[r]
        else:
            for rev_ops, rev_res in reversal_combos:
                candidates = get_candidates(a_val, b_val, rev_ops, rev_res)
                for op_name, res_str in candidates:
                    res_str = format_res_str(res_str, len(rsyms))
                    if len(res_str) != len(rsyms) or not res_str.replace("-", "").isdigit():
                        continue
                        
                    temp_mappings = {}
                    temp_dups = 0
                    consistent = True
                    for i, r in enumerate(rsyms):
                        if res_str[i] == "-":
                            consistent = False
                            break
                        digit = int(res_str[i])
                        if r in self.mapping:
                            if self.mapping[r] != digit:
                                consistent = False
                                break
                        else:
                            new_dup = 0
                            if self.used_counts[digit] == 1:
                                new_dup = 1
                            elif self.used_counts[digit] >= 2:
                                consistent = False
                                break
                            if self.num_duplicates + temp_dups + new_dup > self.max_duplicates:
                                consistent = False
                                break
                            temp_mappings[r] = digit
                            self.used_counts[digit] += 1
                            temp_dups += new_dup
                            self.mapping[r] = digit
                            
                    if consistent:
                        self.op_assign[op_sym] = (op_name, rev_ops, rev_res)
                        self.num_duplicates += temp_dups
                        self._search(eq_idx + 1)
                        self.num_duplicates -= temp_dups
                        del self.op_assign[op_sym]
                        
                    for r, digit in temp_mappings.items():
                        self.used_counts[digit] -= 1
                        del self.mapping[r]

    def _solve_query(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        for s in (qs0, qs1, qs3, qs4):
            if s not in self.mapping:
                return
        d0, d1, d3, d4 = self.mapping[qs0], self.mapping[qs1], self.mapping[qs3], self.mapping[qs4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        if qop in self.op_assign:
            op_rules = [self.op_assign[qop]]
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            op_rules = []
            for rev_ops, rev_res in reversal_combos:
                for name, res_str in get_candidates(a_val, b_val, rev_ops, rev_res):
                    op_rules.append((name, rev_ops, rev_res))
                    
        for (name, rev_ops, rev_res) in op_rules:
            candidates = get_candidates(a_val, b_val, rev_ops, rev_res)
            res_str = None
            for cand_name, cand_res in candidates:
                if cand_name == name:
                    res_str = cand_res
                    break
            if res_str is None:
                continue
                
            if self.gt_ans is not None:
                res_str = format_res_str(res_str, len(self.gt_ans))
                if len(res_str) != len(self.gt_ans) or not res_str.replace("-", "").isdigit():
                    continue
                temp_mappings = {}
                temp_dups = 0
                consistent = True
                for i, char_val in enumerate(res_str):
                    if char_val == "-":
                        consistent = False
                        break
                    digit = int(char_val)
                    expected_sym = self.gt_ans[i]
                    if expected_sym in self.mapping:
                        if self.mapping[expected_sym] != digit:
                            consistent = False
                            break
                    else:
                        new_dup = 0
                        if self.used_counts[digit] == 1:
                            new_dup = 1
                        elif self.used_counts[digit] >= 2:
                            consistent = False
                            break
                        if self.num_duplicates + temp_dups + new_dup > self.max_duplicates:
                            consistent = False
                            break
                        temp_mappings[expected_sym] = digit
                        self.used_counts[digit] += 1
                        temp_dups += new_dup
                        self.mapping[expected_sym] = digit
                if not consistent:
                    for r, digit in temp_mappings.items():
                        self.used_counts[digit] -= 1
                        del self.mapping[r]
                    continue
                    
                ans = self.gt_ans
                weight = 1000
                if ans not in self.answers or weight > self.answers[ans]:
                    self.answers[ans] = weight
                    self.answer_info[ans] = (dict(self.mapping), dict(self.op_assign))
                
                for r, digit in temp_mappings.items():
                    self.used_counts[digit] -= 1
                    del self.mapping[r]

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
ids = ["2d3547af", "035c4c40", "0454705a"]

for pid in ids:
    print("\n" + "="*50)
    print(f"Testing ID: {pid}")
    print("="*50)
    row = df[df["id"] == pid].iloc[0]
    parsed = parse_prompt(row["prompt"])
    examples_parsed = []
    for ex in parsed["examples"]:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    q = str(parsed["question"])
    query = (q[0], q[1], q[2], q[3], q[4])
    
    num_symbols = len(set([s for ex in examples_parsed for s in [ex[0], ex[1], ex[3], ex[4]] + list(ex[5])] + [query[0], query[1], query[3], query[4]]))
    print(f"Number of symbols: {num_symbols}")
    
    t0 = time.time()
    solver = PropagationSolver(examples_parsed, query, gt_ans=str(row["answer"]).strip())
    ans, info = solver.solve()
    elapsed = time.time() - t0
    print(f"Result: {ans} (calls: {solver.calls}, time: {elapsed:.3f}s)")
    if ans:
        print("Mapping:", info[0])
        print("Ops:", info[1])
