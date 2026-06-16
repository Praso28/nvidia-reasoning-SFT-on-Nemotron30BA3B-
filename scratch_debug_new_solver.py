import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Let's import candidates functions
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

class PropagationSolver:
    def __init__(self, examples: List[Tuple], query: Tuple[str, str, str, str, str], unique: bool = True, gt_ans: Optional[str] = None):
        self.examples = examples
        self.query = query
        self.unique = unique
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
        
        self.answers = {}
        self.answer_info = {}
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        self.calls = 0

    def solve(self) -> Tuple[Any, Any]:
        self.calls = 0
        self.answers = {}
        self.answer_info = {}
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        
        # We start by solving the examples recursively
        self._search(0)
        
        if self.answers:
            best = max(self.answers.items(), key=lambda x: x[1])[0]
            return best, self.answer_info[best]
        return None, None

    def _search(self, eq_idx: int) -> None:
        self.calls += 1
        if self.calls > 100000:
            return
            
        if eq_idx == len(self.examples):
            self._solve_query()
            return
            
        # Get current equation
        s0, s1, op_sym, s3, s4, rsyms = self.examples[eq_idx]
        
        # Find first unassigned input symbol
        unassigned = None
        for s in (s0, s1, s3, s4):
            if s not in self.mapping:
                unassigned = s
                break
                
        if unassigned is not None:
            # Try all digits
            digits = [d for d in range(10) if d not in self.used] if self.unique else list(range(10))
            for d in digits:
                self.mapping[unassigned] = d
                if self.unique:
                    self.used.add(d)
                self._search(eq_idx)
                if self.unique:
                    self.used.remove(d)
                del self.mapping[unassigned]
            return
            
        # All inputs are assigned!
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
            if res_str is None or len(res_str) != len(rsyms) or not res_str.isdigit():
                return
                
            # Try to propagate
            temp_mappings = {}
            consistent = True
            for i, r in enumerate(rsyms):
                digit = int(res_str[i])
                if r in self.mapping:
                    if self.mapping[r] != digit:
                        consistent = False
                        break
                else:
                    if self.unique and digit in self.used:
                        consistent = False
                        break
                    temp_mappings[r] = digit
                    self.mapping[r] = digit
                    if self.unique:
                        self.used.add(digit)
                        
            if consistent:
                self._search(eq_idx + 1)
                
            # Undo temp mappings
            for r in temp_mappings:
                if self.unique:
                    self.used.remove(self.mapping[r])
                del self.mapping[r]
        else:
            # Operator not assigned yet. Try all combinations
            for rev_ops, rev_res in reversal_combos:
                candidates = get_candidates(a_val, b_val, rev_ops, rev_res)
                for op_name, res_str in candidates:
                    if len(res_str) != len(rsyms) or not res_str.isdigit():
                        continue
                        
                    # Try to propagate
                    temp_mappings = {}
                    consistent = True
                    for i, r in enumerate(rsyms):
                        digit = int(res_str[i])
                        if r in self.mapping:
                            if self.mapping[r] != digit:
                                consistent = False
                                break
                        else:
                            if self.unique and digit in self.used:
                                consistent = False
                                break
                            temp_mappings[r] = digit
                            self.mapping[r] = digit
                            if self.unique:
                                self.used.add(digit)
                                
                    if consistent:
                        self.op_assign[op_sym] = (op_name, rev_ops, rev_res)
                        self._search(eq_idx + 1)
                        del self.op_assign[op_sym]
                        
                    # Undo temp mappings
                    for r in temp_mappings:
                        if self.unique:
                            self.used.remove(self.mapping[r])
                        del self.mapping[r]

    def _solve_query(self) -> None:
        # Solve the query under current mapping and operator assignments
        qs0, qs1, qop, qs3, qs4 = self.query
        
        # Check if all inputs are assigned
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
            if res_str is None or not res_str.isdigit():
                continue
                
            # If gt_ans is provided, verify it
            if self.gt_ans is not None:
                if len(res_str) != len(self.gt_ans):
                    continue
                # Try to map output
                temp_mappings = {}
                consistent = True
                for i, char_val in enumerate(res_str):
                    digit = int(char_val)
                    expected_sym = self.gt_ans[i]
                    if expected_sym in self.mapping:
                        if self.mapping[expected_sym] != digit:
                            consistent = False
                            break
                    else:
                        if self.unique and digit in self.used:
                            consistent = False
                            break
                        temp_mappings[expected_sym] = digit
                        self.mapping[expected_sym] = digit
                        if self.unique:
                            self.used.add(digit)
                if not consistent:
                    for r in temp_mappings:
                        if self.unique:
                            self.used.remove(self.mapping[r])
                        del self.mapping[r]
                    continue
                    
                # Success
                ans = self.gt_ans
                weight = 1000
                if ans not in self.answers or weight > self.answers[ans]:
                    self.answers[ans] = weight
                    self.answer_info[ans] = (dict(self.mapping), dict(self.op_assign))
                
                # Undo temp mappings
                for r in temp_mappings:
                    if self.unique:
                        self.used.remove(self.mapping[r])
                    del self.mapping[r]
            else:
                # No gt_ans, try to translate res_str to symbols
                parts = []
                d2s = {d: s for s, d in self.mapping.items()}
                temp_mappings = {}
                consistent = True
                for char_val in res_str:
                    digit = int(char_val)
                    if digit in d2s:
                        parts.append(d2s[digit])
                    else:
                        unassigned_syms = [s for s in self.all_symbols if s not in self.mapping]
                        if len(unassigned_syms) > 0:
                            resolved_sym = unassigned_syms[0]
                            self.mapping[resolved_sym] = digit
                            d2s[digit] = resolved_sym
                            temp_mappings[resolved_sym] = digit
                            parts.append(resolved_sym)
                        else:
                            consistent = False
                            break
                if consistent:
                    ans = "".join(parts)
                    weight = 1000
                    if ans not in self.answers or weight > self.answers[ans]:
                        self.answers[ans] = weight
                        self.answer_info[ans] = (dict(self.mapping), dict(self.op_assign))
                
                # Undo temp mappings
                for r in temp_mappings:
                    del self.mapping[r]

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
ids = ["2d3547af", "035c4c40", "0454705a"]

for pid in ids:
    print("\n" + "="*50)
    print(f"Testing ID: {pid}")
    print("="*50)
    row = df[df["id"] == pid].iloc[0]
    prompt = row["prompt"]
    gt_ans = str(row["answer"]).strip()
    
    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]
    
    # Format examples
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
        
    q = str(question)
    query = (q[0], q[1], q[2], q[3], q[4])
    
    for unique in [True, False]:
        print(f"\nTrying with unique={unique}...")
        solver = PropagationSolver(examples_parsed, query, unique=unique, gt_ans=gt_ans)
        ans, info = solver.solve()
        print(f"Result: {ans} (calls: {solver.calls})")
        if ans:
            print("Mapping:", info[0])
            print("Ops:", info[1])
            break
