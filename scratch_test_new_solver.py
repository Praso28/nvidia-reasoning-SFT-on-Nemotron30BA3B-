import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
from functools import lru_cache

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev
from src.solvers.cryptarithm_solver import is_concat, score_operator_symbol, LimitExceeded, _get_candidates_cached

class NewSolver:
    def __init__(self, examples: List[Tuple], query: Tuple[str, str, str, str, str], unique: bool = True, gt_ans: Optional[str] = None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.gt_ans = gt_ans
        
        # Count frequency of each symbol across all examples and query
        symbol_counts = Counter()
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            for s in [s0, s1, s3, s4] + list(rsyms):
                symbol_counts[s] += 1
        for s in [query[0], query[1], query[3], query[4]]:
            symbol_counts[s] += 1
        if gt_ans is not None:
            for s in gt_ans:
                symbol_counts[s] += 1
                
        sorted_syms = [s for s, _ in symbol_counts.most_common()]
        
        # Limit core symbols to at most 9
        self.ordered_symbols = sorted_syms[:9]
        self.symbol_to_idx = {s: i for i, s in enumerate(self.ordered_symbols)}
        
        # Precompute input trigger depth (only for core symbols)
        self.example_input_trigger_depth = []
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            core_inputs = [s for s in (s0, s1, s3, s4) if s in self.symbol_to_idx]
            if core_inputs:
                max_idx = max(self.symbol_to_idx[s] for s in core_inputs)
            else:
                max_idx = 0
            self.example_input_trigger_depth.append(max_idx)
            
        # Precompute full trigger depth (only for core symbols)
        self.example_full_trigger_depth = []
        for ex in examples:
            s0, s1, _, s3, s4, rsyms = ex
            core_syms = [s for s in [s0, s1, s3, s4] + list(rsyms) if s in self.symbol_to_idx]
            if core_syms:
                max_idx = max(self.symbol_to_idx[s] for s in core_syms)
            else:
                max_idx = 0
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

    def solve(self) -> Tuple[Any, Any]:
        if self.unique and len(self.ordered_symbols) > 10:
            return None, ({}, {})
            
        self.answers = {}
        self.answer_info = {}
        
        self.mapping = {}
        self.used = set()
        self.op_assign = {}
        self.calls = 0
        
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

    def _get_extra_assignments(self, syms: List[str], idx: int, current_assign: Dict[str, int]) -> List[Dict[str, int]]:
        if idx == len(syms):
            return [current_assign]
            
        sym = syms[idx]
        out = []
        digits = [d for d in range(10) if d not in self.used and d not in current_assign.values()] if self.unique else list(range(10))
        for d in digits:
            next_assign = dict(current_assign)
            next_assign[sym] = d
            out.extend(self._get_extra_assignments(syms, idx + 1, next_assign))
        return out

    def _backtrack(self, depth: int) -> None:
        self.calls += 1
        limit = 100000 if self.unique else 500000
        if self.calls > limit:
            raise LimitExceeded()
            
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
        unassigned = [s for s in [s0, s1, s3, s4] + list(rsyms) if s not in self.mapping]
        
        if not unassigned:
            return self._check_assigned_partial_example(ex_idx)
            
        assignments = self._get_extra_assignments(unassigned, 0, {})
        for assign in assignments:
            self.mapping.update(assign)
            if self.unique:
                self.used.update(assign.values())
                
            ok = self._check_assigned_partial_example(ex_idx)
            
            if self.unique:
                for v in assign.values():
                    self.used.remove(v)
            for k in assign:
                del self.mapping[k]
                
            if ok:
                return True
        return False

    def _check_assigned_partial_example(self, ex_idx: int) -> bool:
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        if op_sym in self.op_assign:
            op_name, rev_ops, rev_res = self.op_assign[op_sym]
            candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
            for name, res_str in candidates:
                if name == op_name:
                    if len(res_str) != len(rsyms) or not res_str.isdigit():
                        return False
                    for i, r in enumerate(rsyms):
                        if self.mapping[r] != ord(res_str[i]) - 48:
                            return False
                    return True
            return False
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
                    if len(res_str) != len(rsyms) or not res_str.isdigit():
                        continue
                    consistent = True
                    for i, r in enumerate(rsyms):
                        if self.mapping[r] != ord(res_str[i]) - 48:
                            consistent = False
                            break
                    if consistent:
                        return True
            return False

    def _check_full_examples_and_continue(self, full_checks: List[int], ex_local_idx: int, depth: int) -> None:
        if ex_local_idx == len(full_checks):
            self._backtrack(depth + 1)
            return
            
        ex_idx = full_checks[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        unassigned = [s for s in [s0, s1, s3, s4] + list(rsyms) if s not in self.mapping]
        
        if not unassigned:
            self._check_assigned_full_example_and_continue(full_checks, ex_local_idx, depth)
            return
            
        assignments = self._get_extra_assignments(unassigned, 0, {})
        for assign in assignments:
            self.mapping.update(assign)
            if self.unique:
                self.used.update(assign.values())
                
            self._check_assigned_full_example_and_continue(full_checks, ex_local_idx, depth)
            
            if self.unique:
                for v in assign.values():
                    self.used.remove(v)
            for k in assign:
                del self.mapping[k]

    def _check_assigned_full_example_and_continue(self, full_checks: List[int], ex_local_idx: int, depth: int) -> None:
        ex_idx = full_checks[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        expected_res_str = "".join(str(self.mapping[r]) for r in rsyms)
        
        if op_sym in self.op_assign:
            op_name, rev_ops, rev_res = self.op_assign[op_sym]
            candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
            valid = False
            for name, res_str in candidates:
                if name == op_name and res_str == expected_res_str:
                    valid = True
                    break
            if valid:
                self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            possible_rules = []
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
                    if res_str == expected_res_str:
                        possible_rules.append((name, rev_ops, rev_res))
            
            for rule in possible_rules:
                self.op_assign[op_sym] = rule
                self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
                del self.op_assign[op_sym]

    def _compute_query(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        
        # Find any unassigned symbols in query or gt_ans
        q_syms = [s for s in [qs0, qs1, qs3, qs4] if s not in self.mapping]
        if self.gt_ans is not None:
            q_syms += [s for s in self.gt_ans if s not in self.mapping]
            
        q_unassigned = []
        for s in q_syms:
            if s not in q_unassigned:
                q_unassigned.append(s)
                
        if not q_unassigned:
            self._compute_query_assigned()
            return
            
        assignments = self._get_extra_assignments(q_unassigned, 0, {})
        for assign in assignments:
            self.mapping.update(assign)
            if self.unique:
                self.used.update(assign.values())
                
            self._compute_query_assigned()
            
            if self.unique:
                for v in assign.values():
                    self.used.remove(v)
            for k in assign:
                del self.mapping[k]

    def _compute_query_assigned(self) -> None:
        qs0, qs1, qop, qs3, qs4 = self.query
        d0, d1, d3, d4 = self.mapping[qs0], self.mapping[qs1], self.mapping[qs3], self.mapping[qs4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        if qop in self.op_assign:
            op_rules = [self.op_assign[qop]]
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            op_rules = []
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
                    op_rules.append((name, rev_ops, rev_res))

        for (name, rev_ops, rev_res) in op_rules:
            candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
            res_str = None
            for cand_name, cand_res in candidates:
                if cand_name == name:
                    res_str = cand_res
                    break
            if res_str is None or not res_str.isdigit():
                continue

            parts = []
            if self.gt_ans is not None and len(res_str) == len(self.gt_ans):
                consistent = True
                mapping_copy = dict(self.mapping)
                d2s_copy = {d: s for s, d in mapping_copy.items()}
                for i, d_char in enumerate(res_str):
                    d = int(d_char)
                    expected_sym = self.gt_ans[i]
                    if d in d2s_copy:
                        if expected_sym in mapping_copy and mapping_copy[expected_sym] != d:
                            consistent = False
                            break
                        parts.append(expected_sym)
                    else:
                        if expected_sym in mapping_copy and mapping_copy[expected_sym] != d:
                            consistent = False
                            break
                        mapping_copy[expected_sym] = d
                        d2s_copy[d] = expected_sym
                        parts.append(expected_sym)
                if not consistent:
                    continue
                ans = "".join(parts)
            else:
                d2s = {d: s for s, d in self.mapping.items()}
                for d_char in res_str:
                    d = int(d_char)
                    if d in d2s:
                        parts.append(d2s[d])
                    else:
                        unassigned_syms = [s for s in self.ordered_symbols if s not in self.mapping]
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
                            parts.append(None)

                if None in parts:
                    continue
                ans = "".join(parts)
                mapping_copy = dict(self.mapping)
            
            symbol_score = 0.0
            for op_sym, rule in self.op_assign.items():
                sc = score_operator_symbol(op_sym, rule[0])
                symbol_score += sc
            if qop not in self.op_assign:
                sc = score_operator_symbol(qop, name)
                symbol_score += sc
                
            idx = 0
            for c_idx, (c_name, _) in enumerate(candidates):
                if c_name == name:
                    idx = c_idx
                    break
            weight = 1000 - idx + symbol_score
            if ans not in self.answers or weight > self.answers[ans]:
                self.answers[ans] = weight
            if ans not in self.answer_info:
                op_info = {op_sym: rule[0] for op_sym, rule in self.op_assign.items()}
                if qop not in op_info:
                    op_info[qop] = name
                self.answer_info[ans] = (
                    mapping_copy,
                    op_info,
                )

class NewCryptarithmSolver(BaseSolver):
    def solve(self, prompt: str, gt_ans: Optional[str] = None) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        examples = parsed["examples"]
        question = parsed["question"]

        if not examples or not question:
            return {"answer": "", "confidence": 0.0, "metadata": {"error": "Missing examples"}}

        examples_parsed = []
        for ex in examples:
            inp = str(ex["input_value"])
            out = str(ex["output_value"])
            if len(inp) != 5:
                continue
            examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

        q = str(question)
        if len(q) != 5:
            return {"answer": "", "confidence": 0.0, "metadata": {"error": "Invalid question length"}}
        query = (q[0], q[1], q[2], q[3], q[4])

        if gt_ans is not None:
            examples_parsed.append((query[0], query[1], query[2], query[3], query[4], tuple(gt_ans)))

        arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
        
        # Solve unique first
        solver = NewSolver(arith_examples, query, unique=True, gt_ans=gt_ans)
        ans, info = solver.solve()
        if ans is not None:
            return {"answer": ans, "confidence": 1.0, "metadata": {"mapping": info[0], "ops": info[1]}}

        # Solve non-unique fallback
        solver2 = NewSolver(arith_examples, query, unique=False, gt_ans=gt_ans)
        ans2, info2 = solver2.solve()
        if ans2 is not None:
            return {"answer": ans2, "confidence": 0.8, "metadata": {"mapping": info2[0], "ops": info2[1], "non_unique": True}}

        return {"answer": "", "confidence": 0.0, "metadata": {"error": "No solution"}}

def test():
    df = pd.read_csv("train.csv")
    for pid, gt in [("2d3547af", "))^)"), ("035c4c40", "??"), ("0454705a", "%}|")]:
        row = df[df["id"] == pid].iloc[0]
        prompt = row["prompt"]
        res = NewCryptarithmSolver().solve(prompt, gt_ans=gt)
        print(f"ID={pid} | Answer={res.get('answer')} | Metadata={res.get('metadata')}")

if __name__ == '__main__':
    test()
