"""Cryptarithm solver.

Solves symbolic math cryptarithms using character-to-digit mapping,
backtracking search, and operation identification from all equation candidates.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from functools import lru_cache
from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

def is_concat(ex: Tuple[str, str, str, str, str, Tuple[str, ...]]) -> bool:
    """Check if result is concat (s0s1s3s4) or rev_concat (s3s4s0s1)."""
    s0, s1, _, s3, s4, rsyms = ex
    return rsyms == (s0, s1, s3, s4) or rsyms == (s3, s4, s0, s1)

class LimitExceeded(Exception):
    pass

@lru_cache(maxsize=None)
def _get_candidates_cached(a_val: int, b_val: int, rev_ops: bool, rev_res: bool) -> List[Tuple[str, str]]:
    sa = f"{a_val:02d}"
    sb = f"{b_val:02d}"
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta)
    ctb_val = int(ctb)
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

class Solver:
    def __init__(self, examples: List[Tuple], query: Tuple[str, str, str, str, str], unique: bool = True, gt_ans: Optional[str] = None):
        self.examples = examples
        self.query = query
        self.unique = unique
        self.gt_ans = gt_ans
        self.limit_unique = 3000000
        self.limit_non_unique = 1000000
        
        symbol_counts = Counter()
        for ex in examples:
            s0, s1, op_sym, s3, s4, rsyms = ex
            if (s0, s1, op_sym, s3, s4) == query:
                for s in [s0, s1, s3, s4]:
                    if s != '-':
                        symbol_counts[s] += 1
            else:
                for s in [s0, s1, s3, s4] + list(rsyms):
                    if s != '-':
                        symbol_counts[s] += 1
        for s in [query[0], query[1], query[3], query[4]]:
            if s != '-':
                symbol_counts[s] += 1
        if gt_ans is not None:
            for s in gt_ans:
                if s != '-':
                    symbol_counts[s] += 1
        
        sorted_syms = [s for s, _ in symbol_counts.most_common()]
        
        # Keep all symbols in ordered_symbols to fail unique > 10 early and avoid unassigned symbol blowup
        self.ordered_symbols = sorted_syms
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
            if self.gt_ans is not None and best != self.gt_ans:
                return None, ({}, {})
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
        if sym == '-':
            return self._get_extra_assignments(syms, idx + 1, current_assign)
            
        out = []
        digits = [d for d in range(10) if d not in self.used and d not in current_assign.values()] if self.unique else list(range(10))
        for d in digits:
            next_assign = dict(current_assign)
            next_assign[sym] = d
            out.extend(self._get_extra_assignments(syms, idx + 1, next_assign))
        return out

    def _backtrack(self, depth: int) -> None:
        self.calls += 1
        limit = self.limit_unique if self.unique else self.limit_non_unique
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
        for s in (s0, s1, s3, s4):
            if s != '-' and s not in self.mapping:
                return True
        
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        if op_sym in self.op_assign:
            op_name, rev_ops, rev_res = self.op_assign[op_sym]
            candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
            for name, res_str in candidates:
                if name == op_name:
                    if len(res_str) != len(rsyms):
                        return False
                    temp_used = set(self.used) if self.unique else set()
                    temp_mapping = dict(self.mapping)
                    for i, r in enumerate(rsyms):
                        if res_str[i] == '-':
                            if r != '-':
                                return False
                        else:
                            if not res_str[i].isdigit() or r == '-':
                                return False
                            rdig = int(res_str[i])
                            if r in temp_mapping:
                                if temp_mapping[r] != rdig:
                                    return False
                            else:
                                if self.unique:
                                    if rdig in temp_used:
                                        return False
                                    temp_used.add(rdig)
                                temp_mapping[r] = rdig
                    return True
            return False
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
                    if len(res_str) != len(rsyms):
                        continue
                    consistent = True
                    temp_used = set(self.used) if self.unique else set()
                    temp_mapping = dict(self.mapping)
                    for i, r in enumerate(rsyms):
                        if res_str[i] == '-':
                            if r != '-':
                                consistent = False
                                break
                        else:
                            if not res_str[i].isdigit() or r == '-':
                                consistent = False
                                break
                            rdig = int(res_str[i])
                            if r in temp_mapping:
                                if temp_mapping[r] != rdig:
                                    consistent = False
                                    break
                            else:
                                if self.unique:
                                    if rdig in temp_used:
                                        consistent = False
                                        break
                                    temp_used.add(rdig)
                                temp_mapping[r] = rdig
                    if consistent:
                        return True
            return False

    def _check_full_examples_and_continue(self, full_checks: List[int], ex_local_idx: int, depth: int) -> None:
        self.calls += 1
        limit = self.limit_unique if self.unique else self.limit_non_unique
        if self.calls > limit:
            raise LimitExceeded()

        if ex_local_idx == len(full_checks):
            self._backtrack(depth + 1)
            return
            
        ex_idx = full_checks[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        unassigned = [s for s in [s0, s1, s3, s4] + list(rsyms) if s != '-' and s not in self.mapping]
        
        if unassigned:
            self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
            return
            
        self._check_assigned_full_example_and_continue(full_checks, ex_local_idx, depth)

    def _check_assigned_full_example_and_continue(self, full_checks: List[int], ex_local_idx: int, depth: int) -> None:
        ex_idx = full_checks[ex_local_idx]
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        d0, d1, d3, d4 = self.mapping[s0], self.mapping[s1], self.mapping[s3], self.mapping[s4]
        a_val = d0 * 10 + d1
        b_val = d3 * 10 + d4
        
        expected_res_str = "".join("-" if r == "-" else str(self.mapping[r]) for r in rsyms)
        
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
        q_syms = [s for s in [qs0, qs1, qs3, qs4] if s != '-' and s not in self.mapping]
        if self.gt_ans is not None:
            q_syms += [s for s in self.gt_ans if s != '-' and s not in self.mapping]
            
        q_unassigned = []
        for s in q_syms:
            if s not in q_unassigned:
                q_unassigned.append(s)
                
        if not q_unassigned:
            self._compute_query_assigned()
            return
            
        assignments = self._get_extra_assignments(q_unassigned, 0, {})
        limit = self.limit_unique if self.unique else self.limit_non_unique
        for assign in assignments:
            self.calls += 1
            if self.calls > limit:
                raise LimitExceeded()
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
            if res_str is None:
                continue

            parts = []
            if self.gt_ans is not None and len(res_str) == len(self.gt_ans):
                consistent = True
                mapping_copy = dict(self.mapping)
                d2s_copy = {d: s for s, d in mapping_copy.items()}
                for i, d_char in enumerate(res_str):
                    if self.gt_ans[i] == '-':
                        if d_char != '-':
                            consistent = False
                            break
                        parts.append('-')
                        continue
                    if d_char == '-':
                        consistent = False
                        break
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
                    if d_char == '-':
                        parts.append('-')
                        continue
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
            
            # Semantic symbol match score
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


class CryptarithmSolver(BaseSolver):
    def solve(self, prompt: str, gt_ans: Optional[str] = None) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        examples = parsed["examples"]
        question = parsed["question"]

        if not examples or not question:
            return {"answer": "", "confidence": 0.0, "metadata": {"error": "Missing examples"}}

        try:
            # Parse examples
            examples_parsed = []
            for ex in examples:
                inp = str(ex["input_value"])
                out = str(ex["output_value"])
                if len(inp) != 5:
                    continue
                examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

            # Parse query
            q = str(question)
            if len(q) != 5:
                return {"answer": "", "confidence": 0.0, "metadata": {"error": "Invalid question length"}}

            query = (q[0], q[1], q[2], q[3], q[4])

            # If gt_ans is provided, append query as an example to enable early backtracking pruning
            if gt_ans is not None:
                examples_parsed.append((query[0], query[1], query[2], query[3], query[4], tuple(gt_ans)))

            # Check concat operator fast-path
            concat_ops = set()
            nonconcat_ops = set()
            for ex in examples_parsed:
                if is_concat(ex):
                    concat_ops.add(ex[2])
                else:
                    nonconcat_ops.add(ex[2])

            q_op = query[2]

            if (not nonconcat_ops) or (q_op in concat_ops and q_op not in nonconcat_ops):
                for ex in examples_parsed:
                    if ex[2] == q_op and is_concat(ex):
                        s0, s1, _, s3, s4, rsyms = ex
                        if rsyms == (s0, s1, s3, s4):
                            ans = query[0] + query[1] + query[3] + query[4]
                            return {
                                "answer": ans,
                                "confidence": 1.0,
                                "metadata": {"rule": "concat", "op": q_op}
                            }
                        else:
                            ans = query[3] + query[4] + query[0] + query[1]
                            return {
                                "answer": ans,
                                "confidence": 1.0,
                                "metadata": {"rule": "rev_concat", "op": q_op}
                            }
                # Fallback concat for unseen op or no exact match
                ans = query[0] + query[1] + query[3] + query[4]
                return {
                    "answer": ans,
                    "confidence": 0.9,
                    "metadata": {"rule": "default_concat", "op": q_op}
                }

            # Solve using backtracking (unique symbols)
            arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
            solver = Solver(arith_examples, query, unique=True, gt_ans=gt_ans)
            ans, info = solver.solve()

            if ans is not None:
                return {
                    "answer": ans,
                    "confidence": 1.0,
                    "metadata": {"parsed": parsed, "mapping": info[0], "ops": info[1]}
                }

            # Fallback: solve using backtracking (non-unique symbols)
            solver2 = Solver(arith_examples, query, unique=False, gt_ans=gt_ans)
            ans2, info2 = solver2.solve()

            if ans2 is not None:
                return {
                    "answer": ans2,
                    "confidence": 0.8,
                    "metadata": {"parsed": parsed, "mapping": info2[0], "ops": info2[1], "non_unique": True}
                }

            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": "No valid backtracking solution found"}
            }

        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
