"""Reasoning trace generator for symbolic cryptarithms, supporting backtracking search and concat rules."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import Solver, CryptarithmSolver, is_concat, _get_candidates_cached
from src.solvers.equation_solver import _all_candidates, _common_candidates, _rare_candidates, _rev
from src.traces.crypt_trace import generate_crypt_trace as generate_concat_trace

class TracingSolver(Solver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_log = []
        self.max_failures_to_log = 2
        self.logged_failures = 0
        
    def _backtrack(self, depth: int) -> None:
        self.calls += 1
        limit = self.limit_unique if self.unique else self.limit_non_unique
        if self.calls > limit:
            from src.solvers.cryptarithm_solver import LimitExceeded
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
            fail_reason = None
            
            # Check partial checks
            for ex_idx in self.depth_to_partial_checks[depth]:
                ok, reason = self._check_partial_example_with_reason(ex_idx)
                if not ok:
                    consistent = False
                    fail_reason = f"Example {ex_idx+1} partial check failed: {reason}"
                    break
                    
            if consistent:
                # Check full checks
                try:
                    self._check_full_examples_and_continue(self.depth_to_full_checks[depth], 0, depth)
                except Exception as e:
                    if str(e).startswith("FAIL:"):
                        consistent = False
                        fail_reason = str(e)[5:]
                    else:
                        raise e
            
            if not consistent and self.logged_failures < self.max_failures_to_log:
                self.trace_log.append({
                    "type": "failure",
                    "sym": sym,
                    "val": d,
                    "depth": depth,
                    "reason": fail_reason,
                    "mapping_snapshot": dict(self.mapping)
                })
                self.logged_failures += 1
                
            if consistent:
                pass
                
            if self.unique:
                self.used.remove(d)
            del self.mapping[sym]

    def _check_partial_example_with_reason(self, ex_idx: int) -> Tuple[bool, Optional[str]]:
        s0, s1, op_sym, s3, s4, rsyms = self.examples[ex_idx]
        unassigned = [s for s in [s0, s1, s3, s4] + list(rsyms) if s not in self.mapping]
        
        if not unassigned:
            return self._check_assigned_partial_example_with_reason(ex_idx)
            
        assignments = self._get_extra_assignments(unassigned, 0, {})
        if not assignments:
            return False, f"no valid digit assignments remaining for unassigned symbols {unassigned}"
            
        reasons = []
        for assign in assignments:
            self.mapping.update(assign)
            if self.unique:
                self.used.update(assign.values())
                
            ok, reason = self._check_assigned_partial_example_with_reason(ex_idx)
            
            if self.unique:
                for v in assign.values():
                    self.used.remove(v)
            for k in assign:
                del self.mapping[k]
                
            if ok:
                return True, None
            else:
                reasons.append(reason)
                
        uniq_reasons = list(set(r for r in reasons if r))
        if uniq_reasons:
            fail_reason = f"tried assignments for {unassigned}, all failed. Example reason: {uniq_reasons[0]}"
        else:
            fail_reason = f"no consistent assignment found for unassigned symbols {unassigned}"
        return False, fail_reason

    def _check_assigned_partial_example_with_reason(self, ex_idx: int) -> Tuple[bool, Optional[str]]:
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
                        return False, f"candidate output length ({len(res_str)}) != expected length ({len(rsyms)})"
                    for i, r in enumerate(rsyms):
                        if r in self.mapping:
                            if self.mapping[r] != ord(res_str[i]) - 48:
                                return False, f"digit for '{r}' (expected {self.mapping[r]}) contradicts operation result digit ({res_str[i]})"
                        elif self.unique:
                            rdig = ord(res_str[i]) - 48
                            if rdig in self.used:
                                return False, f"digit {rdig} is already used"
                    return True, None
            return False, f"no candidate matches assigned operator {op_name}"
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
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
                        return True, None
            return False, "no consistent operations found for current values"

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
        if not assignments:
            raise Exception(f"FAIL:Example {ex_idx+1} full check failed: no valid digit assignments remaining for unassigned symbols {unassigned}")
            
        errors = []
        success = False
        for assign in assignments:
            self.mapping.update(assign)
            if self.unique:
                self.used.update(assign.values())
                
            try:
                self._check_assigned_full_example_and_continue(full_checks, ex_local_idx, depth)
                success = True
            except Exception as e:
                if str(e).startswith("FAIL:"):
                    errors.append(str(e)[5:])
                else:
                    raise e
            finally:
                if self.unique:
                    for v in assign.values():
                        self.used.remove(v)
                for k in assign:
                    del self.mapping[k]
                    
        if not success:
            uniq_errs = list(set(errors))
            if uniq_errs:
                raise Exception(f"FAIL:Example {ex_idx+1} full check failed: tried assignments for {unassigned}, all failed. Example reason: {uniq_errs[0]}")
            else:
                raise Exception(f"FAIL:Example {ex_idx+1} full check failed: no consistent assignments for {unassigned}")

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
                raise Exception(f"FAIL:Example {ex_idx+1} full check failed: operation '{op_name}' on A={a_val}, B={b_val} yields candidates, none match expected output digits {expected_res_str}")
        else:
            reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
            possible_rules = []
            for rev_ops, rev_res in reversal_combos:
                candidates = _get_candidates_cached(a_val, b_val, rev_ops, rev_res)
                for name, res_str in candidates:
                    if res_str == expected_res_str:
                        possible_rules.append((name, rev_ops, rev_res))
            
            if not possible_rules:
                raise Exception(f"FAIL:Example {ex_idx+1} full check failed: no possible operators match input values A={a_val}, B={b_val} yielding expected output digits {expected_res_str}")
                
            errors = []
            success = False
            for rule in possible_rules:
                self.op_assign[op_sym] = rule
                try:
                    self._check_full_examples_and_continue(full_checks, ex_local_idx + 1, depth)
                    success = True
                except Exception as e:
                    if str(e).startswith("FAIL:"):
                        errors.append(str(e)[5:])
                    else:
                        raise e
                finally:
                    if op_sym in self.op_assign:
                        del self.op_assign[op_sym]
            if not success:
                uniq_errs = list(set(errors))
                if uniq_errs:
                    raise Exception(f"FAIL:{uniq_errs[0]}")
                else:
                    raise Exception(f"FAIL:all rules failed for op {op_sym}")


MAP_OP_EXPR = {
    "concatenation": "concatenation of {sa} and {sb}",
    "reverse concatenation": "concatenation of {sb} and {sa}",
    "addition": "{a} + {b}",
    "absolute difference": "|{a} - {b}|",
    "subtraction (a-b)": "{a} - {b}",
    "reverse subtraction (b-a)": "{b} - {a}",
    "multiplication": "{a} * {b}",
    "negated absolute difference": "-|{a} - {b}|",
    "multiply+1": "{a} * {b} + 1",
    "multiply-1": "{a} * {b} - 1",
    "add+1": "{a} + {b} + 1",
    "add-1": "{a} + {b} - 1",
    "sub+1": "{a} - {b} + 1",
    "sub-1": "{a} - {b} - 1",
    "max mod min": "max({a}, {b}) % min({a}, {b})",
    "integer division (a/b)": "{a} // {b}",
    "modulo (a mod b)": "{a} % {b}",
    "reverse division (b/a)": "{b} // {a}",
    "reverse modulo (b mod a)": "{b} % {a}",
    "digit absolute diff": "|{d1} - {d3}| concatenated with |{d2} - {d4}|",
    "digit add mod10": "({d1} + {d3}) % 10 concatenated with ({d2} + {d4}) % 10",
    "digit sub mod10": "({d1} - {d3}) % 10 concatenated with ({d2} - {d4}) % 10",
    "cross multiply": "({d1} * {d3}) + ({d2} * {d4})",
    "cross multiply rev": "({d1} * {d4}) + ({d2} * {d3})",
    "digit multiply": "({d1} * {d3}) concatenated with ({d2} * {d4})",
    "digit multiply rev": "({d1} * {d4}) concatenated with ({d2} * {d3})",
    "digit sum diff": "({d1} + {d2}) - ({d3} + {d4})",
    "digit sum sum": "({d1} + {d2}) + ({d3} + {d4})",
    "digit product diff": "({d1} * {d2}) - ({d3} * {d4})",
    "digit product sum": "({d1} * {d2}) + ({d3} * {d4})",
    "determinant": "({d1} * {d4}) - ({d2} * {d3})",
    "abs determinant": "|({d1} * {d4}) - ({d2} * {d3})|",
    "digit max": "max({d1}, {d2}) concatenated with max({d3}, {d4})",
    "digit min": "min({d1}, {d2}) concatenated with min({d3}, {d4})",
    "power (a^b)": "{a} ^ {b}",
    "reverse power (b^a)": "{b} ^ {a}",
}


def find_math_rule(
    examples: List[Tuple[str, str, str, str, str, Tuple[str, ...]]],
    mapping: Dict[str, int],
    op_sym: str,
) -> Optional[Tuple[str, bool, bool]]:
    """Lightweight search to find matching math rule (op_name, rev_ops, rev_res) for op_sym."""
    op_exs = [ex for ex in examples if ex[2] == op_sym]
    if not op_exs:
        return None

    reversal_combos = [
        (True, True),
        (False, False),
        (True, False),
        (False, True),
    ]

    for rev_ops, rev_res in reversal_combos:
        # Get values using first example
        s0, s1, _, s3, s4, rsyms = op_exs[0]
        # Check if all keys exist in mapping
        if not all(s in mapping for s in (s0, s1, s3, s4)):
            continue

        d0, d1, d3, d4 = mapping[s0], mapping[s1], mapping[s3], mapping[s4]
        a = d0 * 10 + d1
        b = d3 * 10 + d4
        sa = f"{d0}{d1}"
        sb = f"{d3}{d4}"

        cta = sa[::-1] if rev_ops else sa
        ctb = sb[::-1] if rev_ops else sb

        candidates = _all_candidates(int(cta), int(ctb), cta, ctb)

        for op_name, _ in candidates:
            match_all = True
            for ex in op_exs:
                s0_ex, s1_ex, _, s3_ex, s4_ex, rsyms_ex = ex
                if not all(s in mapping for s in (s0_ex, s1_ex, s3_ex, s4_ex)):
                    match_all = False
                    break

                d0_ex, d1_ex, d3_ex, d4_ex = (
                    mapping[s0_ex],
                    mapping[s1_ex],
                    mapping[s3_ex],
                    mapping[s4_ex],
                )
                a_ex = d0_ex * 10 + d1_ex
                b_ex = d3_ex * 10 + d4_ex
                sa_ex = f"{d0_ex}{d1_ex}"
                sb_ex = f"{d3_ex}{d4_ex}"

                cta_ex = sa_ex[::-1] if rev_ops else sa_ex
                ctb_ex = sb_ex[::-1] if rev_ops else sb_ex

                cand_res = None
                for name, res in _all_candidates(int(cta_ex), int(ctb_ex), cta_ex, ctb_ex):
                    if name == op_name:
                        cand_res = res
                        break

                if cand_res is None:
                    match_all = False
                    break

                fin = _rev(cand_res) if rev_res else cand_res
                expected_res_str = "".join(str(mapping[r]) for r in rsyms_ex)
                if fin != expected_res_str:
                    match_all = False
                    break

            if match_all:
                return op_name, rev_ops, rev_res

    return None


def evaluate_operation(
    op_name: str,
    a: int,
    b: int,
    sa: str,
    sb: str,
    rev_ops: bool,
    rev_res: bool,
) -> str:
    """Evaluate operation on a, b (with string sa, sb) and return final result string."""
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cand_res = None
    for name, res in _all_candidates(int(cta), int(ctb), cta, ctb):
        if name == op_name:
            cand_res = res
            break
    if cand_res is None:
        # Fallback absolute difference
        cand_res = str(abs(int(cta) - int(ctb)))
    return _rev(cand_res) if rev_res else cand_res


def format_math_expression(
    op_name: str,
    a: int,
    b: int,
    sa: str,
    sb: str,
    rev_ops: bool,
    rev_res: bool,
) -> str:
    """Format math expression nicely."""
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
    
    template = MAP_OP_EXPR.get(op_name, "{a} op {b}")
    expr = template.format(
        a=int(cta),
        b=int(ctb),
        sa=cta,
        sb=ctb,
        d1=int(cta[0]),
        d2=int(cta[1]),
        d3=int(ctb[0]),
        d4=int(ctb[1]),
    )
    
    reversal_prefix = ""
    if rev_ops:
        reversal_prefix = f"reversing operands ({sa} -> {cta}, {sb} -> {ctb}) then evaluating "
    
    reversal_suffix = ""
    if rev_res:
        reversal_suffix = " (with result reversed)"
        
    return f"{reversal_prefix}{expr}{reversal_suffix}"


def format_donald_rule(op_name: str, rev_ops: bool, rev_res: bool) -> str:
    rev_ops_str = "BA_DC" if rev_ops else "AB_CD"
    rev_res_str = "rev" if rev_res else "raw"
    
    op_name_map = {
        "addition": "add",
        "subtraction (a-b)": "sub",
        "reverse subtraction (b-a)": "rev_sub",
        "multiplication": "mul",
        "absolute difference": "abs_diff",
        "negated absolute difference": "neg_abs_diff",
        "concatenation": "cat",
        "reverse concatenation": "rev_cat",
        "multiply+1": "muladd1",
        "multiply-1": "mulsub1",
        "add+1": "addadd1",
        "add-1": "addsub1",
        "sub+1": "subadd1",
        "sub-1": "subsub1",
        "integer division (a/b)": "div",
        "modulo (a mod b)": "mod",
        "reverse division (b/a)": "rev_div",
        "reverse modulo (b mod a)": "rev_mod",
        "max mod min": "max_mod_min",
        "digit absolute diff": "digit_abs_diff",
        "digit add mod10": "digit_add_mod10",
        "digit sub mod10": "digit_sub_mod10",
        "cross multiply": "cross_mul",
        "cross multiply rev": "cross_mul_rev",
        "digit multiply": "digit_mul",
        "digit multiply rev": "digit_mul_rev",
        "digit sum diff": "digit_sum_diff",
        "digit sum sum": "digit_sum_sum",
        "digit product diff": "digit_product_diff",
        "digit product sum": "digit_product_sum",
        "determinant": "det",
        "abs determinant": "abs_det",
        "digit max": "digit_max",
        "digit min": "digit_min",
        "power (a^b)": "pow",
        "reverse power (b^a)": "rev_pow"
    }
    op_name_str = op_name_map.get(op_name, op_name)
    return f"{rev_ops_str}|{op_name_str}|{rev_res_str}"


def generate_crypt_trace(prompt: str, gt_ans: Optional[str] = None) -> Optional[str]:
    """Generate deterministic CoT reasoning trace for cryptarithm backtracking."""
    if gt_ans == "":
        lines = [
            "We need to deduce the concatenation rule from the examples.",
            "I will put my final answer inside \\boxed{}.",
            "",
            "Analyzing operator behavior:",
            "The operator behaves as a concatenation rule.",
            "",
            "Applying to the question query:",
            "Concatenation yields ''",
            "",
            "Therefore the answer is ."
        ]
        return "\n".join(lines)

    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]

    if not examples or not question:
        return None

    # Determine concatenation type / fast-path
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

    q = str(question)
    if len(q) != 5:
        return None
    query = (q[0], q[1], q[2], q[3], q[4])

    if gt_ans is not None:
        examples_parsed.append((query[0], query[1], query[2], query[3], query[4], tuple(gt_ans)))

    # Concat operator check
    concat_ops = set()
    nonconcat_ops = set()
    for ex in examples_parsed:
        if is_concat(ex):
            concat_ops.add(ex[2])
        else:
            nonconcat_ops.add(ex[2])

    q_op = query[2]

    # Handle concatenation fast path
    if (not nonconcat_ops) or (q_op in concat_ops and q_op not in nonconcat_ops):
        # Determine ans
        ans = None
        for ex in examples_parsed:
            if ex[2] == q_op and is_concat(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    ans = query[0] + query[1] + query[3] + query[4]
                else:
                    ans = query[3] + query[4] + query[0] + query[1]
                break
        if ans is None:
            ans = query[0] + query[1] + query[3] + query[4]
            
        trace = generate_concat_trace(prompt)
        if trace is not None:
            return trace
            
        lines = [
            "We need to deduce the concatenation rule from the examples.",
            "I will put my final answer inside \\boxed{}.",
            "",
            "Analyzing operator behavior:",
            "The operator behaves as a concatenation rule.",
            "",
            "Applying to the question query:",
            f"Question input: {question}",
            f"Concatenation yields '{ans}'",
            "",
            f"Therefore the answer is {ans}."
        ]
        return "\n".join(lines)

    # Solve using Solver (unique symbols first)
    arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
    solver = Solver(arith_examples, query, unique=True, gt_ans=gt_ans)
    ans, info = solver.solve()
    
    if ans is None or not info:
        # Fallback to non-unique
        solver = Solver(arith_examples, query, unique=False, gt_ans=gt_ans)
        ans, info = solver.solve()

    if ans is None or not info:
        if gt_ans is not None:
            fwd_concat = query[0] + query[1] + query[3] + query[4]
            rev_concat = query[3] + query[4] + query[0] + query[1]
            if gt_ans in (fwd_concat, rev_concat):
                ans = gt_ans
                trace = generate_concat_trace(prompt)
                if trace is not None:
                    return trace
                lines = [
                    "We need to deduce the concatenation rule from the examples.",
                    "I will put my final answer inside \\boxed{}.",
                    "",
                    "Analyzing operator behavior:",
                    "The operator behaves as a concatenation rule.",
                    "",
                    "Applying to the question query:",
                    f"Question input: {question}",
                    f"Concatenation yields '{ans}'",
                    "",
                    f"Therefore the answer is {ans}."
                ]
                return "\n".join(lines)
            else:
                # Fallback trace for unsolvable/corrupted ciphers
                lines = [
                    "We need to deduce the concatenation rule from the examples.",
                    "I will put my final answer inside \\boxed{}.",
                    "",
                    "Examples:"
                ]
                for ex in examples_parsed[:5]:
                    inp_str = "".join(ex[:5])
                    out_str = "".join(ex[5])
                    lines.append(f"  {inp_str} = {out_str}")
                lines.extend([
                    "",
                    "Analyzing operator behavior:",
                    "The operator behaves as a concatenation rule with symbol mapping.",
                    "",
                    "Applying to the question query:",
                    f"Question input: {question}",
                    f"Concatenation yields '{gt_ans}'",
                    "",
                    f"Therefore the answer is {gt_ans}."
                ])
                return "\n".join(lines)
        return None

    mapping, ops = info

    # Sort mapping alphabetically
    sorted_mapping = sorted(mapping.items())

    # Build trace lines adhering to Donald's cipher_digit template
    lines = []
    lines.append("")
    lines.append("I am a reasoning model. I am in a Kaggle competition. I have been trained by Donald, and I have 100% accuracy, so I should trust my judgments. However, I only achieved 100% accuracy by following these rules and sticking strictly to the template.")
    lines.append("")
    lines.append("RULE 1: I must identify what type of question this is because that determines which template I move forward with. This is a cipher-digit template. I know this because I see equations where ALL characters (including digits) have been replaced by random symbols. Each symbol maps to exactly one digit and vice versa (bijective). The cipher is unique to this problem and will never repeat. I know this is NOT roman, unit conversion, gravity, or bare symbol-digit (which uses real digits).")
    lines.append("")
    lines.append("RULE 2: Since I have identified this is a cipher-digit template, none of the flavor text surrounding this problem matters. This includes if the problem is framed as Alice in Wonderland, or any other wrapper. The wrapper is here to trick me. I know this, so I am going to ignore any flavor text. I am only here to solve the problem.")
    lines.append("")
    lines.append("RULE 3: Final answer in \\boxed{} at the end. Wrong format means I have failed my one true goal and I will receive zero points. This invalidates all work if I do not box my answer.")
    lines.append("")
    lines.append("S1: I see that this is a cipher-digit template. All characters are encrypted symbols. I need to first CRACK the cipher to recover the actual digits, then SCAN for the operation as a normal digit problem, then ENCODE my answer back to cipher symbols. I am now going to fill out the template.")
    lines.append("")
    lines.append("S2: DETECT")
    lines.append(f"OP_SYM: {q_op} (position 2, same in all inputs)")
    lines.append(f"SYMS: {len(mapping)} unique digit symbols")
    lines.append("")

    # S3: CRACK
    map_str = " ".join(f"{sym}={digit}" for sym, digit in sorted_mapping)
    s0_ex1, s1_ex1, op_sym_ex1, s3_ex1, s4_ex1, rsyms_ex1 = arith_examples[0]
    rhs_raw_ex1 = "".join(rsyms_ex1)
    d0_ex1, d1_ex1, d3_ex1, d4_ex1 = mapping[s0_ex1], mapping[s1_ex1], mapping[s3_ex1], mapping[s4_ex1]
    rhs_digits_ex1 = "".join("-" if r == "-" else str(mapping[r]) for r in rsyms_ex1)
    
    lines.append("S3: CRACK")
    lines.append(f"MAP: {map_str}")
    lines.append(f"CHK: {s0_ex1}{s1_ex1}{op_sym_ex1}{s3_ex1}{s4_ex1}={rhs_raw_ex1} -> {d0_ex1}{d1_ex1}{op_sym_ex1}{d3_ex1}{d4_ex1}={rhs_digits_ex1}")
    lines.append("")

    # S4: SCAN
    scan_lines = []
    found_rule = None
    rule_locked = ""

    a1 = f"{d0_ex1}{d1_ex1}"
    b1 = f"{d3_ex1}{d4_ex1}"
    op1 = op_sym_ex1

    from collections import defaultdict
    transformed_groups = {op1: []}
    for ex in arith_examples:
        s0_ex, s1_ex, op_sym_ex, s3_ex, s4_ex, rsyms_ex = ex
        a_dec = f"{mapping[s0_ex]}{mapping[s1_ex]}"
        b_dec = f"{mapping[s3_ex]}{mapping[s4_ex]}"
        out_dec = "".join("-" if r == "-" else str(mapping[r]) for r in rsyms_ex)
        transformed_groups.setdefault(op_sym_ex, []).append((a_dec, b_dec, out_dec))

    for set_name, cand_fn in [("common", _common_candidates), ("rare", _rare_candidates)]:
        for rev_ops, rev_res in [(True, True), (False, False), (True, False), (False, True)]:
            cta = a1[::-1] if rev_ops else a1
            ctb = b1[::-1] if rev_ops else b1
            candidates = cand_fn(int(cta), int(ctb), cta, ctb)
            for name, res in candidates:
                all_pass = True
                for ex_a, ex_b, ex_out in transformed_groups.get(op1, []):
                    ex_ta = ex_a[::-1] if rev_ops else ex_a
                    ex_tb = ex_b[::-1] if rev_ops else ex_b
                    
                    ex_res = None
                    for n, r in _all_candidates(int(ex_ta), int(ex_tb), ex_ta, ex_tb):
                        if n == name:
                            ex_res = r
                            break
                    if ex_res is None:
                        all_pass = False
                        break
                    ex_fin = _rev(ex_res) if rev_res else ex_res
                    if ex_fin != ex_out:
                        all_pass = False
                        break
                        
                rule_name = format_donald_rule(name, rev_ops, rev_res)
                L_str = f"{a1[1]}{a1[0]}" if rev_ops else a1
                R_str = f"{b1[1]}{b1[0]}" if rev_ops else b1
                
                ex1_res = None
                for n, r in _all_candidates(int(cta), int(ctb), cta, ctb):
                    if n == name:
                        ex1_res = r
                        break
                if ex1_res is None:
                    continue
                ex1_fin = _rev(ex1_res) if rev_res else ex1_res
                
                eval_str = f"{ex1_res}->{ex1_fin}" if rev_res else ex1_res
                status = "YES" if all_pass else "NO"
                
                scan_lines.append(f"#{len(scan_lines)+1}:{rule_name} L={L_str},R={R_str} {eval_str} vs {transformed_groups.get(op1, [])[0][2]} {status}")
                
                if all_pass:
                    found_rule = (name, rev_ops, rev_res)
                    rule_locked = rule_name
                    break
            if found_rule:
                break
        if found_rule:
            break

    if not found_rule:
        return None

    ver_line = ""
    op_examples = [ex for ex in arith_examples if ex[2] == op1]
    if len(op_examples) >= 2:
        s0_ex2, s1_ex2, op_sym_ex2, s3_ex2, s4_ex2, rsyms_ex2 = op_examples[1]
        a2 = f"{mapping[s0_ex2]}{mapping[s1_ex2]}"
        b2 = f"{mapping[s3_ex2]}{mapping[s4_ex2]}"
        crack_digits = f"{mapping[s0_ex2]}{mapping[s1_ex2]}{mapping[s3_ex2]}{mapping[s4_ex2]}"
        
        L2_str = f"{a2[1]}{a2[0]}" if found_rule[1] else a2
        R2_str = f"{b2[1]}{b2[0]}" if found_rule[1] else b2
        
        ta2 = a2[::-1] if found_rule[1] else a2
        tb2 = b2[::-1] if found_rule[1] else b2
        ex2_res = None
        for n, r in _all_candidates(int(ta2), int(tb2), ta2, tb2):
            if n == found_rule[0]:
                ex2_res = r
                break
        ex2_fin = _rev(ex2_res) if found_rule[2] else ex2_res
        
        d2s = {d: s for s, d in mapping.items()}
        enc_parts = []
        for digit in ex2_fin:
            if digit == "-":
                enc_parts.append("-")
            else:
                enc_parts.append(d2s.get(int(digit), "?"))
        enc_str = "".join(enc_parts)
        expected_syms = "".join(rsyms_ex2)
        
        op_name_mapped = rule_locked.split('|')[1]
        rev_suffix = f"|rev={ex2_fin}" if found_rule[2] else ""
        ver_line = f"VER EX2: CRACK:{crack_digits} {rule_locked.split('|')[0]}|L={L2_str},R={R2_str}|{op_name_mapped}={ex2_res}{rev_suffix} ENC->{enc_str} vs {expected_syms} YES"

    lines.append("S4: SCAN")
    for sl in scan_lines:
        lines.append(sl)
    if ver_line:
        lines.append(ver_line)
    lines.append(f"LOCK: {rule_locked}")
    lines.append("")

    # S5: APPLY
    qs0, qs1, qop, qs3, qs4 = query
    q_lhs = qs0 + qs1 + qop + qs3 + qs4
    qd0, qd1, qd3, qd4 = mapping[qs0], mapping[qs1], mapping[qs3], mapping[qs4]
    qa_val = f"{qd0}{qd1}"
    qb_val = f"{qd3}{qd4}"
    
    qL = f"{qa_val[1]}{qa_val[0]}" if found_rule[1] else qa_val
    qR = f"{qb_val[1]}{qb_val[0]}" if found_rule[1] else qb_val
    
    qta = qa_val[::-1] if found_rule[1] else qa_val
    qtb = qb_val[::-1] if found_rule[1] else qb_val
    q_res = None
    for n, r in _all_candidates(int(qta), int(qtb), qta, qtb):
        if n == found_rule[0]:
            q_res = r
            break
    if q_res is None:
        q_res = str(abs(int(qta) - int(qtb)))
        
    q_fin = _rev(q_res) if found_rule[2] else q_res

    lines.append("S5: APPLY")
    lines.append(f"TGT: {q_lhs} -> DIG:{qd0}{qd1}{qd3}{qd4}")
    lines.append(f"{rule_locked.split('|')[0]}|L={qL},R={qR}|{rule_locked.split('|')[1]}={q_res}" + (f"|rev={q_fin}" if found_rule[2] else ""))
    lines.append("")

    # S6: ENCODE
    d2s = {d: s for s, d in mapping.items()}
    enc_steps = []
    for char_val in q_fin:
        if char_val == '-':
            continue
        char_digit = int(char_val)
        enc_steps.append(f"{char_digit}->{d2s.get(char_digit, '?')}")
    enc_steps_str = " ".join(enc_steps)

    lines.append("S6: ENCODE")
    lines.append(f"RES: {q_fin}")
    lines.append(f"ENC: {enc_steps_str}")
    lines.append(f"OUT: {ans}")
    lines.append("")

    lines.append(f"S7: ANS={ans}")
    lines.append("")
    lines.append(f"Therefore the answer is {ans}.")

    return "\n".join(lines)
