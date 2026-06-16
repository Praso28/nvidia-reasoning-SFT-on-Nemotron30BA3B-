"""Equation numeric solver.

Searches candidate math and digit operations, operand/result reversal, and formatting options.
Matches the reference nemotron solver's search strategy for maximum accuracy.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver

_EXPR_RE = re.compile(r"^(\d+)(\D)(\d+)$")


def _common_candidates(a: int, b: int, sa: str, sb: str) -> List[Tuple[str, str]]:
    out = []
    out.append(("concatenation", sa + sb))
    out.append(("reverse concatenation", sb + sa))
    out.append(("addition", str(a + b)))
    out.append(("absolute difference", str(abs(a - b))))
    out.append(("subtraction (a-b)", str(a - b)))
    out.append(("reverse subtraction (b-a)", str(b - a)))
    out.append(("multiplication", str(a * b)))
    out.append(("negated absolute difference", str(-abs(a - b))))
    return out


def _rare_candidates(a: int, b: int, sa: str, sb: str) -> List[Tuple[str, str]]:
    out = []
    out.append(("multiply+1", str(a * b + 1)))
    out.append(("multiply-1", str(a * b - 1)))
    out.append(("add+1", str(a + b + 1)))
    out.append(("add-1", str(a + b - 1)))
    out.append(("sub+1", str(a - b + 1)))
    out.append(("sub-1", str(a - b - 1)))
    if a != 0 and b != 0:
        big, small = max(a, b), min(a, b)
        out.append(("max mod min", str(big % small)))
    if b != 0:
        out.append(("integer division (a/b)", str(a // b)))
        out.append(("modulo (a mod b)", str(a % b)))
    if a != 0:
        out.append(("reverse division (b/a)", str(b // a)))
        out.append(("reverse modulo (b mod a)", str(b % a)))
    if len(sa) == 2 and len(sb) == 2:
        d1, d2, d3, d4 = int(sa[0]), int(sa[1]), int(sb[0]), int(sb[1])
        out.append(("digit absolute diff", str(abs(d1 - d3)) + str(abs(d2 - d4))))
        out.append(("digit add mod10", str((d1 + d3) % 10) + str((d2 + d4) % 10)))
        out.append(("digit sub mod10", str((d1 - d3) % 10) + str((d2 - d4) % 10)))
        out.append(("cross multiply", str(d1 * d3 + d2 * d4)))
        out.append(("cross multiply rev", str(d1 * d4 + d2 * d3)))
        out.append(("digit multiply", str(d1 * d3) + str(d2 * d4)))
        out.append(("digit multiply rev", str(d1 * d4) + str(d2 * d3)))
        out.append(("digit sum diff", str((d1 + d2) - (d3 + d4))))
        out.append(("digit sum sum", str((d1 + d2) + (d3 + d4))))
        out.append(("digit product diff", str(d1 * d2 - d3 * d4)))
        out.append(("digit product sum", str(d1 * d2 + d3 * d4)))
        det_val = d1 * d4 - d2 * d3
        out.append(("determinant", str(det_val)))
        out.append(("abs determinant", str(abs(det_val))))
        out.append(("digit max", str(max(d1, d2)) + str(max(d3, d4))))
        out.append(("digit min", str(min(d1, d2)) + str(min(d3, d4))))
    if 0 <= b <= 5:
        out.append(("power (a^b)", str(a ** b)))
    if 0 <= a <= 5:
        out.append(("reverse power (b^a)", str(b ** a)))
    return out


def _all_candidates(a: int, b: int, sa: str, sb: str) -> List[Tuple[str, str]]:
    return _common_candidates(a, b, sa, sb) + _rare_candidates(a, b, sa, sb)


def _rev(s: str) -> str:
    if s.startswith("-"):
        return "-" + s[1:][::-1]
    return s[::-1]


class EquationSolver(BaseSolver):
    def solve(self, prompt: str) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        examples = parsed["examples"]
        question = parsed["question"]

        if not examples or not question:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": "Missing examples or question"}
            }

        try:
            ex_triplets = []
            for ex in examples:
                m = _EXPR_RE.fullmatch(str(ex["input_value"]))
                if m:
                    ex_triplets.append((m.group(1), m.group(2), m.group(3), str(ex["output_value"])))

            if not ex_triplets:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "No matching numerical examples"}
                }

            # Group examples by operator
            by_op = defaultdict(list)
            for a, op, b, out in ex_triplets:
                by_op[op].append((a, b, out))

            # Detect format (negative prefix/suffix)
            detected_fmts = {}
            transformed_groups = {}
            for op_char, group in by_op.items():
                any_neg_suffixed = op_char != "-" and any(
                    out.endswith("-") and len(out) > 1 for _, _, out in group
                )
                any_neg_prefixed = op_char != "-" and any(
                    out.startswith("-") and len(out) > 1 for _, _, out in group
                )
                any_suffixed = any(
                    out.endswith(op_char) and len(out) > 1 for _, _, out in group
                )
                any_prefixed = any(
                    out.startswith(op_char) and len(out) > 1 for _, _, out in group
                )

                fmt = "num"
                transformed = list(group)
                if any_neg_suffixed:
                    fmt = "neg_suffix"
                    transformed = [
                        (a, b, "-" + out[:-1] if out.endswith("-") and len(out) > 1 else out)
                        for a, b, out in group
                    ]
                elif any_neg_prefixed:
                    fmt = "neg_prefix"
                elif any_suffixed:
                    fmt = "neg_suffix"
                    transformed = [
                        (
                            a,
                            b,
                            "-" + out[: -len(op_char)]
                            if out.endswith(op_char) and len(out) > 1
                            else out,
                        )
                        for a, b, out in group
                    ]
                elif any_prefixed:
                    fmt = "neg_prefix"
                    transformed = [
                        (
                            a,
                            b,
                            "-" + out[len(op_char) :]
                            if out.startswith(op_char) and len(out) > 1
                            else out,
                        )
                        for a, b, out in group
                    ]
                detected_fmts[op_char] = fmt
                transformed_groups[op_char] = transformed

            # Parse question
            q_match = _EXPR_RE.fullmatch(str(question))
            if not q_match:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": f"Failed to parse question: {question}"}
                }
            qa, q_op, qb = q_match.group(1), q_match.group(2), q_match.group(3)

            # Find effective operator — match reference logic
            effective_op = q_op
            use_abs_diff_for_question = False
            if q_op not in by_op and by_op:
                # Use the most common example operator for rule discovery
                most_common_op = max(by_op, key=lambda op: len(by_op[op]))
                effective_op = most_common_op
                use_abs_diff_for_question = True

            group = transformed_groups.get(effective_op, [])
            if not group:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "No training group found"}
                }

            # Search candidates — match reference search order exactly
            found_rule = None
            n_ex = len(group)

            # CRITICAL: Match reference reversal search order:
            # (True,True), (False,False), (True,False), (False,True)
            reversal_combos = [
                (True, True),
                (False, False),
                (True, False),
                (False, True),
            ]

            candidate_sets = [
                ("common", _common_candidates),
                ("rare", _rare_candidates),
            ]

            for set_name, cand_fn in candidate_sets:
                if found_rule:
                    break
                for rev_ops, rev_res in reversal_combos:
                    if found_rule:
                        break

                    # Generate candidate names using the first example
                    ca_str, cb_str = group[0][0], group[0][1]
                    cta = ca_str[::-1] if rev_ops else ca_str
                    ctb = cb_str[::-1] if rev_ops else cb_str
                    candidates = cand_fn(int(cta), int(ctb), cta, ctb)

                    cand_idx = 0
                    for cand_name, _ in candidates:
                        # Rotate which example is tried first (match reference)
                        rotated = [group[(cand_idx + j) % n_ex] for j in range(n_ex)]
                        cand_idx += 1

                        all_pass = True
                        for ax, bx, exp_x in rotated:
                            rax = ax[::-1] if rev_ops else ax
                            rbx = bx[::-1] if rev_ops else bx
                            # Find result of this candidate on (rax, rbx)
                            cand_res = None
                            for name, res in _all_candidates(int(rax), int(rbx), rax, rbx):
                                if name == cand_name:
                                    cand_res = res
                                    break
                            if cand_res is None:
                                all_pass = False
                                break
                            fin = _rev(cand_res) if rev_res else cand_res
                            if fin != exp_x:
                                all_pass = False
                                break
                        if all_pass:
                            found_rule = {
                                "op_name": cand_name,
                                "rev_ops": rev_ops,
                                "rev_res": rev_res,
                                "fmt": detected_fmts[effective_op]
                            }
                            break

            if not found_rule:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "No matching rule found"}
                }

            # Apply rule to question
            # If question operator was not in examples, use absolute difference
            if use_abs_diff_for_question:
                apply_rule = {
                    "op_name": "absolute difference",
                    "rev_ops": False,
                    "rev_res": False,
                    "fmt": found_rule["fmt"],
                }
            else:
                apply_rule = found_rule

            ta = qa[::-1] if apply_rule["rev_ops"] else qa
            tb = qb[::-1] if apply_rule["rev_ops"] else qb
            raw_result = ""
            for name, res in _all_candidates(int(ta), int(tb), ta, tb):
                if name == apply_rule["op_name"]:
                    raw_result = res
                    break
            if not raw_result and apply_rule["op_name"] == "absolute difference":
                raw_result = str(abs(int(ta) - int(tb)))

            ans_str = _rev(raw_result) if apply_rule["rev_res"] else raw_result
            fmt = apply_rule["fmt"]

            # Format negative output
            if fmt == "neg_suffix":
                if ans_str.startswith("-"):
                    ans_str = ans_str[1:] + (q_op if q_op != "-" else "-")
            elif fmt == "neg_prefix":
                if ans_str.startswith("-"):
                    ans_str = (q_op if q_op != "-" else "-") + ans_str[1:]
            elif fmt == "strip_op_suffix":
                ans_str = ans_str
            elif fmt == "strip_op_prefix":
                ans_str = ans_str

            return {
                "answer": ans_str,
                "confidence": 1.0,
                "metadata": {"parsed": parsed, "rule": apply_rule}
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
