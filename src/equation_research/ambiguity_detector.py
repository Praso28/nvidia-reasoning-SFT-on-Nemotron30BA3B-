"""Ambiguity detector for equation prompts."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from src.solvers.equation_solver import _all_candidates, _rev, _EXPR_RE


def detect_equation_ambiguity(examples: List[Dict[str, str]], question: str) -> Dict[str, Any]:
    """Check if an equation prompt has ambiguity.

    Returns:
        dict: {
            "status": 'deterministic' | 'ambiguous' | 'unsolvable',
            "matching_rules": list[str],
            "different_answers": set[str]
        }
    """
    ex_triplets = []
    for ex in examples:
        m = _EXPR_RE.fullmatch(str(ex["input_value"]))
        if m:
            ex_triplets.append((m.group(1), m.group(2), m.group(3), str(ex["output_value"])))

    if not ex_triplets:
        return {"status": "unsolvable", "matching_rules": [], "different_answers": set()}

    q_match = _EXPR_RE.fullmatch(str(question))
    if not q_match:
        return {"status": "unsolvable", "matching_rules": [], "different_answers": set()}
    qa, q_op, qb = q_match.group(1), q_match.group(2), q_match.group(3)

    # Normalize example outputs based on prefix/suffix formats per operator
    by_op = {}
    for a, op, b, out in ex_triplets:
        by_op.setdefault(op, []).append((a, b, out))

    transformed_groups = {}
    detected_fmts = {}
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

    # Group we are analyzing
    effective_op = q_op if q_op in by_op else list(by_op.keys())[0]
    group = transformed_groups[effective_op]
    fmt = detected_fmts[effective_op]

    passing_rules = []
    possible_answers = set()

    all_cands_func = lambda a, b, sa, sb: _all_candidates(a, b, sa, sb)
    ca_str, cb_str = group[0][0], group[0][1]
    
    for rev_ops in (False, True):
        for rev_res in (False, True):
            cta = ca_str[::-1] if rev_ops else ca_str
            ctb = cb_str[::-1] if rev_ops else cb_str
            candidates = all_cands_func(int(cta), int(ctb), cta, ctb)

            for cand_name, _ in candidates:
                all_pass = True
                for ax, bx, exp_x in group:
                    rax = ax[::-1] if rev_ops else ax
                    rbx = bx[::-1] if rev_ops else bx
                    # Find candidate result
                    cand_res = None
                    for name, res in all_cands_func(int(rax), int(rbx), rax, rbx):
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
                    rule_key = f"{cand_name}_revOps:{rev_ops}_revRes:{rev_res}"
                    passing_rules.append(rule_key)
                    
                    # Apply to question
                    ta = qa[::-1] if rev_ops else qa
                    tb = qb[::-1] if rev_ops else qb
                    raw_result = ""
                    for name, res in all_cands_func(int(ta), int(tb), ta, tb):
                        if name == cand_name:
                            raw_result = res
                            break
                    if raw_result:
                        final = _rev(raw_result) if rev_res else raw_result
                        # Apply formatting back to final answer
                        if fmt == "neg_suffix" and final.startswith("-"):
                            final = final[1:] + q_op
                        elif fmt == "neg_prefix" and final.startswith("-"):
                            final = q_op + final[1:]
                        possible_answers.add(final)

    if not passing_rules:
        status = "unsolvable"
    elif len(possible_answers) > 1:
        status = "ambiguous"
    else:
        status = "deterministic"

    return {
        "status": status,
        "matching_rules": passing_rules,
        "different_answers": possible_answers
    }
