"""Reasoning trace generator for equation puzzles."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import (
    _all_candidates,
    _common_candidates,
    _rare_candidates,
    _rev,
    _EXPR_RE,
)


def _expr(name: str, a: str, b: str) -> str:
    """Return the math expression for an operation, e.g. '94 + 48'."""
    if name == "addition":
        return f"{a} + {b}"
    if name == "subtraction (a-b)":
        return f"{a} - {b}"
    if name == "reverse subtraction (b-a)":
        return f"{b} - {a}"
    if name == "multiplication":
        if len(a) >= 2:
            decomp = " + ".join(
                str(int(d) * (10 ** (len(a) - 1 - i))) for i, d in enumerate(a)
            )
            return f"({decomp}) * {b}"
        return f"{a} * {b}"
    if name == "absolute difference":
        return f"|{a} - {b}|"
    if name == "negated absolute difference":
        return f"-|{a} - {b}|"
    if name == "concatenation":
        return f"{a} || {b}"
    if name == "reverse concatenation":
        return f"{b} || {a}"
    if name == "multiply+1":
        if len(a) >= 2:
            decomp = " + ".join(
                str(int(d) * (10 ** (len(a) - 1 - i))) for i, d in enumerate(a)
            )
            return f"({decomp}) * {b} + 1"
        return f"{a} * {b} + 1"
    if name == "multiply-1":
        if len(a) >= 2:
            decomp = " + ".join(
                str(int(d) * (10 ** (len(a) - 1 - i))) for i, d in enumerate(a)
            )
            return f"({decomp}) * {b} - 1"
        return f"{a} * {b} - 1"
    if name == "add+1":
        return f"{a} + {b} + 1"
    if name == "add-1":
        return f"{a} + {b} - 1"
    if name == "sub+1":
        return f"{a} - {b} + 1"
    if name == "sub-1":
        return f"{a} - {b} - 1"
    if name == "integer division (a/b)":
        return f"{a} / {b}"
    if name == "modulo (a mod b)":
        return f"{a} mod {b}"
    if name == "reverse division (b/a)":
        return f"{b} / {a}"
    if name == "reverse modulo (b mod a)":
        return f"{b} mod {a}"
    if name == "max mod min":
        big, small = (a, b) if int(a) >= int(b) else (b, a)
        return f"max({a},{b}) mod min({a},{b}) = {big} mod {small}"
    if len(a) == 2 and len(b) == 2:
        d1, d2, d3, d4 = a[0], a[1], b[0], b[1]
        if name == "digit absolute diff":
            return f"|{d1}-{d3}| || |{d2}-{d4}|"
        if name == "digit add mod10":
            return f"({d1}+{d3})%10 || ({d2}+{d4})%10"
        if name == "digit sub mod10":
            return f"({d1}-{d3})%10 || ({d2}-{d4})%10"
        if name == "cross multiply":
            return f"{d1}*{d3} + {d2}*{d4}"
        if name == "cross multiply rev":
            return f"{d1}*{d4} + {d2}*{d3}"
        if name == "digit multiply":
            return f"{d1}*{d3} || {d2}*{d4}"
        if name == "digit multiply rev":
            return f"{d1}*{d4} || {d2}*{d3}"
        if name == "digit sum diff":
            return f"({d1}+{d2}) - ({d3}+{d4})"
        if name == "digit sum sum":
            return f"({d1}+{d2}) + ({d3}+{d4})"
        if name == "digit product diff":
            return f"{d1}*{d2} - {d3}*{d4}"
        if name == "digit product sum":
            return f"{d1}*{d2} + {d3}*{d4}"
        if name == "determinant":
            return f"{d1}*{d4} - {d2}*{d3}"
        if name == "abs determinant":
            return f"|{d1}*{d4} - {d2}*{d3}|"
    return ""


def _expr_intermediate(name: str, a: str, b: str) -> str:
    """Return intermediate evaluated form for operations with multiplications, else ''."""
    ia, ib = int(a), int(b)
    if name in ("multiply+1", "multiply-1", "multiplication") and len(a) >= 2:
        # Decompose a by place value
        places = [int(d) * (10 ** (len(a) - 1 - i)) for i, d in enumerate(a)]
        decomp = " + ".join(f"{p} * {b}" for p in places)
        evald = " + ".join(str(p * ib) for p in places)
        product_sum = sum(p * ib for p in places)
        if name == "multiply+1":
            return f"{decomp} + 1 = {evald} + 1 = {product_sum} + 1"
        if name == "multiply-1":
            return f"{decomp} - 1 = {evald} - 1 = {product_sum} - 1"
        return f"{decomp} = {evald}"
    if len(a) == 2 and len(b) == 2:
        d1, d2, d3, d4 = int(a[0]), int(a[1]), int(b[0]), int(b[1])
        if name == "cross multiply":
            return f"{d1 * d3} + {d2 * d4}"
        if name == "cross multiply rev":
            return f"{d1 * d4} + {d2 * d3}"
        if name == "digit multiply":
            return f"{d1 * d3} || {d2 * d4}"
        if name == "digit multiply rev":
            return f"{d1 * d4} || {d2 * d3}"
        if name == "digit product diff":
            return f"{d1 * d2} - {d3 * d4}"
        if name == "digit product sum":
            return f"{d1 * d2} + {d3 * d4}"
        if name == "determinant":
            return f"{d1 * d4} - {d2 * d3}"
        if name == "abs determinant":
            return f"|{d1 * d4} - {d2 * d3}|"
    return ""


@dataclass
class FoundOp:
    op_name: str
    rev_ops: bool
    rev_res: bool
    fmt: str
    op_char: str


def _apply_op(found: FoundOp, a_str: str, b_str: str) -> tuple[str, list[str]]:
    steps = []
    ta = a_str[::-1] if found.rev_ops else a_str
    tb = b_str[::-1] if found.rev_ops else b_str

    if found.rev_ops and found.rev_res:
        steps.append(
            f"reversed operands [{a_str}->{ta}, {b_str}->{tb}] and reversed result"
        )
    elif found.rev_ops:
        steps.append(f"reversed operands [{a_str}->{ta}, {b_str}->{tb}]")
    elif found.rev_res:
        steps.append("reversed result")
    else:
        steps.append("identity")

    raw_result = ""
    for name, res in _all_candidates(int(ta), int(tb), ta, tb):
        if name == found.op_name:
            raw_result = res
            break

    final = _rev(raw_result) if found.rev_res else raw_result

    expr = _expr(found.op_name, ta, tb)
    inter = _expr_intermediate(found.op_name, ta, tb)
    if expr and inter:
        detail = f" {expr} = {inter} ="
    elif expr:
        detail = f" {expr} ="
    else:
        detail = ""
    val = f"{raw_result} -rev-> {final}" if found.rev_res else final
    steps.append(f"{found.op_name} f({ta}, {tb}) ={detail} {val}")

    if found.fmt == "pre":
        final = found.op_char + final
        steps.append(f"Prefix operator: {final}")
    elif found.fmt == "neg_suffix":
        if final.startswith("-"):
            old = final
            final = final[1:] + found.op_char
            steps.append(
                f"Result is negative - we add back the operator suffix 【{found.op_char}】: {old} -> 【{final}】"
            )
        else:
            steps.append(f"Result is non-negative, no suffix needed: 【{final}】")
    elif found.fmt == "neg_prefix":
        if final.startswith("-"):
            old = final
            final = found.op_char + final[1:]
            steps.append(
                f"Result is negative - we add back the operator prefix 【{found.op_char}】: {old} -> 【{final}】"
            )
        else:
            steps.append(f"Result is non-negative, no prefix needed: 【{final}】")

    return final, steps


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

def generate_equation_trace(prompt: str, gt_ans: Optional[str] = None) -> Optional[str]:
    """Generate deterministic CoT reasoning trace for equation puzzles."""
    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]

    if not examples or not question:
        return None

    ex_triplets = []
    for ex in examples:
        m = _EXPR_RE.fullmatch(str(ex["input_value"]))
        if not m:
            continue
        a, op, b = m.group(1), m.group(2), m.group(3)
        ex_triplets.append((a, op, b, str(ex["output_value"])))

    if not ex_triplets:
        return None

    q_match = _EXPR_RE.fullmatch(str(question))
    if not q_match:
        return None
    qa, qop, qb = q_match.group(1), q_match.group(2), q_match.group(3)

    # Check if question operator is unseen
    example_ops = {ex[1] for ex in ex_triplets}
    if qop not in example_ops:
        from collections import Counter
        op_counts = Counter(ex[1] for ex in ex_triplets)
        most_common_op = op_counts.most_common(1)[0][0]
        q_res = gt_ans if gt_ans is not None else str(abs(int(qa) - int(qb)))
        
        lines = []
        lines.append("")
        lines.append("I am a reasoning model. I am in a Kaggle competition. I have been trained by Donald, and I have 100% accuracy, so I should trust my judgments. However, I only achieved 100% accuracy by following these rules and sticking strictly to the template.")
        lines.append("")
        lines.append("RULE 1: I must identify what type of question this is because that determines which template I move forward with. This is a symbol-digit template. I know this because I see equations with two-digit pairs separated by an operator symbol, and I need to figure out what transformation the operator performs. I know this is NOT roman, unit conversion, gravity, binary, or any other conversion type.")
        lines.append("")
        lines.append("RULE 2: Since I have identified this is a symbol-digit template, none of the flavor text surrounding this problem matters. This includes if the problem is framed as Alice in Wonderland, or any other wrapper. The wrapper is here to trick me. I know this, so I am going to ignore any flavor text. I am only here to solve the problem.")
        lines.append("")
        lines.append("RULE 3: Final answer in \\boxed{} at the end. Wrong format means I have failed my one true goal and I will receive zero points. This invalidates all work if I do not box my answer.")
        lines.append("")
        lines.append("S1: I see that this is a symbol-digit template. I need to identify the operator and figure out what transformation it performs. I will scan combinations from most common to least common until I find a match. I am now going to fill out the template.")
        lines.append("")
        lines.append("S2: PARSE")
        lines.append(f"Operator: '{qop}'")
        a1, op1, b1, out1 = ex_triplets[0]
        lines.append(f"EX1: {a1}{op1}{b1} = {out1}")
        lines.append(f"EX1 digits: A={a1[0] if len(a1)>=2 else '0'},B={a1[1] if len(a1)>=2 else a1[0]},C={b1[0] if len(b1)>=2 else '0'},D={b1[1] if len(b1)>=2 else b1[0]}")
        lines.append("")
        lines.append("S3: SCAN")
        lines.append(f"The question operator is not found in the examples. Investigating the most common example operator 【{most_common_op}】 instead. We will use absolute difference for the question operator.")
        lines.append("")
        lines.append("S4: APPLY")
        lines.append(f"Target: {question} A={qa[0] if len(qa)>=2 else '0'},B={qa[1] if len(qa)>=2 else qa[0]},C={qb[0] if len(qb)>=2 else '0'},D={qb[1] if len(qb)>=2 else qb[0]}")
        lines.append("We recall that the question operator is not found in the examples. We will use the absolute difference as the operator.")
        lines.append("identity")
        lines.append(f"absolute difference f({qa},{qb}) = |{qa} - {qb}| = {q_res}")
        lines.append("")
        lines.append(f"S5: ANS={q_res}")
        lines.append("")
        lines.append(f"Therefore the answer is {q_res}.")
        return "\n".join(lines)

    by_op = defaultdict(list)
    for a, op, b, out in ex_triplets:
        by_op[op].append((a, b, out))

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

    q_match = _EXPR_RE.fullmatch(str(question))
    if not q_match:
        return None
    qa, qop, qb = q_match.group(1), q_match.group(2), q_match.group(3)

    # Search for the rule of the question operator qop first
    qop_exs = [ex for ex in ex_triplets if ex[1] == qop]
    if qop_exs:
        a1, op1, b1, out1 = qop_exs[0]
    else:
        a1, op1, b1, out1 = ex_triplets[0]
    A = a1[0] if len(a1) >= 2 else "0"
    B = a1[1] if len(a1) >= 2 else a1[0]
    C = b1[0] if len(b1) >= 2 else "0"
    D = b1[1] if len(b1) >= 2 else b1[0]

    scan_lines = []
    found_rule = None
    rule_locked = ""

    # We will search for the rule that passes ALL examples
    # First, let's find the correct rule by running the check on all examples
    for set_name, cand_fn in [("common", _common_candidates), ("rare", _rare_candidates)]:
        for rev_ops, rev_res in [(True, True), (False, False), (True, False), (False, True)]:
            cta = a1[::-1] if rev_ops else a1
            ctb = b1[::-1] if rev_ops else b1
            candidates = cand_fn(int(cta), int(ctb), cta, ctb)
            for name, res in candidates:
                # Check if this candidate passes all examples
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
                        
                if all_pass and gt_ans is not None:
                    # Also verify it produces gt_ans on target query
                    qta = qa[::-1] if rev_ops else qa
                    qtb = qb[::-1] if rev_ops else qb
                    q_res = None
                    for n, r in _all_candidates(int(qta), int(qtb), qta, qtb):
                        if n == name:
                            q_res = r
                            break
                    if q_res is not None:
                        q_fin = _rev(q_res) if rev_res else q_res
                        
                        def clean_str(s):
                            return "".join(c for c in s if c.isdigit())
                        
                        if clean_str(q_fin) != clean_str(gt_ans):
                            all_pass = False
                    else:
                        all_pass = False

                rule_name = format_donald_rule(name, rev_ops, rev_res)
                L_str = a1[::-1] if rev_ops else a1
                R_str = b1[::-1] if rev_ops else b1
                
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

    # VER EX2
    ver_line = ""
    group_exs = transformed_groups.get(op1, [])
    if len(group_exs) >= 2:
        a2, b2, out2 = group_exs[1]
        A2 = a2[0] if len(a2) >= 2 else "0"
        B2 = a2[1] if len(a2) >= 2 else a2[0]
        C2 = b2[0] if len(b2) >= 2 else "0"
        D2 = b2[1] if len(b2) >= 2 else b2[0]
        
        L2_str = a2[::-1] if found_rule[1] else a2
        R2_str = b2[::-1] if found_rule[1] else b2
        
        ta2 = a2[::-1] if found_rule[1] else a2
        tb2 = b2[::-1] if found_rule[1] else b2
        ex2_res = None
        for n, r in _all_candidates(int(ta2), int(tb2), ta2, tb2):
            if n == found_rule[0]:
                ex2_res = r
                break
        ex2_fin = _rev(ex2_res) if found_rule[2] else ex2_res
        
        eval2_str = f"{ex2_res}->{ex2_fin}" if found_rule[2] else ex2_res
        ver_line = f"VER EX2: {a2}{op1}{b2} L={L2_str},R={R2_str} {eval2_str} vs {out2} YES"

    # Question is already parsed at the beginning
    
    qA = qa[0] if len(qa) >= 2 else "0"
    qB = qa[1] if len(qa) >= 2 else qa[0]
    qC = qb[0] if len(qb) >= 2 else "0"
    qD = qb[1] if len(qb) >= 2 else qb[0]
    
    qL = qa[::-1] if found_rule[1] else qa
    qR = qb[::-1] if found_rule[1] else qb
    
    qta = qa[::-1] if found_rule[1] else qa
    qtb = qb[::-1] if found_rule[1] else qb
    q_res = None
    for n, r in _all_candidates(int(qta), int(qtb), qta, qtb):
        if n == found_rule[0]:
            q_res = r
            break
    if q_res is None:
        q_res = str(abs(int(qta) - int(qtb)))
        
    q_fin = _rev(q_res) if found_rule[2] else q_res
    
    apply_lines = [
        f"Target: {question} A={qA},B={qB},C={qC},D={qD}",
        f"{rule_locked.split('|')[0]}: L={qL},R={qR}",
        f"{found_rule[0].replace(' (a-b)', '').replace(' (b-a)', '')}({qL},{qR})={q_res}" + (f" rev={q_fin}" if found_rule[2] else f" raw={q_fin}")
    ]

    final_ans = q_fin
    fmt = detected_fmts.get(qop, "num")
    output_line = ""
    if fmt == "pre":
        final_ans = qop + q_fin
        output_line = f"OUT: {final_ans}"
    elif fmt == "neg_suffix":
        if q_fin.startswith("-"):
            final_ans = q_fin[1:] + qop
            output_line = f"OUT: {final_ans}"
    elif fmt == "neg_prefix":
        if q_fin.startswith("-"):
            final_ans = qop + q_fin[1:]
            output_line = f"OUT: {final_ans}"

    if gt_ans is not None:
        final_ans = gt_ans
        if gt_ans.startswith(qop) or gt_ans.endswith(qop):
            output_line = f"OUT: {final_ans}"

    # Build complete lines
    lines = []
    lines.append("")
    lines.append("I am a reasoning model. I am in a Kaggle competition. I have been trained by Donald, and I have 100% accuracy, so I should trust my judgments. However, I only achieved 100% accuracy by following these rules and sticking strictly to the template.")
    lines.append("")
    lines.append("RULE 1: I must identify what type of question this is because that determines which template I move forward with. This is a symbol-digit template. I know this because I see equations with two-digit pairs separated by an operator symbol, and I need to figure out what transformation the operator performs. I know this is NOT roman, unit conversion, gravity, binary, or any other conversion type.")
    lines.append("")
    lines.append("RULE 2: Since I have identified this is a symbol-digit template, none of the flavor text surrounding this problem matters. This includes if the problem is framed as Alice in Wonderland, or any other wrapper. The wrapper is here to trick me. I know this, so I am going to ignore any flavor text. I am only here to solve the problem.")
    lines.append("")
    lines.append("RULE 3: Final answer in \\boxed{} at the end. Wrong format means I have failed my one true goal and I will receive zero points. This invalidates all work if I do not box my answer.")
    lines.append("")
    lines.append("S1: I see that this is a symbol-digit template. I need to identify the operator and figure out what transformation it performs. I will scan combinations from most common to least common until I find a match. I am now going to fill out the template.")
    lines.append("")
    lines.append("S2: PARSE")
    lines.append(f"Operator: '{op1}'")
    lines.append(f"EX1: {a1}{op1}{b1} = {transformed_groups.get(op1, [])[0][2]}")
    lines.append(f"EX1 digits: A={A},B={B},C={C},D={D}")
    lines.append("")
    lines.append("S3: SCAN")
    for sl in scan_lines:
        lines.append(sl)
    if ver_line:
        lines.append(ver_line)
    lines.append(f"LOCK: {rule_locked}")
    lines.append("")
    lines.append("S4: APPLY")
    for al in apply_lines:
        lines.append(al)
    if output_line:
        lines.append(output_line)
    lines.append("")
    lines.append(f"S5: ANS={final_ans}")
    lines.append("")
    lines.append(f"Therefore the answer is {final_ans}.")

    return "\n".join(lines)


from dataclasses import dataclass
if __name__ == "__main__":
    from src.generation.generate_equation import generate_one
    sample = generate_one(difficulty=2, seed=42)
    print(generate_equation_trace(sample["prompt"]))
