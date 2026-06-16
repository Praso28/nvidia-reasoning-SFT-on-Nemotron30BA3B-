"""Reasoning trace generator for symbolic cryptarithm concatenation."""
from __future__ import annotations

from typing import Optional

from src.parsers.prompt_parser import parse_prompt


def generate_crypt_trace(prompt: str) -> Optional[str]:
    """Generate deterministic CoT reasoning trace for cryptarithm concatenation.

    Args:
        prompt (str): The raw prompt string.

    Returns:
        Optional[str]: The trace string if successful, else None.
    """
    parsed = parse_prompt(prompt)
    examples = parsed["examples"]
    question = parsed["question"]

    if not examples or not question:
        return None

    # Parse and list each example
    exs = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            # Strictly return None if input length is not 5 (unsupported format)
            return None
        a = inp[0:2]
        op = inp[2]
        b = inp[3:5]
        exs.append({"a": a, "op": op, "b": b, "out": out, "raw": inp})

    if not exs:
        return None

    # Question parsing
    q = str(question)
    if len(q) != 5:
        return None
    q_a = q[0:2]
    q_op = q[2]
    q_b = q[3:5]

    # Group by operator
    by_op = {}
    for ex in exs:
        by_op.setdefault(ex["op"], []).append(ex)

    # Determine concatenation type for each operator
    concat_types = {}
    for op, op_exs in by_op.items():
        is_fwd = all(ex["out"] == ex["a"] + ex["b"] for ex in op_exs)
        is_rev = all(ex["out"] == ex["b"] + ex["a"] for ex in op_exs)
        
        if is_fwd:
            concat_types[op] = "fwd"
        elif is_rev:
            concat_types[op] = "rev"
        else:
            # If not consistent, we cannot solve it programmatically
            return None

    # Apply to question
    if q_op in concat_types:
        q_ct = concat_types[q_op]
    else:
        # Default to fwd for unseen operator (matching solver)
        q_ct = "fwd"

    if q_ct == "fwd":
        ans = q_a + q_b
    else:
        ans = q_b + q_a

    # Build trace lines
    lines = []
    lines.append("We need to deduce the concatenation rule from the examples.")
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")
    lines.append("Examples:")
    for ex in exs:
        lines.append(f"  {ex['raw']} = {ex['out']}")

    lines.append("")
    lines.append("Analyzing operator behavior:")
    for op, op_exs in by_op.items():
        lines.append(f"For operator '{op}':")
        for ex in op_exs:
            fwd_candidate = ex["a"] + ex["b"]
            rev_candidate = ex["b"] + ex["a"]
            lines.append(f"  Input: {ex['raw']} -> A='{ex['a']}', B='{ex['b']}'")
            lines.append(f"  Expected Output: '{ex['out']}'")
            lines.append(f"    Forward Concat (A+B) = '{fwd_candidate}'")
            lines.append(f"    Reverse Concat (B+A) = '{rev_candidate}'")
            
        ct = concat_types[op]
        if ct == "fwd":
            lines.append(f"  Result: All examples match Forward Concatenation (A + B).")
        else:
            lines.append(f"  Result: All examples match Reverse Concatenation (B + A).")

    lines.append("")
    lines.append("Applying to question:")
    lines.append(f"  Question input: {q} -> A='{q_a}', op='{q_op}', B='{q_b}'")

    if q_op in concat_types:
        lines.append(f"  Operator '{q_op}' is seen in examples. Concat rule is: {q_ct}")
    else:
        lines.append(f"  Operator '{q_op}' is unseen in examples. Defaulting to Forward Concatenation.")
    
    if q_ct == "fwd":
        lines.append(f"  Forward Concat: A + B = '{q_a}' + '{q_b}' = '{ans}'")
    else:
        lines.append(f"  Reverse Concat: B + A = '{q_b}' + '{q_a}' = '{ans}'")

    lines.append("")
    lines.append("Verification of the rule on the examples:")
    for idx, ex in enumerate(exs):
        op = ex["op"]
        ct_ex = concat_types.get(op, "fwd")
        a_ex = ex["a"]
        b_ex = ex["b"]
        expected_out = (a_ex + b_ex) if ct_ex == "fwd" else (b_ex + a_ex)
        if expected_out != ex["out"]:
            return None
        lines.append(f"  Example {idx+1}: {ex['raw']} -> Rule {ct_ex} yields '{expected_out}'. Check: ✓")

    lines.append("")
    lines.append(f"Therefore the answer is {ans}.")
    return "\n".join(lines)
