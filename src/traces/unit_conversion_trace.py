"""Reasoning trace generator for unit_conversion problems (output = factor * input).

Ported from nemotron reference reasoners/unit_conversion.py.
"""
from __future__ import annotations

from typing import Optional

from src.parsers.prompt_parser import parse_prompt
from src.traces.gravity_trace import (
    _truncate_3dp,
    _cast_dp_pair,
    _long_multiplication_lines,
    _long_division_lines,
)


def generate_unit_conversion_trace(prompt: str) -> Optional[str]:
    """Generate a step-by-step reasoning trace for unit conversion problems.

    Unit conversion problems follow output = factor * input. Given examples,
    we compute the factor from each, pick the median, then apply to the question.
    """
    parsed = parse_prompt(prompt)
    if parsed["category"] != "unit_conversion":
        return None

    examples = parsed["examples"]
    question = str(parsed["question"])

    if not examples or not question:
        return None

    lines: list[str] = []
    lines.append(
        "We need to find a conversion rule that maps the inputs to outputs. "
        "Let me check if it's a linear factor."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    factor_strs: list[str] = []

    for ex in examples:
        inp_str = str(ex["input_value"]).strip()
        out_str = str(ex["output_value"]).strip()
        try:
            inp = float(inp_str)
        except ValueError:
            return None
        if inp == 0:
            continue

        out_trunc = _truncate_3dp(out_str)
        inp_trunc = _truncate_3dp(inp_str)

        lines.append(f"{inp_str} -> {out_str}")
        inp_cast, out_cast, inp_dp, out_dp = _cast_dp_pair(inp_trunc, out_trunc)
        lines.append(
            f"Casting input to {inp_dp} decimal places, "
            f"output to {out_dp} decimal places: "
            f"{inp_cast} -> {out_cast}"
        )
        lines.append(f"factor = {out_cast} / {inp_cast}")
        div_lines, factor_str = _long_division_lines(out_cast, inp_cast)
        lines.extend(div_lines)
        lines.append(f"= {factor_str}")
        factor_strs.append(factor_str)
        lines.append("")

    if not factor_strs:
        return None

    factors = []
    for s in factor_strs:
        try:
            factors.append(float(s))
        except ValueError:
            return None

    f_list_str = ", ".join(factor_strs)
    lines.append(f"factor values: {f_list_str}")
    paired = sorted(zip(factors, factor_strs))
    sorted_str = ", ".join(s for _, s in paired)
    lines.append(f"factor values (sorted): {sorted_str}")

    # Pick median (for even count, use smaller middle value)
    if len(paired) % 2 == 0 and len(paired) >= 2:
        _, med_factor_str = paired[len(paired) // 2 - 1]
    else:
        mid = len(paired) // 2
        _, med_factor_str = paired[mid]
    lines.append(f"The median factor is {med_factor_str}.")

    q_str = question
    med_display = med_factor_str.rstrip("0").rstrip(".")
    lines.append("")
    lines.append(f"Converting {q_str}:")
    lines.append(f"{q_str} * {med_display}:")
    mult_lines, mult_result = _long_multiplication_lines(q_str, med_display)
    lines.extend(mult_lines)

    # Truncate to 3 decimal places
    if "." in mult_result:
        dot = mult_result.index(".")
        boxed_answer = mult_result[: dot + 4]
    else:
        boxed_answer = mult_result + ".000"
    lines.append(f"= {boxed_answer}")

    lines.append("")
    lines.append("Verification of the rule on the examples:")
    for ex in examples:
        inp_str = str(ex["input_value"]).strip()
        out_str = str(ex["output_value"]).strip()
        try:
            inp_val = float(inp_str)
            out_val = float(out_str)
        except ValueError:
            return None
        out_calc = float(med_factor_str) * inp_val
        if out_val == 0:
            ok = abs(out_calc) < 1e-3
        else:
            ok = abs(out_calc - out_val) / abs(out_val) < 0.01
        if not ok:
            return None
        lines.append(f"  input = {inp_str}: computed output = {med_factor_str} * {inp_val} = {out_calc:.3f}, expected {out_str}. Check: ✓")

    lines.append("")
    lines.append(f"Therefore the answer is {boxed_answer}.")
    return "\n".join(lines)
