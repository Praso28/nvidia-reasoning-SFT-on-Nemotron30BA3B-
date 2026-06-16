"""Reasoning trace generator for gravity problems (d = k * t^2).

Ported from nemotron reference reasoners/gravity.py.
"""
from __future__ import annotations

import re
from typing import Optional

from src.parsers.prompt_parser import parse_prompt


# ── maths helpers ─────────────────────────────────────────────────────────────

def _truncate_3dp(s: str) -> str:
    """Truncate a decimal string to at most 3 decimal places (no rounding)."""
    if "." not in s:
        return s
    integer, frac = s.split(".")
    return integer + "." + frac[:3] if len(frac) > 3 else s


def _dp_count(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _pad_dp(s: str, n: int) -> str:
    if "." not in s:
        s += "."
    integer, frac = s.split(".")
    return integer + "." + frac.ljust(n, "0")


def _fmt_int_with_dp(value: int, dp: int) -> str:
    if dp == 0:
        return str(value)
    s = str(abs(value)).zfill(dp + 1)
    result = s[: len(s) - dp] + "." + s[len(s) - dp :]
    result = result.lstrip("0") or "0"
    if result.startswith("."):
        result = "0" + result
    return result


def _cast_dp_pair(a: str, b: str) -> tuple[str, str, int, int]:
    da, db = _dp_count(a), _dp_count(b)
    target = max(da, db)
    return _pad_dp(a, target), _pad_dp(b, target), target, target


def _long_multiplication_lines(a_str: str, b_str: str) -> tuple[list[str], str]:
    """Generate step-by-step multiplication, returns (lines, result_str)."""
    a_dp = _dp_count(a_str)
    b_dp = _dp_count(b_str)
    total_dp = a_dp + b_dp

    a_int = int(a_str.replace(".", ""))
    b_int = int(b_str.replace(".", ""))

    lines: list[str] = []
    b_digits_str = str(abs(b_int))
    b_num_digits = len(b_digits_str)

    components: list[tuple[str, int, str]] = []
    for i in range(b_num_digits - 1, -1, -1):
        d = int(b_digits_str[i])
        if d == 0:
            continue
        comp_scaled = d * (10 ** (b_num_digits - 1 - i))
        comp_display = _fmt_int_with_dp(comp_scaled, b_dp)
        if b_dp > 0:
            comp_display = _pad_dp(comp_display, b_dp)
        product_int = a_int * comp_scaled
        product_display = _fmt_int_with_dp(product_int, total_dp)
        if total_dp > 0:
            product_display = _pad_dp(product_display, total_dp)
        components.append((comp_display, product_int, product_display))

    for comp_display, _, product_display in components:
        lines.append(f"{a_str} * {comp_display} = {product_display}")

    if len(components) >= 2:
        running = components[0][1]
        for i in range(1, len(components)):
            running_display = _fmt_int_with_dp(running, total_dp)
            if total_dp > 0:
                running_display = _pad_dp(running_display, total_dp)
            running += components[i][1]
            sum_display = _fmt_int_with_dp(running, total_dp)
            if total_dp > 0:
                sum_display = _pad_dp(sum_display, total_dp)
            lines.append(f"{running_display} + {components[i][2]} = {sum_display}")

    total = a_int * b_int
    result_str = _fmt_int_with_dp(total, total_dp)
    return lines, result_str


def _long_division_lines(numerator_str: str, denominator_str: str, max_decimal_digits: int = 3) -> tuple[list[str], str]:
    """Generate long-division steps, returns (lines, result_str)."""
    n_dp = _dp_count(numerator_str)
    d_dp = _dp_count(denominator_str)
    max_dp = max(n_dp, d_dp)

    num = int(round(float(numerator_str) * 10**max_dp))
    den = int(round(float(denominator_str) * 10**max_dp))

    if den == 0:
        return [], "0"

    lines: list[str] = []
    acc = 0
    decimal_digits = 0

    def fmt_acc() -> str:
        if decimal_digits == 0:
            return str(acc)
        s = str(acc).zfill(decimal_digits + 1)
        return s[:-decimal_digits] + "." + s[-decimal_digits:]

    def fmt_scale() -> str:
        if decimal_digits == 0:
            return "1"
        return "0." + "0" * (decimal_digits - 1) + "1"

    def fmt_line(n: int) -> str:
        return f"= {fmt_acc()} + {fmt_scale()} * {n} / {den}"

    lines.append(fmt_line(num))

    while decimal_digits <= max_decimal_digits:
        if num >= den:
            num -= den
            acc += 1
            lines.append(fmt_line(num))
        else:
            decimal_digits += 1
            if decimal_digits > max_decimal_digits:
                break
            num *= 10
            acc *= 10
            lines.append(fmt_line(num))

    if decimal_digits > max_decimal_digits:
        decimal_digits = max_decimal_digits
    return lines, fmt_acc()


# ── main trace generator ──────────────────────────────────────────────────────

def generate_gravity_trace(prompt: str) -> Optional[str]:
    """Generate a step-by-step reasoning trace for gravity problems.

    Gravity problems follow d = k * t^2. Given input/output pairs (t, d),
    we compute k from each example, pick the median, then apply to the question.
    """
    parsed = parse_prompt(prompt)
    if parsed["category"] != "gravity":
        return None

    examples = parsed["examples"]
    question = str(parsed["question"])

    if not examples or not question:
        return None

    lines: list[str] = []
    lines.append(
        "We need to determine the falling distance using d = k*t^2. "
        "Let me find k from the examples."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    k_strs: list[str] = []

    for ex in examples:
        t_str = str(ex["input_value"]).strip()
        d_str = str(ex["output_value"]).strip()
        try:
            t = float(t_str)
        except ValueError:
            return None
        if t <= 0:
            continue

        t_squared = round(t * t, 6)
        t_sq_full = str(t_squared)
        t_sq_str = _truncate_3dp(t_sq_full)
        d_trunc = _truncate_3dp(d_str)

        lines.append(f"t = {t_str}s, d = {d_str}m:")
        lines.append(f"t^2 = {t_str} * {t_str}:")
        sq_lines, sq_result = _long_multiplication_lines(t_str, t_str)
        lines.extend(sq_lines)
        if sq_result != t_sq_full:
            lines.append(f"= {t_sq_full}")

        d_cast, tsq_cast, _, _ = _cast_dp_pair(d_trunc, t_sq_str)
        lines.append(
            f"k = {d_str} / {t_str}^2 "
            f"= {d_trunc} / {t_sq_full} = {d_cast} / {tsq_cast}"
        )
        div_lines, k_str = _long_division_lines(d_cast, tsq_cast)
        lines.extend(div_lines)
        lines.append(f"= {k_str}")
        k_strs.append(k_str)
        lines.append("")

    if not k_strs:
        return None

    k_values = []
    for s in k_strs:
        try:
            k_values.append(float(s))
        except ValueError:
            return None

    k_list_str = ", ".join(k_strs)
    lines.append(f"k values: {k_list_str}")
    paired = sorted(zip(k_values, k_strs))
    sorted_k_str = ", ".join(s for _, s in paired)
    lines.append(f"k values (sorted): {sorted_k_str}")

    # Pick median (for even count, use smaller middle value)
    if len(paired) % 2 == 0 and len(paired) >= 2:
        _, k_fit_str = paired[len(paired) // 2 - 1]
    else:
        mid = len(paired) // 2
        _, k_fit_str = paired[mid]
    lines.append(f"The median k is {k_fit_str}.")

    lines.append("")
    lines.append(f"For t = {question}:")
    lines.append(f"t^2 = {question} * {question}:")
    sq_lines, t_sq_str = _long_multiplication_lines(question, question)
    lines.extend(sq_lines)
    lines.append(f"= {t_sq_str}")
    lines.append("")

    k_display = k_fit_str.rstrip("0").rstrip(".")
    lines.append(f"d = {k_display} * {t_sq_str}:")
    mult_lines, mult_result = _long_multiplication_lines(k_display, t_sq_str)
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
        t_str = str(ex["input_value"]).strip()
        d_str = str(ex["output_value"]).strip()
        try:
            t_val = float(t_str)
            d_val = float(d_str)
        except ValueError:
            return None
        t_sq = round(t_val * t_val, 6)
        d_calc = float(k_fit_str) * t_sq
        if d_val == 0:
            ok = abs(d_calc) < 1e-3
        else:
            ok = abs(d_calc - d_val) / abs(d_val) < 0.01
        if not ok:
            return None
        lines.append(f"  t = {t_str}s: computed d = {k_fit_str} * {t_sq} = {d_calc:.3f}m, expected {d_str}m. Check: ✓")

    lines.append("")
    lines.append(f"Therefore the answer is {boxed_answer}.")
    return "\n".join(lines)
