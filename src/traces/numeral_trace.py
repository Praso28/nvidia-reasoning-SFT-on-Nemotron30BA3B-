"""Reasoning trace generator for Roman numeral conversion."""
from __future__ import annotations

from src.parsers.prompt_parser import parse_prompt
from src.solvers.numeral_solver import arabic_to_roman, ROMAN_VALUES


def generate_numeral_trace(prompt: str) -> str:
    """Generate deterministic CoT reasoning trace for numeral conversion."""
    parsed = parse_prompt(prompt)
    q = parsed["question"]
    n = int(q)
    computed = arabic_to_roman(n)

    lines = []
    lines.append("This is an Arabic to Roman numeral conversion.")
    lines.append("")
    lines.append(f"Converting {n}:")

    remaining = n
    parts = []
    for val, sym in ROMAN_VALUES:
        if remaining >= val:
            while remaining >= val:
                lines.append(
                    f"  Current remainder {remaining} >= threshold {val} -> append {sym}, remainder {remaining - val}"
                )
                parts.append(sym)
                remaining -= val
        else:
            lines.append(
                f"  Current remainder {remaining} < threshold {val} -> skip {sym}"
            )

    lines.append("")
    lines.append("Verification of the rule on the examples:")
    for ex in parsed.get("examples", []):
        inp_str = str(ex["input_value"]).strip()
        out_str = str(ex["output_value"]).strip()
        try:
            inp_val = int(inp_str)
        except ValueError:
            return None
        calc = arabic_to_roman(inp_val)
        if calc != out_str:
            return None
        lines.append(f"  input = {inp_str}: computed Roman = {calc}, expected {out_str}. Check: ✓")

    lines.append("")
    lines.append("Let's perform a round-trip verification of our Roman numeral answer:")
    lines.append(f"  Convert '{computed}' back to Arabic numerals:")
    
    roman_map = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    check_total = 0
    i = 0
    parsed_terms = []
    while i < len(computed):
        char = computed[i]
        val = roman_map[char]
        next_val = roman_map[computed[i+1]] if i + 1 < len(computed) else 0
        if val < next_val:
            combined_sym = char + computed[i+1]
            combined_val = next_val - val
            lines.append(f"    - Found subtraction pair '{combined_sym}': value = {next_val} - {val} = {combined_val}")
            check_total += combined_val
            parsed_terms.append(str(combined_val))
            i += 2
        else:
            lines.append(f"    - Found standard symbol '{char}': value = {val}")
            check_total += val
            parsed_terms.append(str(val))
            i += 1
            
    sum_expr = " + ".join(parsed_terms)
    lines.append(f"  Summing all values: {sum_expr} = {check_total}")
    if check_total != n:
        return None
    lines.append(f"  Verification check: {check_total} matches original input {n}. Check: ✓")

    lines.append("")
    lines.append(f"Therefore the answer is {computed}.")
    return "\n".join(lines)


if __name__ == "__main__":
    from src.generation.generate_numeral import generate_one
    sample = generate_one(difficulty=1, seed=42)
    print(generate_numeral_trace(sample["prompt"]))
