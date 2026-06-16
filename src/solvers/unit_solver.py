"""Unit conversion solver using linear scaling factor."""
from __future__ import annotations

from typing import Any, Dict

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver
from src.solvers.utils import (
    cast_dp_pair,
    long_division_lines,
    long_multiplication_lines,
    truncate_3dp,
)


class UnitSolver(BaseSolver):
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
            factor_strs = []
            factor_values = []
            for ex in examples:
                inp_val = float(ex["input_value"])
                if inp_val != 0:
                    out_str = truncate_3dp(ex["output_value"])
                    inp_str = truncate_3dp(ex["input_value"])
                    inp_cast, out_cast, _, _ = cast_dp_pair(inp_str, out_str)
                    _, factor_str = long_division_lines(out_cast, inp_cast)
                    factor_strs.append(factor_str)
                    factor_values.append(float(factor_str))

            if not factor_strs:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "No valid examples to determine factor"}
                }

            # Pick median factor
            paired = sorted(zip(factor_values, factor_strs))
            if len(paired) % 2 == 0 and len(paired) >= 2:
                _, med_factor_str = paired[len(paired) // 2 - 1]
            else:
                mid = len(paired) // 2
                _, med_factor_str = paired[mid]

            # Convert question
            q_val = question
            med_display = med_factor_str.rstrip("0").rstrip(".")
            _, mult_result = long_multiplication_lines(q_val, med_display)

            # Format answer to 3 decimal places
            if "." in mult_result:
                dot = mult_result.index(".")
                ans = mult_result[: dot + 4]
            else:
                ans = mult_result + ".000"

            return {
                "answer": ans,
                "confidence": 1.0,
                "metadata": {
                    "parsed": parsed,
                    "factor_values": factor_strs,
                    "median_factor": med_factor_str,
                    "raw_mult": mult_result
                }
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
