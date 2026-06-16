"""Gravity solver for d = 0.5 * g * t^2 observations."""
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


class GravitySolver(BaseSolver):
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
            k_strs = []
            k_values = []
            for ex in examples:
                t = float(ex["input_value"])
                if t > 0:
                    t_squared = round(t * t, 4)
                    t_sq_full = str(t_squared)
                    t_sq_str = truncate_3dp(t_sq_full)
                    d_str = truncate_3dp(ex["output_value"])

                    d_cast, tsq_cast, _, _ = cast_dp_pair(d_str, t_sq_str)
                    _, k_str = long_division_lines(d_cast, tsq_cast)
                    k_strs.append(k_str)
                    k_values.append(float(k_str))

            if not k_strs:
                return {
                    "answer": "",
                    "confidence": 0.0,
                    "metadata": {"parsed": parsed, "error": "No valid examples to determine k"}
                }

            # Pick median k
            paired = sorted(zip(k_values, k_strs))
            if len(paired) % 2 == 0 and len(paired) >= 2:
                _, k_fit_str = paired[len(paired) // 2 - 1]
            else:
                mid = len(paired) // 2
                _, k_fit_str = paired[mid]

            # Solve for question t
            t_val = question
            _, t_sq_str = long_multiplication_lines(t_val, t_val)
            k_display = k_fit_str.rstrip("0").rstrip(".")
            _, mult_result = long_multiplication_lines(k_display, t_sq_str)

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
                    "k_values": k_strs,
                    "median_k": k_fit_str,
                    "t_squared": t_sq_str,
                    "raw_mult": mult_result
                }
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
