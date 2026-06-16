"""Numeral solver for Arabic to Roman conversions."""
from __future__ import annotations

from typing import Any, Dict

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver

ROMAN_VALUES = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]


def arabic_to_roman(n: int) -> str:
    parts = []
    remaining = n
    for val, sym in ROMAN_VALUES:
        while remaining >= val:
            parts.append(sym)
            remaining -= val
    return "".join(parts)


class NumeralSolver(BaseSolver):
    def solve(self, prompt: str) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        q = parsed["question"]
        try:
            n = int(q)
            ans = arabic_to_roman(n)
            return {
                "answer": ans,
                "confidence": 1.0,
                "metadata": {"parsed": parsed, "int_val": n}
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
