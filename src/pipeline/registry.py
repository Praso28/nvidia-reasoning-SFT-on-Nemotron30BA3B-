"""One place that maps each puzzle category to its solver, trace builder and generator.

Everything downstream (dataset building, evaluation, the demo page) goes through here,
so adding a category means touching a single file.
"""
from __future__ import annotations

import inspect
import re
from typing import Callable, Dict, Optional

from src.evaluation.answers import compare_answers
from src.generation import (
    generate_bit,
    generate_cipher,
    generate_crypt,
    generate_equation,
    generate_gravity,
    generate_numeral,
    generate_unit,
)
from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver
from src.solvers.bit_solver import BitSolver
from src.solvers.cipher_solver import CipherSolver
from src.solvers.cryptarithm_solver import CryptarithmSolver
from src.solvers.equation_solver import EquationSolver
from src.solvers.gravity_solver import GravitySolver
from src.solvers.numeral_solver import NumeralSolver
from src.solvers.unit_solver import UnitSolver
from src.traces.bit_trace import generate_bit_trace
from src.traces.cipher_trace import generate_cipher_trace
from src.traces.crypt_trace_v2 import generate_crypt_trace
from src.traces.equation_trace import generate_equation_trace
from src.traces.gravity_trace import generate_gravity_trace
from src.traces.numeral_trace import generate_numeral_trace
from src.traces.unit_conversion_trace import generate_unit_conversion_trace

CATEGORIES = (
    "bit_manipulation",
    "cipher",
    "cryptarithm",
    "equation",
    "gravity",
    "numeral",
    "unit_conversion",
)

SOLVERS: Dict[str, Callable[[], BaseSolver]] = {
    "bit_manipulation": BitSolver,
    "cipher": CipherSolver,
    "cryptarithm": CryptarithmSolver,
    "equation": EquationSolver,
    "gravity": GravitySolver,
    "numeral": NumeralSolver,
    "unit_conversion": UnitSolver,
}

TRACE_BUILDERS: Dict[str, Callable[..., Optional[str]]] = {
    "bit_manipulation": generate_bit_trace,
    "cipher": generate_cipher_trace,
    "cryptarithm": generate_crypt_trace,
    "equation": generate_equation_trace,
    "gravity": generate_gravity_trace,
    "numeral": generate_numeral_trace,
    "unit_conversion": generate_unit_conversion_trace,
}

GENERATORS = {
    "bit_manipulation": generate_bit.generate_one,
    "cipher": generate_cipher.generate_one,
    "cryptarithm": generate_crypt.generate_one,
    "equation": generate_equation.generate_one,
    "gravity": generate_gravity.generate_one,
    "numeral": generate_numeral.generate_one,
    "unit_conversion": generate_unit.generate_one,
}

_FINAL_ANSWER_RE = re.compile(r"Therefore,?\s+the\s+(?:final\s+)?(?:answer|result)\s+is\s+(.+?)\.?\s*$", re.IGNORECASE)


def detect_category(prompt: str) -> str:
    return parse_prompt(prompt)["category"]


def solve(prompt: str, category: Optional[str] = None) -> Dict:
    """Run the category's solver. Returns the solver's dict plus the category used."""
    category = category or detect_category(prompt)
    if category not in SOLVERS:
        return {"answer": "", "confidence": 0.0, "category": category, "metadata": {"error": "unknown category"}}
    try:
        result = SOLVERS[category]().solve(prompt)
    except Exception as exc:  # solvers are heuristic; never let one row kill a batch
        result = {"answer": "", "confidence": 0.0, "metadata": {"error": f"{type(exc).__name__}: {exc}"}}
    result["category"] = category
    return result


def build_trace(prompt: str, category: Optional[str] = None, gt_answer: Optional[str] = None) -> Optional[str]:
    """Build the reasoning trace for a prompt.

    The cryptarithm and equation builders accept the ground-truth answer to pick between
    operator rules that fit all the examples equally well. Pass it when building training
    data from labelled rows; leave it out to see what the builder does unaided.
    """
    category = category or detect_category(prompt)
    builder = TRACE_BUILDERS.get(category)
    if builder is None:
        return None
    if gt_answer is not None and "gt_ans" in inspect.signature(builder).parameters:
        return builder(prompt, gt_ans=gt_answer)
    return builder(prompt)


def trace_answer(trace: Optional[str]) -> Optional[str]:
    """Extract the answer a trace concludes with ("Therefore the answer is X.")."""
    if not trace:
        return None
    last = trace.strip().splitlines()[-1]
    m = _FINAL_ANSWER_RE.search(last)
    return m.group(1).strip() if m else None


def answers_match(ground_truth: str, predicted: Optional[str]) -> bool:
    return bool(predicted) and compare_answers(ground_truth, predicted)
