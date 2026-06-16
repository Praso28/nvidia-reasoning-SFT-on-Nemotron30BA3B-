"""Ambiguity analyzer for cryptarithm prompts."""
from __future__ import annotations

from typing import Any, Dict, List

from src.crypt_research.operator_discovery import discover_operators


def analyze_cryptarithm_ambiguity(
    examples: List[Dict[str, str]],
    question: str
) -> str:
    """Classify a cryptarithm example into solvability categories.

    Categories:
        - deterministic
        - partially_deterministic
        - ambiguous
        - unsolvable

    Args:
        examples (list[dict]): Examples list.
        question (str): Question string.

    Returns:
        str: Category classification.
    """
    op_map = discover_operators(examples)
    
    if len(question) != 5:
        return "unsolvable"

    q_op = question[2]
    
    # Check if question operator is seen
    if q_op in op_map:
        behavior = op_map[q_op]
        if behavior == "ambiguous":
            return "ambiguous"
        elif behavior == "inconsistent":
            return "unsolvable"
        else:
            return "deterministic"
    else:
        # Question operator has never been seen in examples
        # We default to concatenation, which is a guess (partially deterministic/guess needed)
        # Check if examples are generally consistent
        if any(v == "inconsistent" for v in op_map.values()):
            return "unsolvable"
        return "partially_deterministic"
