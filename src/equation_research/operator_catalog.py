"""Operator catalog for equation research."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def get_operator_type(op_name: str) -> str:
    """Classify the operator name into arithmetic, digit, concatenation, or reverse.

    Args:
        op_name (str): Operation name like 'addition', 'cross multiply', 'reverse division'.

    Returns:
        str: Classification ('arithmetic', 'digit_operation', 'concatenation', or 'other')
    """
    op_lower = op_name.lower()
    if "concat" in op_lower:
        return "concatenation"
    if "digit" in op_lower or "cross" in op_lower or "determinant" in op_lower:
        return "digit_operation"
    if any(x in op_lower for x in ("add", "sub", "multiply", "div", "mod", "diff")):
        return "arithmetic"
    return "other"
