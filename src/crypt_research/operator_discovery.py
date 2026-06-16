"""Cryptarithm operator discovery."""
from __future__ import annotations

from typing import Any, Dict, List


def discover_operators(examples: List[Dict[str, str]]) -> Dict[str, str]:
    """Analyze examples to map operators to their concatenation behaviors.

    Returns:
        dict: Operator -> 'fwd', 'rev', 'ambiguous', or 'inconsistent'
    """
    by_op: Dict[str, List[Dict[str, str]]] = {}
    for ex in examples:
        inp = ex["input_value"]
        if len(inp) == 5:
            op = inp[2]
            by_op.setdefault(op, []).append(ex)

    op_map = {}
    for op, op_exs in by_op.items():
        is_fwd_all = True
        is_rev_all = True
        
        for ex in op_exs:
            inp = ex["input_value"]
            out = ex["output_value"]
            a = inp[0:2]
            b = inp[3:5]
            
            if out != a + b:
                is_fwd_all = False
            if out != b + a:
                is_rev_all = False

        if is_fwd_all and is_rev_all:
            # Both rules fit because A == B or empty
            op_map[op] = "ambiguous"
        elif is_fwd_all:
            op_map[op] = "fwd"
        elif is_rev_all:
            op_map[op] = "rev"
        else:
            op_map[op] = "inconsistent"

    return op_map
