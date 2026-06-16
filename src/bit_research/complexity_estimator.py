"""Complexity estimator for bit rules."""
from __future__ import annotations

import re
from typing import Any, Dict, List


def estimate_rule_complexity(rules: List[str]) -> Dict[str, Any]:
    """Estimate complexity metrics for a list of 8 bit rules.

    Args:
        rules (list[str]): Mined rules for the 8 bits.

    Returns:
        dict: Complexity and depth metrics.
    """
    total_complexity = 0.0
    total_depth = 0.0
    num_pair_ops = 0
    has_default = False

    for bit_idx, r in enumerate(rules):
        if r == "default 1" or r == "DEFAULT":
            has_default = True
            continue

        # Check family
        if r.startswith(("XOR-NOT", "AND-NOT", "OR-NOT")):
            total_complexity += 4.0
            num_pair_ops += 1
            # Extract operands (e.g. XOR-NOT01 -> 0 and 1)
            m = re.findall(r"\d", r)
            if len(m) == 2:
                p, s = int(m[0]), int(m[1])
                total_depth += min((p - s) % 8, (s - p) % 8)
        elif r.startswith(("XOR", "AND", "OR")):
            total_complexity += 3.0
            num_pair_ops += 1
            m = re.findall(r"\d", r)
            if len(m) == 2:
                p, s = int(m[0]), int(m[1])
                total_depth += min((p - s) % 8, (s - p) % 8)
        elif r.startswith("NOT"):
            total_complexity += 2.0
            m = re.findall(r"\d", r)
            if m:
                p = int(m[0])
                total_depth += min((p - bit_idx) % 8, (bit_idx - p) % 8)
        elif r.startswith("I"):
            total_complexity += 1.0
            m = re.findall(r"\d", r)
            if m:
                p = int(m[0])
                total_depth += min((p - bit_idx) % 8, (bit_idx - p) % 8)
        elif r.startswith("C"):
            # Constant
            total_complexity += 0.0

    determinism = "deterministic" if not has_default else "partially_deterministic"

    return {
        "complexity_score": total_complexity,
        "operator_depth": total_depth,
        "num_pair_operators": num_pair_ops,
        "determinism": determinism
    }
