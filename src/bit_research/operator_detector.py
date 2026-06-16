"""Bit operator detector.

Classifies a rule candidate into operator families.
"""
from __future__ import annotations

from typing import Any, Dict


def detect_operator_family(expr: str) -> str:
    """Detect the operator family of an expression string.

    Args:
        expr (str): Expression like 'XOR01', 'NOT3', 'I2', 'C0', 'C1'.

    Returns:
        str: Family name (e.g. 'XOR', 'NOT', 'Identity', 'Constant', etc.)
    """
    if expr.startswith("XOR-NOT"):
        return "XOR-NOT"
    if expr.startswith("AND-NOT"):
        return "AND-NOT"
    if expr.startswith("OR-NOT"):
        return "OR-NOT"
    if expr.startswith("XOR"):
        return "XOR"
    if expr.startswith("AND"):
        return "AND"
    if expr.startswith("OR"):
        return "OR"
    if expr.startswith("NOT"):
        return "NOT"
    if expr.startswith("I"):
        return "Identity"
    if expr.startswith("C0") or expr == "0":
        return "Constant 0"
    if expr.startswith("C1") or expr == "1" or expr == "default 1":
        return "Constant 1"
    return "Unknown"
