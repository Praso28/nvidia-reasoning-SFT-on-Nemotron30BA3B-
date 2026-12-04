"""Answer comparison shared by the benchmark, the dataset builder and the tests.

Kept dependency-free so it also runs in the browser demo (Pyodide).
"""
from __future__ import annotations

import math
import re


def compare_answers(ground_truth: str, predicted: str) -> bool:
    """Exact match for bit strings, 1% relative tolerance for numbers, case-insensitive otherwise."""
    gt = str(ground_truth).strip()
    pred = str(predicted).strip()

    if not gt or not pred:
        return False

    if re.fullmatch(r"[01]+", gt):
        return pred.lower() == gt.lower()

    try:
        gt_val = float(gt)
        pred_val = float(pred)
        return math.isclose(gt_val, pred_val, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return pred.lower() == gt.lower()
