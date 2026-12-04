"""Synthetic data generator for unit conversion (output = factor * input)."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one unit-conversion puzzle in the competition's prompt layout.

    Args:
        difficulty: 1 (factor in [0.5, 2]), 2 (factor in [0.2, 5]), 3 (factor in [0.1, 10]).
        seed: Random seed for reproducibility.

    Returns:
        dict: {"prompt": str, "answer": str, "metadata": dict}
    """
    rng = random.Random(seed)
    lo, hi = {1: (0.5, 2.0), 2: (0.2, 5.0)}.get(difficulty, (0.1, 10.0))
    factor = rng.uniform(lo, hi)

    values = [round(rng.uniform(5.0, 50.0), 2) for _ in range(5)]
    ex_lines = [f"{v} m becomes {factor * v:.2f}" for v in values[:4]]
    q = values[4]
    answer = f"{factor * q:.2f}"

    prompt = (
        "In Alice's Wonderland, a secret unit conversion is applied to measurements. For example:\n"
        + "\n".join(ex_lines)
        + f"\nNow, convert the following measurement: {q} m"
    )
    return {"prompt": prompt, "answer": answer, "metadata": {"difficulty": difficulty, "factor": factor}}


if __name__ == "__main__":
    s = generate_one(seed=42)
    print(s["prompt"])
    print("ANSWER:", s["answer"])
