"""Synthetic data generator for the modified-gravity puzzles (d = 0.5 * g * t^2)."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one gravity puzzle in the competition's prompt layout.

    Args:
        difficulty: 1 (g in [5, 15]), 2 (g in [2, 20]), 3 (g in [1, 30]).
        seed: Random seed for reproducibility.

    Returns:
        dict: {"prompt": str, "answer": str, "metadata": dict}
    """
    rng = random.Random(seed)
    lo, hi = {1: (5.0, 15.0), 2: (2.0, 20.0)}.get(difficulty, (1.0, 30.0))
    g = rng.uniform(lo, hi)

    times = [round(rng.uniform(1.0, 5.0), 2) for _ in range(5)]
    ex_lines = [f"For t = {t}s, distance = {0.5 * g * t * t:.2f} m" for t in times[:4]]
    q = times[4]
    answer = f"{0.5 * g * q * q:.2f}"

    prompt = (
        "In Alice's Wonderland, the gravitational constant has been secretly changed. "
        "Here are some example observations:\n"
        + "\n".join(ex_lines)
        + f"\nNow, determine the falling distance for t = {q}s given d = 0.5*g*t^2."
    )
    return {"prompt": prompt, "answer": answer, "metadata": {"difficulty": difficulty, "g": g}}


if __name__ == "__main__":
    s = generate_one(seed=42)
    print(s["prompt"])
    print("ANSWER:", s["answer"])
