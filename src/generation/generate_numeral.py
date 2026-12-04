"""Synthetic data generator for Roman numerals."""
from __future__ import annotations

import random
from typing import Any, Dict, Optional

from src.solvers.numeral_solver import arabic_to_roman


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one numeral conversion sample.

    Args:
        difficulty (int): 1 (range 1-100), 2 (range 100-1000), 3 (range 1000-3999)
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {"prompt": str, "answer": str, "metadata": dict}
    """
    if seed is not None:
        random.seed(seed)

    if difficulty == 1:
        num_range = (1, 100)
    elif difficulty == 2:
        num_range = (100, 1000)
    else:
        num_range = (1000, 3999)

    # Pick 4 random distinct example numbers and 1 question number
    all_nums = random.sample(range(num_range[0], num_range[1] + 1), 5)
    ex_nums = all_nums[:4]
    q_num = all_nums[4]

    examples = []
    ex_lines = []
    for n in ex_nums:
        rom = arabic_to_roman(n)
        examples.append({"input_value": str(n), "output_value": rom})
        ex_lines.append(f"{n} -> {rom}")

    ans = arabic_to_roman(q_num)
    prompt = (
        "In Alice's Wonderland, numbers are secretly converted into a different numeral system. "
        "Some examples are given below:\n"
        + "\n".join(ex_lines)
        + f"\nNow, write the number {q_num} in the Wonderland numeral system."
    )

    return {
        "prompt": prompt,
        "answer": ans,
        "metadata": {
            "difficulty": difficulty,
            "examples": examples,
            "question": str(q_num)
        }
    }


if __name__ == "__main__":
    # Test generation
    sample = generate_one(difficulty=2, seed=42)
    print("PROMPT:")
    print(sample["prompt"])
    print("ANSWER:", sample["answer"])
