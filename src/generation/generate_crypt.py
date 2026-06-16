"""Synthetic data generator for symbolic cryptarithm concatenation."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one cryptarithm puzzle.

    Args:
        difficulty (int): 1 (seen op + forward), 2 (seen op + fwd/rev), 3 (unseen op + fwd/rev)
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {"prompt": prompt, "answer": answer, "metadata": dict}
    """
    if seed is not None:
        random.seed(seed)

    symbols = ["!", "*", "[", "{", "'", '"', "@", "#", "$", "%", "&", "(", ")", "}", "]", "<", ">", "?", "\\", "^", "`", "~", "|", ";", ":"]
    
    op_char = random.choice(["*", "-", "+", "@", "#", "$", "%", "&", "?", "/"])
    
    if difficulty == 1:
        rule_type = "fwd"
    else:
        rule_type = random.choice(["fwd", "rev"])

    examples = []
    ex_lines = []
    
    # Generate 4 examples
    for _ in range(4):
        # Pick 4 random distinct symbols for A0, A1, B0, B1
        chars = random.sample(symbols, 4)
        a0, a1, b0, b1 = chars[0], chars[1], chars[2], chars[3]
        
        inp = f"{a0}{a1}{op_char}{b0}{b1}"
        if rule_type == "fwd":
            out = a0 + a1 + b0 + b1
        else:
            out = b0 + b1 + a0 + a1
            
        examples.append({"input_value": inp, "output_value": out})
        ex_lines.append(f"{inp} = {out}")

    # Generate question
    q_chars = random.sample(symbols, 4)
    qa0, qa1, qb0, qb1 = q_chars[0], q_chars[1], q_chars[2], q_chars[3]
    
    # If difficulty 3, use a different unseen operator in the question
    if difficulty == 3:
        q_op = random.choice([c for c in symbols if c != op_char])
    else:
        q_op = op_char

    q_inp = f"{qa0}{qa1}{q_op}{qb0}{qb1}"
    
    # If q_op is unseen and we default to fwd concatenation:
    if q_op != op_char:
        ans = qa0 + qa1 + qb0 + qb1
    else:
        ans = (qa0 + qa1 + qb0 + qb1) if rule_type == "fwd" else (qb0 + qb1 + qa0 + qa1)

    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        + "\n".join(ex_lines)
        + f"\nNow, determine the result for: {q_inp}"
    )

    return {
        "prompt": prompt,
        "answer": ans,
        "metadata": {
            "difficulty": difficulty,
            "examples": examples,
            "question": q_inp,
            "rule_type": rule_type,
            "seen_op": op_char,
            "question_op": q_op
        }
    }


if __name__ == "__main__":
    sample = generate_one(difficulty=2, seed=42)
    print("PROMPT:")
    print(sample["prompt"])
    print("ANSWER:", sample["answer"])
