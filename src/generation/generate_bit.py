"""Synthetic data generator for bit manipulation."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from src.solvers.bit_solver import RuleCandidate, _evaluate_rule, N_BITS


def _to_bin(n: int) -> str:
    return format(n, "08b")


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one bit manipulation sample.

    Args:
        difficulty (int): 1 (unary/constant), 2 (symmetric pairs), 3 (asymmetric pairs)
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {"prompt": prompt, "answer": answer, "metadata": dict}
    """
    if seed is not None:
        random.seed(seed)

    # 1) Select Family
    if difficulty == 1:
        fam = random.choice(["I", "NOT", "0", "1"])
    elif difficulty == 2:
        fam = random.choice(["XOR", "OR", "AND"])
    else:
        fam = random.choice(["XOR-NOT", "OR-NOT", "AND-NOT"])

    # 2) Construct rule vector with linear shift stride of 1
    # Random starting primary and secondary offsets
    p_offset = random.randint(0, 7)
    s_offset = random.randint(0, 7) if fam in ("XOR", "OR", "AND", "XOR-NOT", "OR-NOT", "AND-NOT") else None

    rule_vector = []
    for i in range(N_BITS):
        p = (p_offset + i) % N_BITS
        s = (s_offset + i) % N_BITS if s_offset is not None else None
        
        # Build expr name
        if fam in ("0", "1"):
            expr = f"C{fam}"
        elif fam == "I":
            expr = f"I{p}"
        elif fam == "NOT":
            expr = f"NOT{p}"
        else:
            expr = f"{fam}{p}{s}"
            
        rule_vector.append(RuleCandidate(fam, p, s, expr))

    # 3) Generate 8 random distinct 8-bit inputs for examples, and 1 for question
    all_inputs_int = random.sample(range(256), 9)
    ex_inputs = [_to_bin(x) for x in all_inputs_int[:8]]
    q_input = _to_bin(all_inputs_int[8])

    ex_lines = []
    examples = []
    for inp in ex_inputs:
        out_bits = []
        for rule in rule_vector:
            out_bits.append(_evaluate_rule(inp, rule))
        out = "".join(out_bits)
        examples.append({"input_value": inp, "output_value": out})
        ex_lines.append(f"{inp} -> {out}")

    q_out_bits = []
    for rule in rule_vector:
        q_out_bits.append(_evaluate_rule(q_input, rule))
    ans = "".join(q_out_bits)

    prompt = (
        "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. "
        "The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        + "\n".join(ex_lines)
        + f"\n\nNow, determine the output for: {q_input}"
    )

    return {
        "prompt": prompt,
        "answer": ans,
        "metadata": {
            "difficulty": difficulty,
            "examples": examples,
            "question": q_input,
            "rule_family": fam,
            "rules": [r.expr for r in rule_vector]
        }
    }


if __name__ == "__main__":
    sample = generate_one(difficulty=2, seed=42)
    print("PROMPT:")
    print(sample["prompt"])
    print("ANSWER:", sample["answer"])
