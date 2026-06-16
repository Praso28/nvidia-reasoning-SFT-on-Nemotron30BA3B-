"""Synthetic data generator for numeric equations."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from src.solvers.equation_solver import _all_candidates, _rev


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one equation puzzle.

    Args:
        difficulty (int): 1 (basic math), 2 (math + reversals/formatting), 3 (complex digit operations)
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {"prompt": prompt, "answer": answer, "metadata": dict}
    """
    if seed is not None:
        random.seed(seed)

    # Operators catalog
    op_char = random.choice(["/", "|", "\\", "+", "-", "*"])
    
    # 1) Select rule name
    if difficulty == 1:
        rule_name = random.choice(["addition", "subtraction (a-b)", "multiplication"])
        rev_ops = False
        rev_res = False
        fmt = "num"
    elif difficulty == 2:
        rule_name = random.choice(["addition", "subtraction (a-b)", "reverse subtraction (b-a)", "absolute difference", "multiplication"])
        rev_ops = random.choice([False, True])
        rev_res = random.choice([False, True])
        fmt = random.choice(["num", "neg_prefix", "neg_suffix"])
    else:
        # Digit operations
        rule_name = random.choice(["digit absolute diff", "digit add mod10", "cross multiply", "determinant", "abs determinant"])
        rev_ops = random.choice([False, True])
        rev_res = random.choice([False, True])
        fmt = random.choice(["num", "neg_prefix", "neg_suffix"])

    # Number range based on rule needs (digit operations need exactly 2 digits)
    val_range = (10, 99) if "digit" in rule_name or "cross" in rule_name or "determinant" in rule_name else (1, 100)

    examples = []
    ex_lines = []
    
    # Generate 4 distinct examples
    for _ in range(4):
        a_int = random.randint(val_range[0], val_range[1])
        b_int = random.randint(val_range[0], val_range[1])
        
        sa = str(a_int)
        sb = str(b_int)
        ta = sa[::-1] if rev_ops else sa
        tb = sb[::-1] if rev_ops else sb
        
        # Apply rule candidates
        cands = _all_candidates(int(ta), int(tb), ta, tb)
        raw_res = next(r for name, r in cands if name == rule_name)
        final_res = _rev(raw_res) if rev_res else raw_res
        
        # Format negative
        if fmt == "neg_suffix" and final_res.startswith("-"):
            final_res = final_res[1:] + op_char
        elif fmt == "neg_prefix" and final_res.startswith("-"):
            final_res = op_char + final_res[1:]

        examples.append({"input_value": f"{sa}{op_char}{sb}", "output_value": final_res})
        ex_lines.append(f"{sa}{op_char}{sb} = {final_res}")

    # Generate question
    qa_int = random.randint(val_range[0], val_range[1])
    qb_int = random.randint(val_range[0], val_range[1])
    qsa = str(qa_int)
    qsb = str(qb_int)
    qta = qsa[::-1] if rev_ops else qsa
    qtb = qsb[::-1] if rev_ops else qsb
    
    qcands = _all_candidates(int(qta), int(qtb), qta, qtb)
    q_raw = next(r for name, r in qcands if name == rule_name)
    q_final = _rev(q_raw) if rev_res else q_raw
    
    if fmt == "neg_suffix" and q_final.startswith("-"):
        q_final = q_final[1:] + op_char
    elif fmt == "neg_prefix" and q_final.startswith("-"):
        q_final = op_char + q_final[1:]

    prompt = (
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
        "Below are a few examples:\n"
        + "\n".join(ex_lines)
        + f"\nNow, determine the result for: {qsa}{op_char}{qsb}"
    )

    return {
        "prompt": prompt,
        "answer": q_final,
        "metadata": {
            "difficulty": difficulty,
            "examples": examples,
            "question": f"{qsa}{op_char}{qsb}",
            "rule_name": rule_name,
            "rev_ops": rev_ops,
            "rev_res": rev_res,
            "fmt": fmt
        }
    }


if __name__ == "__main__":
    sample = generate_one(difficulty=2, seed=42)
    print("PROMPT:")
    print(sample["prompt"])
    print("ANSWER:", sample["answer"])
