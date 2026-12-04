"""Synthetic data generator for the substitution-cipher puzzles.

Plaintext is built from the shared Wonderland vocabulary in src/solvers/wonderland.txt,
encrypted with a random letter permutation.
"""
from __future__ import annotations

import random
import string
from pathlib import Path
from typing import Any, Dict, List, Optional

_VOCAB_PATH = Path(__file__).resolve().parent.parent / "solvers" / "wonderland.txt"


def _vocab() -> List[str]:
    with _VOCAB_PATH.open(encoding="utf-8") as f:
        return [w.strip().lower() for w in f if w.strip()]


def generate_one(difficulty: int = 1, seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate one cipher puzzle in the competition's prompt layout.

    Args:
        difficulty: number of example sentences shrinks as difficulty grows (6, 4, 3),
            so harder puzzles leave more letters to be inferred from the vocabulary.
        seed: Random seed for reproducibility.

    Returns:
        dict: {"prompt": str, "answer": str, "metadata": dict}
    """
    rng = random.Random(seed)
    letters = list(string.ascii_lowercase)
    shuffled = letters[:]
    rng.shuffle(shuffled)
    key = dict(zip(letters, shuffled))

    def enc(text: str) -> str:
        return "".join(key.get(c, c) for c in text)

    vocab = _vocab()
    n_examples = {1: 6, 2: 4}.get(difficulty, 3)
    sentences = [" ".join(rng.choice(vocab) for _ in range(rng.randint(3, 5))) for _ in range(n_examples)]
    seen = set("".join(sentences))
    # Prefer question words whose letters were all seen, so the puzzle is solvable from the examples alone.
    pool = [w for w in vocab if set(w) <= seen] or vocab
    question = " ".join(rng.choice(pool) for _ in range(rng.randint(2, 4)))

    prompt = (
        "In Alice's Wonderland, secret encryption rules are used on text. Here are some examples:\n"
        + "\n".join(f"{enc(s)} -> {s}" for s in sentences)
        + f"\nNow, decrypt the following text: {enc(question)}"
    )
    return {"prompt": prompt, "answer": question, "metadata": {"difficulty": difficulty, "key": key}}


if __name__ == "__main__":
    s = generate_one(seed=42)
    print(s["prompt"])
    print("ANSWER:", s["answer"])
