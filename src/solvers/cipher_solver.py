"""Cipher solver using substitution cipher and wonderland dictionary search."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from src.parsers.prompt_parser import parse_prompt
from src.solvers.base_solver import BaseSolver

_WONDERLAND_PATH = Path(__file__).parent / "wonderland.txt"


@lru_cache(maxsize=1)
def _load_wonderland() -> List[str]:
    """Load the Wonderland word list (sorted)."""
    if not _WONDERLAND_PATH.exists():
        return []
    with _WONDERLAND_PATH.open(encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]
    return sorted(words)


def _word_pattern(word: str) -> Tuple[int, ...]:
    seen: Dict[str, int] = {}
    pattern: List[int] = []
    for char in word:
        if char not in seen:
            seen[char] = len(seen)
        pattern.append(seen[char])
    return tuple(pattern)


def _candidate_words_for_partial(
    partial: str,
    cipher_to_plain: Dict[str, str],
    cipher_word: str,
) -> List[str]:
    """Find wonderland words matching a partial decryption with unknowns."""
    candidates: List[str] = []
    target_len = len(partial)
    target_pattern = _word_pattern(cipher_word)

    for word in _load_wonderland():
        if len(word) != target_len:
            continue
        if _word_pattern(word) != target_pattern:
            continue
        match = True
        for i, ch in enumerate(partial):
            if ch != "?" and ch != word[i]:
                match = False
                break
        if not match:
            continue
        # Check forward consistency only (cipher->plain)
        consistent = True
        for cc, wc in zip(cipher_word, word):
            if cc in cipher_to_plain and cipher_to_plain[cc] != wc:
                consistent = False
                break
        if consistent:
            candidates.append(word)

    candidates.sort()
    return candidates


class CipherSolver(BaseSolver):
    def solve(self, prompt: str) -> Dict[str, Any]:
        parsed = parse_prompt(prompt)
        examples = parsed["examples"]
        question = parsed["question"]

        if not examples or not question:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": "Missing examples or question"}
            }

        try:
            cipher_to_plain: Dict[str, str] = {}
            for ex in examples:
                cipher_words = str(ex["input_value"]).split()
                plain_words = str(ex["output_value"]).split()
                if len(cipher_words) != len(plain_words):
                    continue
                for cw, pw in zip(cipher_words, plain_words):
                    if len(cw) != len(pw):
                        continue
                    for cc, pc in zip(cw, pw):
                        cipher_to_plain[cc] = pc

            question_words = question.split()
            decoded_words: List[str] = [""] * len(question_words)
            unknown_words: List[Tuple[int, str, str]] = []  # (index, cipher_word, partial)

            for i, cw in enumerate(question_words):
                decrypted_chars = []
                has_unknown = False
                for cc in cw:
                    if cc in cipher_to_plain:
                        decrypted_chars.append(cipher_to_plain[cc])
                    else:
                        decrypted_chars.append("?")
                        has_unknown = True
                partial = "".join(decrypted_chars)
                if has_unknown:
                    unknown_words.append((i, cw, partial))
                else:
                    decoded_words[i] = partial

            # Resolve unknown words
            wonderland_set = set(_load_wonderland())
            for idx, cw, _ in unknown_words:
                partial = "".join(
                    cipher_to_plain[cc] if cc in cipher_to_plain else "?" for cc in cw
                )
                candidates = _candidate_words_for_partial(partial, cipher_to_plain, cw)
                
                # Filter candidates: reject those mapping unknown cipher letters to already-mapped plain letters
                unmapped = {
                    c for c in "abcdefghijklmnopqrstuvwxyz" if c not in cipher_to_plain.values()
                }
                remaining = []
                for c in candidates:
                    bad = False
                    for ci, wi in zip(cw, c):
                        if ci not in cipher_to_plain and wi not in unmapped:
                            bad = True
                            break
                    if not bad:
                        remaining.append(c)

                # Prefer wonderland words among remaining
                wonderland_remaining = [c for c in remaining if c in wonderland_set]
                if wonderland_remaining:
                    chosen = wonderland_remaining[0]
                elif remaining:
                    chosen = remaining[0]
                else:
                    # fallback to first candidate if any
                    chosen = candidates[0] if candidates else ""

                if not chosen:
                    return {
                        "answer": "",
                        "confidence": 0.0,
                        "metadata": {"parsed": parsed, "error": f"Failed to decrypt word: {cw}"}
                    }

                decoded_words[idx] = chosen
                for cc, pc in zip(cw, chosen):
                    cipher_to_plain[cc] = pc

            ans = " ".join(decoded_words)
            return {
                "answer": ans,
                "confidence": 1.0,
                "metadata": {"parsed": parsed, "mapping": cipher_to_plain}
            }
        except Exception as e:
            return {
                "answer": "",
                "confidence": 0.0,
                "metadata": {"parsed": parsed, "error": str(e)}
            }
