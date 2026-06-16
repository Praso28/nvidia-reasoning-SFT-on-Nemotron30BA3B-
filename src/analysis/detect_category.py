"""Category detection module."""
from __future__ import annotations

from src.parsers.prompt_parser import parse_prompt


def detect_category(prompt: str) -> dict:
    """Detect category of a prompt.

    Returns:
        dict: {"category": str, "confidence": float}
    """
    parsed = parse_prompt(prompt)
    category = parsed["category"]
    confidence = 1.0 if category != "unknown" else 0.0
    return {
        "category": category,
        "confidence": confidence
    }
