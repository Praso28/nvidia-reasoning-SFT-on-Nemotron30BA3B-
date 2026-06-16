"""Abstract base class for solvers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseSolver(ABC):
    @abstractmethod
    def solve(self, prompt: str) -> Dict[str, Any]:
        """Solve the prompt.

        Args:
            prompt (str): The raw prompt string.

        Returns:
            dict: {
                "answer": str,
                "confidence": float,
                "metadata": dict
            }
        """
        pass
