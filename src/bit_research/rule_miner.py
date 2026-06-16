"""Rule miner for bit manipulation prompts."""
from __future__ import annotations

from typing import Any, Dict, List

from src.solvers.bit_solver import BitSolver


class RuleMiner:
    def __init__(self) -> None:
        self.solver = BitSolver()

    def mine_rules(self, prompt: str) -> List[str]:
        """Mine the rules for a given prompt.

        Returns:
            list[str]: Mined expressions for the 8 bits.
        """
        res = self.solver.solve(prompt)
        if res["confidence"] > 0:
            return res["metadata"]["rules"]
        return ["default 1"] * 8
