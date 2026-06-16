"""Symbol graph representation for cryptarithm equations."""
from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple


class SymbolGraph:
    def __init__(self, examples: List[Dict[str, str]]) -> None:
        self.adj: Dict[str, Set[str]] = {}
        self.build_graph(examples)

    def build_graph(self, examples: List[Dict[str, str]]) -> None:
        for ex in examples:
            inp = ex["input_value"]
            out = ex["output_value"]
            # Connect characters to the output symbols to track transition dependencies
            for ch in inp:
                if ch not in self.adj:
                    self.adj[ch] = set()
                for och in out:
                    self.adj[ch].add(och)

    def has_path(self, start: str, end: str) -> bool:
        if start not in self.adj:
            return False
        visited = set()
        queue = [start]
        while queue:
            curr = queue.pop(0)
            if curr == end:
                return True
            visited.add(curr)
            for neighbor in self.adj.get(curr, set()):
                if neighbor not in visited:
                    queue.append(neighbor)
        return False
