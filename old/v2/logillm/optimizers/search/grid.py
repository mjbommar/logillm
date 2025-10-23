from __future__ import annotations

from collections.abc import Iterable
from itertools import product
from typing import Any


class GridSearch:
    """Enumerate the Cartesian product of a discrete parameter space.

    Space format: {name: [v1, v2, ...], ...}
    """

    def __init__(self, space: dict[str, Iterable[Any]]):
        self.space: dict[str, list[Any]] = {k: list(v) for k, v in space.items()}
        self._names = list(self.space.keys())
        self._grid = list(product(*[self.space[k] for k in self._names]))
        self._idx = 0

    def suggest(self, n: int = 1) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        for _ in range(n):
            if self._idx >= len(self._grid):
                break
            vals = self._grid[self._idx]
            self._idx += 1
            params = dict(zip(self._names, vals))
            batch.append(params)
        return batch
