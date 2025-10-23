from __future__ import annotations

import random
from typing import Any


class RandomSearch:
    """Sample parameters from simple distributions.

    Space format:
      - name: [v1, v2, ...] (categorical)
      - name: (low, high) (uniform float)
      - name: (low, high, int) (uniform int)
    """

    def __init__(self, space: dict[str, Any], seed: int | None = None):
        self.space = space
        self.rng = random.Random(seed)

    def _sample_one(self, spec: Any) -> Any:
        if isinstance(spec, (list, tuple)):
            if isinstance(spec, list):
                return self.rng.choice(spec)
            # tuple
            if len(spec) == 2:
                low, high = spec
                return self.rng.uniform(float(low), float(high))
            if len(spec) == 3:
                low, high, kind = spec
                if kind is int:
                    return self.rng.randint(int(low), int(high))
        # Fallback: constant
        return spec

    def suggest(self, n: int = 1) -> list[dict[str, Any]]:
        batch = []
        for _ in range(n):
            params = {k: self._sample_one(v) for k, v in self.space.items()}
            batch.append(params)
        return batch
