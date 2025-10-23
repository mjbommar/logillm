from __future__ import annotations

import random
from typing import Any


class LatinHypercubeSearch:
    """Latin Hypercube Sampling over simple parameter spaces.

    Space format:
      - name: [v1, v2, ...] (categorical)
      - name: (low, high) (uniform float)
      - name: (low, high, int) (uniform int)
      - any other value is treated as a constant
    """

    def __init__(self, space: dict[str, Any], *, n_samples: int = 100, seed: int | None = None):
        self.space = dict(space)
        self.n_samples = max(1, int(n_samples))
        self.rng = random.Random(seed)
        self._samples: list[dict[str, Any]] = []
        self._idx = 0
        self._generate()

    def _generate(self) -> None:
        # Build per-parameter sample lists of length n_samples
        per_param: dict[str, list[Any]] = {}
        for name, spec in self.space.items():
            per_param[name] = self._lhs_column(spec, self.n_samples)
            # Independent random permutation per-dimension
            self.rng.shuffle(per_param[name])

        # Stitch columns into configurations row-wise
        self._samples = []
        for i in range(self.n_samples):
            cfg = {name: per_param[name][i] for name in self.space.keys()}
            self._samples.append(cfg)
        self._idx = 0

    def _lhs_column(self, spec: Any, n: int) -> list[Any]:
        # Categorical list
        if isinstance(spec, list):
            if not spec:
                return [None] * n
            return [self.rng.choice(spec) for _ in range(n)]
        # Tuple specs
        if isinstance(spec, tuple):
            if len(spec) == 2:
                low, high = float(spec[0]), float(spec[1])
                # Divide range into n intervals and sample within each
                vals = []
                width = (high - low) / n if n > 0 else 0.0
                for i in range(n):
                    a = low + i * width
                    b = low + (i + 1) * width
                    # Sample within [a, b)
                    vals.append(self.rng.uniform(a, b if b > a else a))
                return vals
            if len(spec) == 3 and spec[2] is int:
                low, high = int(spec[0]), int(spec[1])
                if low > high:
                    low, high = high, low
                # Map n intervals to integer range with jitter
                vals = []
                for i in range(n):
                    frac = (i + self.rng.random()) / n
                    x = int(low + frac * (high - low + 1))
                    x = max(low, min(high, x))
                    vals.append(x)
                return vals
        # Constant fallback
        return [spec for _ in range(n)]

    def suggest(self, n: int = 1) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        for _ in range(n):
            if self._idx >= len(self._samples):
                # Regenerate a fresh LHS if exhausted
                self._generate()
            batch.append(self._samples[self._idx])
            self._idx += 1
        return batch


__all__ = ["LatinHypercubeSearch"]

