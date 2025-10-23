from __future__ import annotations

import math
import random
from typing import Any


class SimpleBayesianSearch:
    """Lightweight Bayesian optimizer over simple spaces (zero dependencies).

    Uses kernel regression (RBF) as a surrogate and UCB/EI acquisitions over
    a random candidate set each iteration. Falls back to random during warmup.

    Space format:
      - name: [v1, v2, ...] (categorical)
      - name: (low, high) (uniform float)
      - name: (low, high, int) (uniform int)
      - any other value is treated as a constant
    """

    def __init__(
        self,
        space: dict[str, Any],
        *,
        n_warmup: int = 10,
        n_candidates: int = 200,
        exploration_weight: float = 0.1,
        kernel_bandwidth: float = 0.1,
        seed: int | None = None,
        acquisition: str = "ucb",  # "ucb", "ei", "pi"
    ):
        self.space = dict(space)
        self.n_warmup = max(1, int(n_warmup))
        self.n_candidates = max(1, int(n_candidates))
        self.exploration_weight = float(exploration_weight)
        self.kernel_bandwidth = float(kernel_bandwidth)
        self.acquisition = acquisition
        self.rng = random.Random(seed)

        self.observations: list[tuple[dict[str, Any], float]] = []
        self.best_score = -float("inf")
        self.best_config: dict[str, Any] | None = None

    # --- Public API ---
    def suggest(self, n: int = 1) -> list[dict[str, Any]]:
        return [self._suggest_one() for _ in range(n)]

    def update(self, config: dict[str, Any], score: float) -> None:
        self.observations.append((dict(config), float(score)))
        if score > self.best_score:
            self.best_score = float(score)
            self.best_config = dict(config)

    # --- Suggestion internals ---
    def _suggest_one(self) -> dict[str, Any]:
        # Warmup
        if len(self.observations) < self.n_warmup:
            return self._random_sample()

        # Generate candidate set
        candidates = [self._random_sample() for _ in range(self.n_candidates)]
        scores = [self._acquisition(c) for c in candidates]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return candidates[best_idx]

    def _acquisition(self, cfg: dict[str, Any]) -> float:
        mu, sigma = self._predict(cfg)
        if self.acquisition == "ei":
            # Expected Improvement (maximize). Handle sigma=0.
            if sigma <= 1e-9:
                return max(0.0, mu - self.best_score)
            z = (mu - self.best_score) / sigma
            return (mu - self.best_score) * self._norm_cdf(z) + sigma * self._norm_pdf(z)
        if self.acquisition == "pi":
            if sigma <= 1e-9:
                return 1.0 if mu > self.best_score else 0.0
            z = (mu - self.best_score) / sigma
            return self._norm_cdf(z)
        # UCB by default
        return mu + self.exploration_weight * sigma

    # --- Surrogate model ---
    def _predict(self, cfg: dict[str, Any]) -> tuple[float, float]:
        if not self.observations:
            return 0.0, 1.0
        weights: list[float] = []
        vals: list[float] = []
        for obs_cfg, obs_score in self.observations:
            d = self._distance(cfg, obs_cfg)
            # RBF kernel k = exp(-d^2 / (2*sigma^2))
            w = math.exp(-(d**2) / (2 * (self.kernel_bandwidth**2))) if self.kernel_bandwidth > 0 else 1.0
            weights.append(w)
            vals.append(obs_score)
        total = sum(weights)
        if total <= 0:
            return 0.0, 1.0
        weights = [w / total for w in weights]
        mu = sum(w * v for w, v in zip(weights, vals))
        var = sum(w * (v - mu) ** 2 for w, v in zip(weights, vals))
        sigma = math.sqrt(var) if var > 0 else 0.1
        # Increase uncertainty in sparse regions (based on max weight)
        max_w = max(weights) if weights else 0.0
        sigma *= 1.0 + (1.0 - max_w)
        return mu, sigma

    # --- Space helpers ---
    def _random_sample(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        for k, spec in self.space.items():
            cfg[k] = self._sample_one(spec)
        return cfg

    def _sample_one(self, spec: Any) -> Any:
        if isinstance(spec, list):
            return self.rng.choice(spec) if spec else None
        if isinstance(spec, tuple):
            if len(spec) == 2:
                low, high = float(spec[0]), float(spec[1])
                return self.rng.uniform(low, high) if high >= low else self.rng.uniform(high, low)
            if len(spec) == 3 and spec[2] is int:
                low, high = int(spec[0]), int(spec[1])
                if low > high:
                    low, high = high, low
                return self.rng.randint(low, high)
        return spec

    def _distance(self, a: dict[str, Any], b: dict[str, Any]) -> float:
        # Normalized Euclidean for numeric; Hamming for categorical/bool
        acc = 0.0
        n = 0
        for k, spec in self.space.items():
            va = a.get(k)
            vb = b.get(k)
            if isinstance(spec, tuple):
                if len(spec) == 2:
                    lo, hi = float(spec[0]), float(spec[1])
                    if hi == lo:
                        continue
                    da = abs(float(va) - float(vb)) / abs(hi - lo)
                    acc += da * da
                    n += 1
                elif len(spec) == 3 and spec[2] is int:
                    lo, hi = int(spec[0]), int(spec[1])
                    if hi == lo:
                        continue
                    da = abs(int(va) - int(vb)) / max(1, abs(hi - lo))
                    acc += da * da
                    n += 1
            else:
                # Categorical/bool/constant: Hamming distance
                acc += 0.0 if va == vb else 1.0
                n += 1
        if n == 0:
            return 0.0
        return math.sqrt(acc / n)

    # --- Normal helpers ---
    @staticmethod
    def _norm_pdf(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    @staticmethod
    def _norm_cdf(x: float) -> float:
        # Using error function approximation
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


__all__ = ["SimpleBayesianSearch"]

