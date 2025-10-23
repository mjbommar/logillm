from __future__ import annotations

from statistics import median as _median


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: list[float]) -> float:
    return _median(values) if values else 0.0


def trimmed_mean(values: list[float], p: float = 0.1) -> float:
    if not values:
        return 0.0
    if not 0 <= p < 0.5:
        raise ValueError("p must be in [0, 0.5)")
    n = len(values)
    k = int(n * p)
    sorted_vals = sorted(values)
    trimmed = sorted_vals[k : n - k] if n - k > k else sorted_vals
    return mean(trimmed)


def quantile(values: list[float], q: float = 0.5) -> float:
    if not values:
        return 0.0
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    sorted_vals = sorted(values)
    idx = int(q * (len(sorted_vals) - 1))
    return sorted_vals[idx]
