from __future__ import annotations

import random
from collections.abc import Iterable


def bootstrap_mean(values: list[float], *, samples: int = 100, seed: int | None = None) -> float:
    """Compute a simple bootstrap estimate of the mean.

    - values: source sample
    - samples: number of bootstrap resamples
    """
    if not values:
        return 0.0
    rng = random.Random(seed)
    n = len(values)
    acc = 0.0
    for _ in range(samples):
        resample = [values[rng.randrange(n)] for _ in range(n)]
        acc += sum(resample) / n
    return acc / samples


def repeated_mean(values: Iterable[float], *, repeats: int = 1) -> float:
    """Average of means over repeated identical measurements.

    Included for API completeness; when values are deterministic, equals mean(values).
    """
    vals = list(values)
    if not vals:
        return 0.0
    base = sum(vals) / len(vals)
    return base  # identical across repeats for deterministic values

