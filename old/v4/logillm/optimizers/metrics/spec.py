from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MetricSpec:
    """Specification for a single metric in fitness aggregation.

    Assumes metric values are in [0, 1] (or approximately so). If `maximize` is False,
    the contribution is computed as (1 - value) * weight.
    """

    name: str
    weight: float = 1.0
    maximize: bool = True
    threshold: Optional[float] = None  # If provided, can trigger hard fail when violated


@dataclass
class FitnessSpec:
    """Aggregate spec for computing a single fitness value from metrics.

    Currently supports a simple weighted-sum with optional thresholds.
    """

    metrics: List[MetricSpec] = field(default_factory=list)
    hard_fail_on_threshold: bool = True


__all__ = ["MetricSpec", "FitnessSpec"]
