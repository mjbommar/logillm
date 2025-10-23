from __future__ import annotations

from dataclasses import dataclass

from ..base import Aggregator, MetricDirection, ReliabilityMode, Scorer


@dataclass
class MetricSpec:
    """Specification for a metric used by an Objective.

    - name: logical name
    - direction: maximize or minimize
    - scorer: callable mapping (y_pred, y_true, item) -> float
    - aggregator: function to combine per-item scores
    - weight: optional weight when combining
    - reliability: strategy to stabilize scores (unused in minimal core)
    """

    name: str
    direction: MetricDirection
    scorer: Scorer
    aggregator: Aggregator
    weight: float | None = None
    reliability: ReliabilityMode = ReliabilityMode.NONE
    repeats: int | None = None
    bootstrap_samples: int | None = None
