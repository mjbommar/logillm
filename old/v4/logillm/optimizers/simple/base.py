from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Objective:
    """Objective function wrapper.

    Defaults to a single metric (e.g., accuracy). Optionally penalize cost.
    score = metric_value - alpha_cost * total_cost_usd
    """

    metric: str = "accuracy"
    alpha_cost: float = 0.0
    custom: Callable[[dict[str, Any]], float] | None = None

    def evaluate(self, details: dict[str, Any]) -> float:
        if self.custom:
            return float(self.custom(details))
        metrics = details.get("metrics", {}) or {}
        metric_val = float(metrics.get(self.metric, 0.0))
        cost = float((details.get("usage", {}) or {}).get("total_cost", 0.0))
        return metric_val - (self.alpha_cost * cost)


@dataclass
class Trial:
    """Normalized trial record for all simple optimizers."""

    trial_id: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizeResult:
    """Standard result structure returned by simple optimizers."""

    best_score: float
    best_config: dict[str, Any]
    trials: list[Trial]
    run_id: str | None = None


def to_examples_artifacts(pool: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a pool of {text, category} into signature example artifacts."""
    out: list[dict[str, Any]] = []
    for it in pool:
        text = it.get("text") or it.get("ticket") or it.get("message")
        cat = it.get("category")
        if isinstance(text, str) and isinstance(cat, str):
            out.append({"input": {"text": text}, "output": {"category": cat}})
    return out


__all__ = ["Objective", "Trial", "OptimizeResult", "to_examples_artifacts"]
