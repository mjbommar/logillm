from __future__ import annotations

from dataclasses import dataclass

from ..base import Constraint, MetricDirection
from ..metrics.aggregators import mean as agg_mean
from ..metrics.reliability import bootstrap_mean
from ..metrics.spec import MetricSpec


@dataclass
class Objective:
    """Single-objective composition of metrics with optional weights and constraints."""

    metrics: list[MetricSpec]
    weights: dict[str, float] | None = None
    constraints: list[Constraint] | None = None

    def score(
        self, item_results: list[dict[str, float]]
    ) -> tuple[float, dict[str, float], dict[str, bool]]:
        # Aggregate per metric
        metrics_agg: dict[str, float] = {}
        for spec in self.metrics:
            vals = [res.get(spec.name, 0.0) for res in item_results]
            # Apply reliability-aware aggregation when configured
            if spec.reliability.name.lower() == "bootstrap" and spec.aggregator is agg_mean:
                metrics_agg[spec.name] = bootstrap_mean(vals, samples=spec.bootstrap_samples or 100)
            else:
                metrics_agg[spec.name] = spec.aggregator(vals)

        # Combine to fitness
        fitness = 0.0
        for spec in self.metrics:
            val = metrics_agg[spec.name]
            # Convert to a maximization signal
            if spec.direction == MetricDirection.MINIMIZE:
                val = -val
            w = self.weights.get(spec.name, 1.0) if self.weights else 1.0
            fitness += w * val

        # Evaluate constraints
        cons: dict[str, bool] = {}
        for i, c in enumerate(self.constraints or []):
            cons[f"constraint_{i}"] = bool(c(metrics_agg))

        return fitness, metrics_agg, cons


@dataclass
class MultiObjective:
    """Lexicographic multi-objective: fitness dominated by the first objective.

    We report metrics for all objectives with `obj{idx}.` prefixes, but return
    the fitness of the first objective to keep ordering lexicographic.
    """

    objectives: list[Objective]

    def score(
        self, item_results: list[dict[str, float]]
    ) -> tuple[float, dict[str, float], dict[str, bool]]:
        if not self.objectives:
            return 0.0, {}, {}

        metrics: dict[str, float] = {}
        constraints: dict[str, bool] = {}

        # First objective determines fitness
        f0, m0, c0 = self.objectives[0].score(item_results)
        metrics.update({f"obj0.{k}": v for k, v in m0.items()})
        constraints.update({f"obj0.{k}": v for k, v in c0.items()})

        # Remaining objectives contribute only to reporting
        for idx, obj in enumerate(self.objectives[1:], start=1):
            f, m, c = obj.score(item_results)
            metrics.update({f"obj{idx}.{k}": v for k, v in m.items()})
            constraints.update({f"obj{idx}.{k}": v for k, v in c.items()})

        return f0, metrics, constraints
