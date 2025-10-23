from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .spec import FitnessSpec


def compute_fitness_from_metrics(
    metrics: Dict[str, float], spec: FitnessSpec
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute a single fitness value from metrics using a FitnessSpec.

    Returns (fitness, components) where components capture each metric's
    contribution for observability.
    """
    components: List[Dict[str, Any]] = []
    # Threshold check first
    if spec.hard_fail_on_threshold:
        for m in spec.metrics:
            if m.threshold is None:
                continue
            val = metrics.get(m.name)
            if val is None:
                continue
            if m.maximize:
                if val < m.threshold:
                    # Hard fail
                    return 0.0, _components(metrics, spec, hard_fail=m.name)
            else:
                if val > m.threshold:
                    return 0.0, _components(metrics, spec, hard_fail=m.name)

    fitness = 0.0
    for m in spec.metrics:
        val = metrics.get(m.name)
        if val is None:
            continue
        if not m.maximize:
            val = 1.0 - val
        contribution = m.weight * val
        components.append(
            {
                "name": m.name,
                "value": metrics.get(m.name),
                "weight": m.weight,
                "maximize": m.maximize,
                "contribution": contribution,
            }
        )
        fitness += contribution

    return fitness, components


def _components(
    metrics: Dict[str, float], spec: FitnessSpec, hard_fail: str | None
) -> List[Dict[str, Any]]:
    comps: List[Dict[str, Any]] = []
    for m in spec.metrics:
        val = metrics.get(m.name)
        comps.append(
            {
                "name": m.name,
                "value": val,
                "weight": m.weight,
                "maximize": m.maximize,
                "contribution": 0.0,
                "hard_fail": (m.name == hard_fail),
            }
        )
    return comps


__all__ = ["compute_fitness_from_metrics"]
