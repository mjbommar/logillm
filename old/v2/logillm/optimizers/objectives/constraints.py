from __future__ import annotations

from collections.abc import Mapping

from ..base import Constraint


def lte(metric_name: str, bound: float) -> Constraint:
    def _c(metrics: Mapping[str, float]) -> bool:
        return metrics.get(metric_name, float("inf")) <= bound

    return _c


def gte(metric_name: str, bound: float) -> Constraint:
    def _c(metrics: Mapping[str, float]) -> bool:
        return metrics.get(metric_name, float("-inf")) >= bound

    return _c


def eq(metric_name: str, target: float, tol: float = 1e-9) -> Constraint:
    def _c(metrics: Mapping[str, float]) -> bool:
        return abs(metrics.get(metric_name, float("nan")) - target) <= tol

    return _c
