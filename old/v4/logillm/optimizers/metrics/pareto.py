from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


def _dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    if not a or not b:
        return False
    keys = set(a.keys()) & set(b.keys())
    if not keys:
        return False
    ge_all = all(a[k] >= b[k] for k in keys)
    gt_any = any(a[k] > b[k] for k in keys)
    return ge_all and gt_any


def _normalize(m: dict[str, float], directions: dict[str, int]) -> dict[str, float]:
    return {k: float(v) * float(directions.get(k, 1)) for k, v in m.items()}


@dataclass
class ParetoFrontier:
    keys: Iterable[str]
    # directions maps metric name -> +1 for maximize, -1 for minimize
    directions: dict[str, int]
    points: list[tuple[str, dict[str, float]]] = field(default_factory=list)

    def update(self, trial_id: str, metrics: dict[str, float]) -> None:
        vec = {k: float(metrics.get(k, 0.0)) for k in self.keys}
        # Discard dominated points
        new_points: list[tuple[str, dict[str, float]]] = []
        for tid, met in self.points:
            if _dominates(_normalize(vec, self.directions), _normalize(met, self.directions)):
                continue
            new_points.append((tid, met))
        # Add if not dominated by any existing
        if not any(
            _dominates(_normalize(m, self.directions), _normalize(vec, self.directions))
            for _, m in new_points
        ):
            new_points.append((trial_id, vec))
        self.points = new_points

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"trial": tid, "metrics": m} for tid, m in self.points]


__all__ = ["ParetoFrontier"]
