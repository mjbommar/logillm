from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import StopReason


@dataclass
class OptimizationState:
    trials: list[Any] = field(default_factory=list)  # list[TrialResult]
    best: Any | None = None  # TrialResult
    rng_state: dict | None = None
    pareto_front: list[Any] | None = None
    stop_reason: StopReason | None = None


__all__ = ["OptimizationState"]

