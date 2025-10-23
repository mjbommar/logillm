from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Budget:
    """Simple budget for optimization runs.

    - max_trials: cap on number of evaluated trials
    - max_time_sec: wall-clock cap in seconds
    - max_cost: aggregate token cost cap (provider-reported currency units)
    - patience: number of non-improving trials before early stop
    """

    max_trials: Optional[int] = None
    max_time_sec: Optional[float] = None
    max_cost: Optional[float] = None
    patience: Optional[int] = None


__all__ = ["Budget"]
