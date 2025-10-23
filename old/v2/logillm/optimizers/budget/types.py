from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Budget:
    """Lightweight budget configuration shared by optimizer and controller.

    Placed in a separate module to avoid circular imports between
    `base` (which defines the optimizer loop) and `budget.controller`
    (which enforces stopping criteria).
    """

    max_trials: int | None = None
    max_cost: float | None = None
    max_tokens: int | None = None
    max_calls: int | None = None
    max_time_sec: float | None = None
    patience: int | None = None


__all__ = ["Budget"]

