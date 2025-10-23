from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from .types import Budget


@dataclass
class BudgetController:
    """Tracks usage and enforces simple stopping criteria."""

    budget: Budget
    start_time: float = field(default_factory=perf_counter)
    trials: int = 0
    cost: float = 0.0
    tokens: int = 0
    calls: int = 0
    best_fitness: float = float("-inf")
    no_improve: int = 0
    _stop_reason: str | None = None

    def update(self, *, result: Any | None = None, fitness: float | None = None) -> None:
        self.trials += 1
        if fitness is not None and fitness > self.best_fitness:
            self.best_fitness = fitness
            self.no_improve = 0
        else:
            self.no_improve += 1
        if result is not None:
            try:
                self.cost += float(getattr(result, "cost", 0.0) or 0.0)
            except Exception:
                pass

    def should_stop(self) -> bool:
        if self.budget.max_trials is not None and self.trials >= self.budget.max_trials:
            self._stop_reason = "max_trials"
            return True
        if (
            self.budget.max_time_sec is not None
            and (perf_counter() - self.start_time) > self.budget.max_time_sec
        ):
            self._stop_reason = "max_time"
            return True
        if self.budget.patience is not None and self.no_improve >= self.budget.patience:
            self._stop_reason = "patience"
            return True
        if self.budget.max_cost is not None and self.cost >= self.budget.max_cost:
            self._stop_reason = "max_cost"
            return True
        return False

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    def snapshot(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "cost": self.cost,
            "tokens": self.tokens,
            "calls": self.calls,
            "best_fitness": self.best_fitness,
            "no_improve": self.no_improve,
            "elapsed": perf_counter() - self.start_time,
        }
