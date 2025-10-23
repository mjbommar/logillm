from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .types import Budget


@dataclass
class BudgetController:
    budget: Budget
    start_time: float = field(default_factory=time.time)
    trials_run: int = 0
    total_cost: float = 0.0
    best_fitness: float = float("-inf")
    no_improve_count: int = 0
    stop_reason: Optional[str] = None

    def update(self, *, fitness: Optional[float] = None, cost_increment: float = 0.0) -> None:
        """Update controller with latest trial result and cost increment."""
        self.trials_run += 1
        if cost_increment:
            self.total_cost += float(cost_increment)
        if fitness is not None:
            if fitness > self.best_fitness:
                self.no_improve_count = 0
                self.best_fitness = float(fitness)
            else:
                self.no_improve_count += 1

    def should_stop(self) -> bool:
        """Check caps and patience; set stop_reason if exceeded."""
        # Trials cap
        if self.budget.max_trials is not None and self.trials_run >= int(self.budget.max_trials):
            self.stop_reason = "max_trials"
            return True
        # Time cap
        if self.budget.max_time_sec is not None:
            if (time.time() - self.start_time) >= float(self.budget.max_time_sec):
                self.stop_reason = "max_time"
                return True
        # Cost cap
        if self.budget.max_cost is not None and self.total_cost >= float(self.budget.max_cost):
            self.stop_reason = "max_cost"
            return True
        # Patience (only applies after first trial)
        if self.budget.patience is not None and self.trials_run > 0:
            if self.no_improve_count >= int(self.budget.patience):
                self.stop_reason = "patience"
                return True
        return False

    def snapshot(self) -> dict:
        return {
            "trials_run": self.trials_run,
            "total_cost": self.total_cost,
            "elapsed_sec": time.time() - self.start_time,
            "best_fitness": self.best_fitness,
            "stop_reason": self.stop_reason,
            "budget": {
                "max_trials": self.budget.max_trials,
                "max_time_sec": self.budget.max_time_sec,
                "max_cost": self.budget.max_cost,
                "patience": self.budget.patience,
            },
        }


__all__ = ["BudgetController"]
