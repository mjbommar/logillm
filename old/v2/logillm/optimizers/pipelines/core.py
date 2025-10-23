from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..base import OptimizationResult
from ..objectives.objective import Objective


class SequentialOptimizationPipeline:
    """Run a sequence of optimizers; pass best module between stages."""

    def __init__(self, stages: list[Any]):
        self.stages = stages

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Any,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        current = module
        all_trials = []
        best_fitness = float("-inf")
        best_metrics: dict[str, float] = {}
        for stage in self.stages:
            res = stage.run(
                module=current,
                dataset=dataset,
                objective=objective,
                budget=budget,
                max_trials=max_trials,
            )
            current = res.optimized_module
            all_trials.extend(res.trials)
            if res.best_fitness > best_fitness:
                best_fitness = res.best_fitness
                best_metrics = res.best_metrics
        return OptimizationResult(
            optimized_module=current,
            best_fitness=best_fitness if best_fitness != float("-inf") else 0.0,
            best_metrics=best_metrics,
            trials=all_trials,
            budget_used=budget,
            metadata={"stages": len(self.stages)},
        )


class IterativeOptimizationPipeline:
    """Repeat a sequence of stages until patience or cycles reached."""

    def __init__(self, *, stages: list[Any], max_cycles: int = 3, patience: int | None = None):
        self.stages = stages
        self.max_cycles = int(max_cycles)
        self.patience = patience

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Any,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        current = module
        all_trials = []
        best = float("-inf")
        no_improve = 0
        for _ in range(self.max_cycles):
            stage_res = SequentialOptimizationPipeline(self.stages).run(
                module=current,
                dataset=dataset,
                objective=objective,
                budget=budget,
                max_trials=max_trials,
            )
            all_trials.extend(stage_res.trials)
            if stage_res.best_fitness > best:
                best = stage_res.best_fitness
                current = stage_res.optimized_module
                no_improve = 0
            else:
                no_improve += 1
            if self.patience is not None and no_improve >= self.patience:
                break
        return OptimizationResult(
            optimized_module=current,
            best_fitness=best if best != float("-inf") else 0.0,
            best_metrics=stage_res.best_metrics if all_trials else {},
            trials=all_trials,
            budget_used=budget,
            metadata={"cycles": self.max_cycles},
        )


class BranchingOptimizationPipeline:
    """Run branches in parallel (sequentially here) and pick the best result."""

    def __init__(self, branches: list[Any]):
        self.branches = branches

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Any,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        best_res: OptimizationResult | None = None
        for branch in self.branches:
            res = branch.run(
                module=module,
                dataset=dataset,
                objective=objective,
                budget=budget,
                max_trials=max_trials,
            )
            if best_res is None or res.best_fitness > best_res.best_fitness:
                best_res = res
        assert best_res is not None
        # Return a shallow clone-like structure; best_res already contains trials and module
        return best_res
