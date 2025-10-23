from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..base import OptimizationResult
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective


class ProposeEvaluateSelectPipeline:
    """Generate candidates via a proposer, evaluate, and select the best mutation set.

    This is a light pipeline to demonstrate the generative proposal → evaluation → selection loop.
    """

    def __init__(self, proposer: Any):
        self.proposer = proposer

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Any,
        max_trials: int | None = None,
    ) -> OptimizationResult:
        # Get candidates
        proposals = self.proposer.propose(n=5, dataset=list(dataset))

        # Evaluate each candidate by applying mutations and scoring
        evaluator = DatasetEvaluator(objective)
        trials = []
        best_fit = float("-inf")
        best_idx = -1
        from ..base import Optimizer as _Opt

        for idx, cand in enumerate(proposals):
            candidate_module = _Opt._apply_mutations(module, cand.mutations)
            res = evaluator.evaluate(module=candidate_module, dataset=dataset, objective=objective)
            res.trial.id = cand.id
            res.trial.mutations = cand.mutations
            trials.append(res)
            if res.fitness > best_fit:
                best_fit = res.fitness
                best_idx = idx

        if best_idx < 0:
            # Evaluate baseline if no proposals
            res = evaluator.evaluate(module=module, dataset=dataset, objective=objective)
            trials.append(res)
            best_idx = 0
            best_fit = res.fitness

        best = trials[best_idx]
        return OptimizationResult(
            optimized_module=_Opt._apply_mutations(module, best.trial.mutations),
            best_fitness=best_fit,
            best_metrics=best.metrics,
            trials=trials,
            budget_used=budget,
            metadata={
                "proposals": len(proposals),
                "proposers": [self.proposer.__class__.__name__],
            },
        )


__all__ = ["ProposeEvaluateSelectPipeline"]
