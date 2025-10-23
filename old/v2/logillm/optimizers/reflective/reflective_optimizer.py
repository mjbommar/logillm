from __future__ import annotations

from typing import Any

from ..base import Optimizer, Trial, TrialResult
from ..budget.types import Budget
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective
from ..propose.reflective_proposer import ReflectiveInstructionProposer


class ReflectiveOptimizer(Optimizer):
    """Iterative reflective optimization over system instructions.

    Flow per iteration:
    - Evaluate current module on the dataset to get predictions (baseline on first round).
    - Use a reflective proposer (provider-backed if available) to suggest an improved instruction.
    - Evaluate the mutated module; early-stop via patience in the base runtime.
    """

    def __init__(self, *, provider: Any | None = None, verbose: bool = False):
        super().__init__(verbose=verbose)
        self._trial_counter = 0
        self._last_predictions: list[Any] | None = None
        self._last_instruction: str | None = None
        self._proposer = ReflectiveInstructionProposer(provider=provider)
        self._did_baseline = False

    def run(
        self,
        *,
        module: Any,
        dataset: list[dict[str, Any]],
        objective: Objective,
        budget: Budget,
        max_trials: int | None = None,
    ) -> Any:
        super().prepare(module=module, dataset=dataset, objective=objective, budget=budget)
        # Record current instruction for proposer context
        sig = getattr(module, "signature", None)
        self._last_instruction = getattr(sig, "instructions", None)
        return super().run(max_trials=max_trials)

    def suggest(self, n: int = 1) -> list[Trial]:
        # First suggestion is to run a baseline (no mutations) to collect predictions.
        if not self._did_baseline:
            self._did_baseline = True
            self._trial_counter += 1
            return [
                Trial(id=f"base{self._trial_counter}", parent_id=None, mutations=[]),
            ]

        # Use proposer to generate a new instruction
        cands = self._proposer.propose(
            n=1,
            dataset=list(self._dataset),
            predictions=self._last_predictions,
            current_instruction=self._last_instruction,
        )
        trials: list[Trial] = []
        for cand in cands:
            self._trial_counter += 1
            trials.append(
                Trial(id=cand.id or f"ref{self._trial_counter}", parent_id=None, mutations=cand.mutations)
            )
        return trials

    def evaluate(self, trial: Trial) -> TrialResult:
        # Apply mutations and evaluate on dataset
        candidate = self._apply_mutations(self._module, trial.mutations)
        # Keep last instruction for proposer context
        sig = getattr(candidate, "signature", None)
        self._last_instruction = getattr(sig, "instructions", self._last_instruction)
        
        # If no provider is available, skip actual execution and produce a zero-score evaluation
        provider = getattr(candidate, "provider", None)
        if provider is None:
            # Create per-item empty metrics to aggregate safely to zeros
            item_results = [{} for _ in self._dataset]
            fitness, metrics, constraints = self._objective.score(item_results)
            res = TrialResult(
                trial=trial,
                fitness=fitness,
                metrics=metrics,
                constraints=constraints,
                predictions=[None] * len(self._dataset),
                duration_sec=0.0,
            )
            self._last_predictions = []
            return res

        evaluator = DatasetEvaluator(self._objective)
        result = evaluator.evaluate(module=candidate, dataset=self._dataset, objective=self._objective)
        # Cache predictions for reflection
        self._last_predictions = list(result.predictions)
        result.trial = trial
        return result
