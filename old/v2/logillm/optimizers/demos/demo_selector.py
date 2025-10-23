from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logillm.core.callbacks import EvaluationEndEvent, EvaluationStartEvent

from ..base import DemoMutation, Optimizer, Trial, TrialResult
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective


class DemoSelector(Optimizer):
    """Select top-K demos from a pool by provided scores.

    Pool items are dicts with `inputs`, `outputs`, and optional `score`.
    Selected demos are recorded in module.metadata["demos_selected"].
    """

    def __init__(self, *, pool: list[dict], k: int = 3, verbose: bool = False):
        super().__init__(verbose=verbose)
        self.pool = list(pool)
        self.k = int(k)
        self._idx = 0
        self._trial_counter = 0

    def run(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Objective,
        budget: Any,
        max_trials: int | None = None,
    ) -> Any:
        super().prepare(module=module, dataset=dataset, objective=objective, budget=budget)
        return super().run(max_trials=max_trials)

    def suggest(self, n: int = 1) -> list[Trial]:
        # In a minimal policy, we produce a single trial selecting top-K by score once.
        if self._idx > 0:
            return []
        self._idx += 1
        sorted_pool = sorted(self.pool, key=lambda d: float(d.get("score", 0.0)), reverse=True)
        chosen = sorted_pool[: self.k]
        mut = DemoMutation(payload={"selected": chosen}, kind="demo")
        self._trial_counter += 1
        return [Trial(id=f"demo{self._trial_counter}", parent_id=None, mutations=[mut])]

    def evaluate(self, trial: Trial) -> TrialResult:
        # Evaluation does not need demos directly in this minimal test; just mutate meta
        candidate = self._apply_mutations(self._module, trial.mutations)
        evaluator = DatasetEvaluator(self._objective)  # type: ignore[arg-type]
        if self._check_callbacks_enabled():
            self._emit_async_safe(
                EvaluationStartEvent(
                    context=self._context,
                    optimizer=self,
                    module=candidate,
                    dataset=list(self._dataset),
                )
            )
        result = evaluator.evaluate(
            module=candidate,
            dataset=self._dataset,
            objective=self._objective,  # type: ignore[arg-type]
        )
        if self._check_callbacks_enabled():
            self._emit_async_safe(
                EvaluationEndEvent(
                    context=self._context,
                    optimizer=self,
                    module=candidate,
                    score=result.fitness,
                    duration=result.duration_sec,
                )
            )
        result.trial = trial
        return result
