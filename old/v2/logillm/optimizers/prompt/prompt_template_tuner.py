from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logillm.core.callbacks import EvaluationEndEvent, EvaluationStartEvent

from ..base import Optimizer, PromptMutation, Trial, TrialResult
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective


class PromptTemplateTuner(Optimizer):
    """Enumerate over a catalog of instruction templates and pick the best."""

    def __init__(self, *, catalog: list[str], verbose: bool = False):
        super().__init__(verbose=verbose)
        self.catalog = list(catalog)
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
        trials: list[Trial] = []
        for _ in range(n):
            if self._idx >= len(self.catalog):
                break
            text = self.catalog[self._idx]
            self._idx += 1
            mut = PromptMutation(payload={"instructions": text}, kind="prompt")
            self._trial_counter += 1
            trials.append(Trial(id=f"tpl{self._trial_counter}", parent_id=None, mutations=[mut]))
        return trials

    def evaluate(self, trial: Trial) -> TrialResult:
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
