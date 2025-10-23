from __future__ import annotations

from typing import Any

from logillm.core.callbacks import EvaluationEndEvent, EvaluationStartEvent

from ..base import DemoMutation, Optimizer, Trial, TrialResult
from ..evaluate import DatasetEvaluator


class BootstrappedDemoSelector(Optimizer):
    """Create a demo bank by self-solving a dataset and then select top-K as demos."""

    def __init__(self, *, k: int = 3, verbose: bool = False):
        super().__init__(verbose=verbose)
        self.k = int(k)
        self._trial_counter = 0
        self._done = False

    def suggest(self, n: int = 1) -> list[Trial]:
        if self._done:
            return []
        self._done = True
        # Build demos by running the current module on the dataset
        correct_demos: list[dict[str, Any]] = []
        # Inline minimal call to module
        import asyncio

        async def _call(module, item):
            return await module(**item.get("inputs", {}))

        for item in self._dataset:
            pred = asyncio.run(_call(self._module, item))
            expected = item.get("outputs", {}) or {}
            # Prefer expected outputs when available to build high-quality demos
            outputs = expected if expected else (pred.outputs or {})
            is_correct = bool(expected) and (pred.outputs == expected)
            demo = {
                "inputs": item.get("inputs", {}),
                "outputs": outputs,
                "score": 1.0 if expected else (1.0 if is_correct else 0.0),
                "source": "bootstrap",
            }
            correct_demos.append(demo)

        # Select top-K by score
        selected = sorted(correct_demos, key=lambda d: d.get("score", 0.0), reverse=True)[
            : self.k
        ]
        self._trial_counter += 1
        return [
            Trial(
                id=f"boot{self._trial_counter}",
                parent_id=None,
                mutations=[DemoMutation(payload={"selected": selected}, kind="demo")],
            )
        ]

    def run(
        self,
        *,
        module: Any,
        dataset: list[dict[str, Any]],
        objective: Any,
        budget: Any,
        max_trials: int | None = None,
    ) -> Any:
        super().prepare(module=module, dataset=dataset, objective=objective, budget=budget)
        return super().run(max_trials=max_trials)

    def evaluate(self, trial: Trial) -> TrialResult:
        # Mutate module metadata with selected demos; evaluation is standard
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
        result = evaluator.evaluate(  # type: ignore[arg-type]
            module=candidate, dataset=self._dataset, objective=self._objective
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
