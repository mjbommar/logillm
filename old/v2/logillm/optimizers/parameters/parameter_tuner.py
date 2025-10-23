from __future__ import annotations
from collections.abc import Iterable
from typing import Any

from logillm.core.callbacks import EvaluationEndEvent, EvaluationStartEvent

from ..base import Optimizer, ParameterMutation, Trial, TrialResult
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective
from ..search.bayesian import SimpleBayesianSearch
from ..search.grid import GridSearch
from ..search.lhs import LatinHypercubeSearch
from ..search.random import RandomSearch


class _Deprecated:  # Back-compat shim if imported elsewhere
    pass


class ParameterTuner(Optimizer):
    def __init__(self, *, search: Any, verbose: bool = False):
        super().__init__(verbose=verbose)
        self.search = search
        self._trial_counter = 0

    # Public entrypoint combining prepare + run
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
        params_list = self.search.suggest(n)
        for params in params_list:
            mut = ParameterMutation(payload=dict(params), kind="parameter")
            self._trial_counter += 1
            trials.append(
                Trial(id=f"t{self._trial_counter}", parent_id=None, mutations=[mut], metadata={})
            )
        return trials

    def evaluate(self, trial: Trial) -> TrialResult:
        # Apply mutations to obtain candidate module
        candidate = self._apply_mutations(self._module, trial.mutations)
        evaluator = DatasetEvaluator(self._objective)  # type: ignore[arg-type]
        # Emit evaluation start event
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
        # Allow searcher to observe the result for adaptive strategies
        try:
            params: dict[str, Any] = {}
            for m in trial.mutations:
                if getattr(m, "kind", "") == "parameter":
                    params.update(getattr(m, "payload", {}) or {})
            if hasattr(self.search, "update"):
                # type: ignore[attr-defined]
                self.search.update(params, float(result.fitness))
        except Exception:
            # Searchers that don't support update() or observation failures are ignored
            pass
        # Emit evaluation end event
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
        # Attach trial and propagate fitness
        result.trial = trial
        return result


class GridParameterTuner(ParameterTuner):
    def __init__(self, *, space: dict[str, Iterable[Any]], verbose: bool = False):
        super().__init__(search=GridSearch(space), verbose=verbose)


class RandomParameterTuner(ParameterTuner):
    def __init__(self, *, space: dict[str, Any], seed: int | None = None, verbose: bool = False):
        super().__init__(search=RandomSearch(space, seed=seed), verbose=verbose)


class LHSParameterTuner(ParameterTuner):
    def __init__(
        self,
        *,
        space: dict[str, Any],
        n_samples: int = 100,
        seed: int | None = None,
        verbose: bool = False,
    ):
        super().__init__(
            search=LatinHypercubeSearch(space, n_samples=n_samples, seed=seed),
            verbose=verbose,
        )


class BayesianParameterTuner(ParameterTuner):
    def __init__(
        self,
        *,
        space: dict[str, Any],
        n_warmup: int = 10,
        n_candidates: int = 200,
        exploration_weight: float = 0.1,
        kernel_bandwidth: float = 0.1,
        seed: int | None = None,
        verbose: bool = False,
    ):
        super().__init__(
            search=SimpleBayesianSearch(
                space,
                n_warmup=n_warmup,
                n_candidates=n_candidates,
                exploration_weight=exploration_weight,
                kernel_bandwidth=kernel_bandwidth,
                seed=seed,
            ),
            verbose=verbose,
        )
