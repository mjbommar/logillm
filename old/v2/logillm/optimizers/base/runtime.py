"""Base contracts and lightweight runtime for atomic optimizers.

The API follows a simple suggest/evaluate/observe loop, enabling search
strategies, evaluators, and workflows to compose naturally.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
from typing import Any, Protocol

from logillm.core.callback_mixin import CallbackMixin, get_current_context
from logillm.core.callbacks import (
    HyperparameterUpdateEvent,
    OptimizationEndEvent,
    OptimizationStartEvent,
)

from ..budget import BudgetController
from ..budget.types import Budget


# Enums
class MetricDirection(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class AggregatorType(str, Enum):
    MEAN = "mean"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"
    QUANTILE = "quantile"


class ReliabilityMode(str, Enum):
    NONE = "none"
    REPEATED = "repeated"
    BOOTSTRAP = "bootstrap"


class ConstraintType(str, Enum):
    LTE = "lte"
    GTE = "gte"
    EQ = "eq"


@dataclass(frozen=True)
class Mutation:
    kind: str
    payload: dict[str, Any]


class ParameterMutation(Mutation):
    """Specialized marker class for parameter changes."""
    pass


class PromptMutation(Mutation):
    """Specialized marker class for prompt/instruction edits."""
    pass


class DemoMutation(Mutation):
    """Specialized marker class for demo selection changes."""
    pass


@dataclass
class Trial:
    id: str
    parent_id: str | None
    mutations: list[Mutation]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialResult:
    trial: Trial
    fitness: float
    metrics: dict[str, float]
    constraints: dict[str, bool]
    predictions: list[Any] = field(default_factory=list)
    cost: float | None = None
    tokens: dict[str, int] = field(default_factory=dict)
    duration_sec: float | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


"""Budget type is imported from .budget.types to avoid circular imports."""


@dataclass
class OptimizationResult:
    optimized_module: Any
    best_fitness: float
    best_metrics: dict[str, float]
    trials: list[TrialResult]
    budget_used: Budget
    metadata: dict[str, Any] = field(default_factory=dict)


# Protocols
class Scorer(Protocol):
    def __call__(
        self,
        *,
        y_pred: Any,
        y_true: Any | None,
        item: dict[str, Any] | None = None,
    ) -> float: ...


class Aggregator(Protocol):
    def __call__(self, values: list[float]) -> float: ...


class Constraint(Protocol):
    def __call__(self, metrics: Mapping[str, float]) -> bool: ...


class Evaluator(Protocol):
    def evaluate(self, *, module: Any, dataset: Iterable[dict], objective: Any) -> TrialResult: ...


class Optimizer(CallbackMixin):
    """Optimizer abstract loop with sensible defaults.

    Subclasses should implement:
    - prepare(): capture module/dataset/objective/budget
    - suggest(): propose a list of Trial objects
    - evaluate(): run and score a Trial, returning TrialResult
    - observe(): register the result and update internal state/search
    - best(): return the best OptimizationResult so far
    """

    def __init__(self, *, verbose: bool = False) -> None:
        CallbackMixin.__init__(self)
        self._prepared = False
        self._module: Any | None = None
        self._dataset: list[dict] = []
        self._objective: Any | None = None
        self._budget: Budget = Budget()
        self._trials: list[TrialResult] = []
        self._best: TrialResult | None = None
        self.verbose = bool(verbose)
        self._context = None

    # API surface ---------------------------------------------------------
    def prepare(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Any,
        budget: Budget,
    ) -> None:
        self._module = module
        self._dataset = list(dataset)
        self._objective = objective
        self._budget = budget
        self._prepared = True
        # Create/propagate callback context
        parent_context = get_current_context()
        self._context = self._create_context(parent_context)
        if self._check_callbacks_enabled():
            try:
                from dataclasses import asdict

                cfg = {"budget": asdict(budget)}
            except Exception:
                cfg = {"budget": {}}
            self._emit_async_safe(
                OptimizationStartEvent(
                    context=self._context,
                    optimizer=self,
                    module=module,
                    dataset=self._dataset,
                    config=cfg,
                )
            )
        if self.verbose:
            # Format time cleanly when None
            time_str = f"{budget.max_time_sec}s" if budget.max_time_sec is not None else "None"
            details = (
                f"[optimizer] prepared with {len(self._dataset)} items, "
                f"budget: trials={budget.max_trials}, "
                f"time={time_str}, "
                f"patience={budget.patience}"
            )
            print(details, flush=True)

    def suggest(self, n: int = 1) -> list[Trial]:  # pragma: no cover - abstract hook
        raise NotImplementedError

    def evaluate(self, trial: Trial) -> TrialResult:  # pragma: no cover - abstract hook
        raise NotImplementedError

    def observe(self, result: TrialResult) -> None:
        self._trials.append(result)
        if self._best is None or result.fitness > self._best.fitness:
            self._best = result

    def best(self) -> OptimizationResult:
        if self._best is None:  # pragma: no cover - defensive
            raise RuntimeError("No trials evaluated")
        return OptimizationResult(
            optimized_module=self._apply_mutations(self._module, self._best.trial.mutations),
            best_fitness=self._best.fitness,
            best_metrics=self._best.metrics,
            trials=self._trials.copy(),
            budget_used=self._budget,
            metadata={},
        )

    def run(self, *, max_trials: int | None = None) -> OptimizationResult:
        if not self._prepared:
            raise RuntimeError("Call prepare() or run() with arguments")

        limit = max_trials or self._budget.max_trials or 50
        start = perf_counter()
        controller = BudgetController(self._budget)
        no_improve = 0
        best_before = self._best.fitness if self._best else float("-inf")

        stop_reason: str | None = None
        while len(self._trials) < limit:
            if controller.should_stop():
                if self.verbose:
                    print("[optimizer] budget controller stop", flush=True)
                stop_reason = controller.stop_reason or "budget"
                break

            suggestions = self.suggest(1)
            if not suggestions:
                # No more candidates from the searcher; stop
                if self.verbose:
                    print("[optimizer] no more suggestions; stopping", flush=True)
                stop_reason = "no_suggestions"
                break

            for trial in suggestions:
                # Build candidate early for event emission
                candidate = self._apply_mutations(self._module, trial.mutations)
                # Emit hyperparameter update (trial-level) if available
                if self._check_callbacks_enabled():
                    params = {}
                    for m in trial.mutations:
                        if m.kind == "parameter":
                            params.update(m.payload)
                    if params:
                        self._emit_async_safe(
                            HyperparameterUpdateEvent(
                                context=self._context,
                                optimizer=self,
                                module=candidate,
                                parameters=params,
                                iteration=len(self._trials) + 1,
                            )
                        )
                if self.verbose:
                    kinds = [m.kind for m in trial.mutations]
                    print(f"[optimizer] trial {trial.id} kinds={kinds}", flush=True)
                # Evaluate trial (will emit evaluation events in subclass if implemented)
                result = self.evaluate(trial)
                self.observe(result)
                controller.update(fitness=result.fitness)
                if self.verbose:
                    print(
                        f"[optimizer] observed id={trial.id} fitness={result.fitness:.4f}",
                        flush=True,
                    )

                # Early stopping by patience
                # Do not count the very first evaluated trial as "no improvement"
                if len(self._trials) <= 1:
                    no_improve = 0
                elif result.fitness <= self._best.fitness:
                    no_improve += 1
                else:
                    no_improve = 0

                if (
                    self._budget.patience is not None
                    and no_improve >= self._budget.patience
                ):
                    if self.verbose:
                        print("[optimizer] stopping on patience", flush=True)
                    stop_reason = "patience"
                    break

            if self._budget.patience is not None and no_improve >= self._budget.patience:
                stop_reason = stop_reason or "patience"
                break

        # If no trials ran (edge), evaluate baseline once for consistency
        if not self._trials:
            base_trial = Trial(id="baseline", parent_id=None, mutations=[])
            base_res = self.evaluate(base_trial)
            self.observe(base_res)

        # Final result
        res = self.best()
        res.metadata["total_time_sec"] = perf_counter() - start
        res.metadata["trials_run"] = len(self._trials)
        res.metadata["best_before"] = best_before
        if stop_reason is None:
            # If controller has a reason captured (e.g., trials/time/cost), use it
            stop_reason = controller.stop_reason
        res.metadata["stop_reason"] = stop_reason
        res.metadata["budget_snapshot"] = controller.snapshot()
        if self._check_callbacks_enabled():
            self._emit_async_safe(
                OptimizationEndEvent(
                    context=self._context,
                    optimizer=self,
                    result=res,
                    success=True,
                    duration=res.metadata.get("total_time_sec"),
                )
            )
        return res

    # Helpers -------------------------------------------------------------
    @staticmethod
    def _apply_mutations(module: Any, mutations: list[Mutation]) -> Any:
        import copy

        mutated = copy.deepcopy(module)
        # Parameter mutations -> update config dict
        for mut in mutations:
            if mut.kind == "parameter":
                cfg = getattr(mutated, "config", {})
                cfg.update(mut.payload)
                mutated.config = cfg
            elif mut.kind == "prompt":
                # Update signature instructions if present
                sig = getattr(mutated, "signature", None)
                if sig is not None and hasattr(sig, "instructions"):
                    new_text = mut.payload.get("instructions")
                    if new_text is not None:
                        # BaseSignature allows setting attribute; for class-based, skip
                        try:
                            sig.instructions = new_text  # type: ignore[attr-defined]
                        except Exception:
                            # If immutable class, replace with a shallow clone carrying instructions
                            try:
                                sig_dict = sig.to_dict()
                                from ...core.signatures import BaseSignature

                                mutated.signature = BaseSignature.from_dict(sig_dict)
                                mutated.signature.instructions = new_text
                            except Exception:
                                pass
            elif mut.kind == "demo":
                # Persist selection in metadata; flatten common payload shape {"selected": [...]}.
                meta = getattr(mutated, "metadata", {}) or {}
                selected = mut.payload.get("selected", mut.payload)
                if not isinstance(selected, list):
                    selected = [selected]
                demos = list(meta.get("demos_selected", []))
                demos.extend(selected)
                meta["demos_selected"] = demos
                mutated.metadata = meta

        return mutated
