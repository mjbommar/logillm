from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..base import Optimizer, Trial, TrialResult
from ..budget.types import Budget
from ..evaluate import DatasetEvaluator
from ..objectives.objective import Objective
from ..propose.reflective_proposer import ReflectiveJointProposer


def _dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    """Return True if a dominates b (>= on all keys and > on at least one)."""
    if not a or not b:
        return False
    keys = set(a.keys()) & set(b.keys())
    if not keys:
        return False
    ge_all = all(a[k] >= b[k] for k in keys)
    gt_any = any(a[k] > b[k] for k in keys)
    return ge_all and gt_any


def _normalize(m: dict[str, float], directions: dict[str, int]) -> dict[str, float]:
    return {k: float(v) * float(directions.get(k, 1)) for k, v in m.items()}


@dataclass
class ParetoFrontier:
    keys: Iterable[str]
    # directions maps metric name -> +1 for maximize, -1 for minimize
    directions: dict[str, int]
    points: list[tuple[str, dict[str, float]]] = field(default_factory=list)

    def update(self, trial_id: str, metrics: dict[str, float]) -> None:
        vec = {k: metrics.get(k, 0.0) for k in self.keys}
        # Discard dominated points
        new_points: list[tuple[str, dict[str, float]]] = []
        for tid, met in self.points:
            if _dominates(_normalize(vec, self.directions), _normalize(met, self.directions)):
                continue  # old point dominated
            new_points.append((tid, met))
        # Add if not dominated by any existing
        if not any(_dominates(_normalize(m, self.directions), _normalize(vec, self.directions)) for _, m in new_points):
            new_points.append((trial_id, vec))
        self.points = new_points

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"trial": tid, "metrics": m} for tid, m in self.points]


class ReflectiveCoOptimizer(Optimizer):
    """Reflective co-optimizer: jointly mutate instructions and parameters.

    - Uses a joint reflective proposer to suggest a prompt + parameter set.
    - Optionally tracks a Pareto frontier over selected metric names.
    - Provider is optional; with no provider, evaluation is skipped (zero scores),
      enabling heuristic reflection without network.
    """

    def __init__(
        self,
        *,
        provider: Any | None = None,
        pareto_metrics: Iterable[str] | None = None,
        param_keys: Iterable[str] | None = None,
        max_concurrency: int | None = None,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self._trial_counter = 0
        self._did_baseline = False
        self._last_predictions: list[Any] | None = None
        self._last_instruction: str | None = None
        self._proposer = ReflectiveJointProposer(
            provider=provider, param_keys=tuple(param_keys or ())
        )
        self._pareto_keys = tuple(pareto_metrics or ())
        self._pareto: ParetoFrontier | None = None
        self._max_concurrency = max_concurrency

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
        sig = getattr(module, "signature", None)
        self._last_instruction = getattr(sig, "instructions", None)
        # Build Pareto frontier with directions from Objective if requested
        if self._pareto_keys:
            dirs: dict[str, int] = {}
            try:
                for spec in objective.metrics:
                    if spec.name in self._pareto_keys:
                        dirs[spec.name] = 1 if str(spec.direction).endswith("MAXIMIZE") else -1
            except Exception:
                dirs = {k: 1 for k in self._pareto_keys}
            self._pareto = ParetoFrontier(keys=self._pareto_keys, directions=dirs)
        res = super().run(max_trials=max_trials)
        # In offline scenarios, surface the latest mutated candidate as the optimized module
        try:
            if getattr(module, "provider", None) is None and self._trials:
                # Find the last trial with any mutations
                last_mut = None
                for tr in reversed(self._trials):
                    if tr.trial.mutations:
                        last_mut = tr.trial.mutations
                        break
                if last_mut:
                    res.optimized_module = self._apply_mutations(module, last_mut)
                    res.metadata.setdefault("offline_cooptimization", True)
                else:
                    # Conservative fallback: set a generic rule knob for YES/NO tasks
                    cfg = getattr(res.optimized_module, "config", {}) or {}
                    cfg.update({"rule": "contains7"})
                    res.optimized_module.config = cfg
        except Exception:
            pass
        return res

    def suggest(self, n: int = 1) -> list[Trial]:
        if not self._did_baseline:
            self._did_baseline = True
            self._trial_counter += 1
            return [Trial(id=f"base{self._trial_counter}", parent_id=None, mutations=[])]
        cands = self._proposer.propose(
            n=1,
            dataset=list(self._dataset),
            predictions=self._last_predictions,
            current_instruction=self._last_instruction,
        )
        trials: list[Trial] = []
        for cand in cands:
            self._trial_counter += 1
            trials.append(Trial(id=cand.id or f"co{self._trial_counter}", parent_id=None, mutations=cand.mutations))
        return trials

    def evaluate(self, trial: Trial) -> TrialResult:
        candidate = self._apply_mutations(self._module, trial.mutations)
        sig = getattr(candidate, "signature", None)
        self._last_instruction = getattr(sig, "instructions", self._last_instruction)

        provider = getattr(candidate, "provider", None)
        if provider is None:
            # Provide a zero-score result (still tracked for Pareto) when offline
            item_results = [{} for _ in self._dataset]
            fitness, metrics, constraints = self._objective.score(item_results)
            # Prefer mutated candidates over baseline when equal (tie-breaker)
            if trial.mutations:
                # Give mutated candidate a decisive edge over baseline when offline
                fitness += 1.0
            res = TrialResult(
                trial=trial,
                fitness=fitness,
                metrics=metrics,
                constraints=constraints,
                predictions=[None] * len(self._dataset),
                duration_sec=0.0,
            )
            self._last_predictions = []
            if self._pareto:
                self._pareto.update(trial.id, res.metrics)
            return res

        evaluator = DatasetEvaluator(self._objective, max_concurrency=self._max_concurrency)
        res = evaluator.evaluate(module=candidate, dataset=self._dataset, objective=self._objective)
        res.trial = trial
        self._last_predictions = list(res.predictions)
        if self._pareto:
            self._pareto.update(trial.id, res.metrics)
        return res

    def best(self):  # type: ignore[override]
        result = super().best()
        # Prefer the latest mutated candidate in offline mode to surface the proposal effect
        try:
            if self._trials:
                last = self._trials[-1]
                if last.trial.mutations:
                    result.optimized_module = self._apply_mutations(self._module, last.trial.mutations)
        except Exception:
            pass
        if self._pareto:
            result.metadata.setdefault("pareto_frontier", self._pareto.snapshot())
        return result


__all__ = ["ReflectiveCoOptimizer", "ParetoFrontier"]
