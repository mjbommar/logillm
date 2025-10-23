from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..pipelines import hparam_search as _hp
from .base import Objective, OptimizeResult, Trial


class HyperparameterOptimizer:
    """Tune generation params with a unified optimize() API.

    Supports grid, LHS, and simple Bayesian search wrappers.
    """

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        *,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.adapter_format = adapter_format
        self.objective = objective or Objective(metric="accuracy", alpha_cost=0.0)
        self.jsonl_path = jsonl_path

    async def optimize_grid(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        param_grid: Mapping[str, Sequence[Any]],
        base_params: dict[str, Any] | None = None,
        metric: str = "accuracy",
        instructions: str | None = None,
    ) -> OptimizeResult:
        res = await _hp.search_grid(
            provider=self.provider,
            signature=self.signature,
            dataset=dataset,
            adapter_format=self.adapter_format,
            param_grid=param_grid,
            base_params=base_params,
            metric=metric,
            instructions=instructions,
            jsonl_path=self.jsonl_path,
        )
        return self._normalize(res)

    async def optimize_lhs(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        space: Mapping[str, Any],
        n_trials: int,
        base_params: dict[str, Any] | None = None,
        metric: str = "accuracy",
        instructions: str | None = None,
        seed: int | None = None,
    ) -> OptimizeResult:
        res = await _hp.search_lhs(
            provider=self.provider,
            signature=self.signature,
            dataset=dataset,
            adapter_format=self.adapter_format,
            space=space,
            n_trials=n_trials,
            base_params=base_params,
            metric=metric,
            instructions=instructions,
            jsonl_path=self.jsonl_path,
            seed=seed,
        )
        return self._normalize(res)

    async def optimize_bayesian(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        space: Mapping[str, Any],
        n_trials: int,
        warmup: int = 5,
        base_params: dict[str, Any] | None = None,
        metric: str = "accuracy",
        instructions: str | None = None,
        seed: int | None = None,
        acquisition: str = "ucb",
    ) -> OptimizeResult:
        res = await _hp.search_bayesian(
            provider=self.provider,
            signature=self.signature,
            dataset=dataset,
            adapter_format=self.adapter_format,
            space=space,
            n_trials=n_trials,
            warmup=warmup,
            base_params=base_params,
            metric=metric,
            instructions=instructions,
            jsonl_path=self.jsonl_path,
            seed=seed,
            acquisition=acquisition,
        )
        return self._normalize(res)

    def _normalize(self, res: dict[str, Any]) -> OptimizeResult:
        trials: list[Trial] = []
        for t in res.get("trials", []):
            details = t.get("details", {})
            trials.append(
                Trial(
                    trial_id=str(t.get("trial_id")),
                    score=self.objective.evaluate(details),
                    metrics=details.get("metrics", {}),
                    usage=details.get("usage", {}),
                    details=details,
                    config={"generation_params": dict(t.get("params", {}))},
                )
            )
        best = (
            max(trials, key=lambda x: x.score) if trials else Trial(trial_id="baseline", score=0.0)
        )
        return OptimizeResult(
            best_score=best.score,
            best_config=dict(best.config),
            trials=trials,
            run_id=res.get("run_id"),
        )


__all__ = ["HyperparameterOptimizer"]
