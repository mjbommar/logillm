from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..pipelines import adapter_compare as _adapter_mod
from .base import Objective, OptimizeResult, Trial


class AdapterOptimizer:
    """Pick adapter format and small formatting knobs via a simple API."""

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        *,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.objective = objective or Objective(metric="accuracy", alpha_cost=0.0)
        self.jsonl_path = jsonl_path

    async def optimize(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        base_adapter: AdapterFormat,
        other_adapters: Sequence[AdapterFormat],
        instructions: str,
        metric: str = "accuracy",
    ) -> OptimizeResult:
        res = await _adapter_mod.compare_adapters(
            provider=self.provider,
            signature=self.signature,
            dataset=dataset,
            base_adapter=base_adapter,
            other_adapters=other_adapters,
            instructions=instructions,
            metric=metric,
            jsonl_path=self.jsonl_path,
        )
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
                    config={"adapter": t.get("adapter")},
                )
            )
        best = (
            max(trials, key=lambda x: x.score) if trials else Trial(trial_id="baseline", score=0.0)
        )
        return OptimizeResult(
            best_score=best.score, best_config=dict(best.config), trials=trials, run_id=None
        )


__all__ = ["AdapterOptimizer"]
