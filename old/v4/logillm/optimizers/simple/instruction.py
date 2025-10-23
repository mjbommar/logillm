from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..prompt.instruction import PromptInstructionOptimizer, PromptOptimizationConfig
from .base import Objective, OptimizeResult, Trial


class InstructionOptimizer:
    """Mutate system/instructions with a single, friendly API.

    Wraps PromptInstructionOptimizer but selects best by a general Objective.
    """

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        *,
        categories: list[str] | None = None,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
        families: list[str] | None = None,
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.categories = categories or []
        self.objective = objective or Objective(metric="accuracy", alpha_cost=0.0)
        self.cfg = PromptOptimizationConfig(
            adapter_format=adapter_format,
            jsonl_path=jsonl_path,
            families=tuple(families) if families else ("clarify",),
        )

    async def optimize(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        initial_instructions: str = "Label the support ticket.",
        metric: str = "accuracy",
        debug_print: bool = False,
    ) -> OptimizeResult:
        inner = PromptInstructionOptimizer(self.provider, self.signature, self.categories, self.cfg)
        res = await inner.optimize(
            dataset,
            metric=metric,
            initial_instructions=initial_instructions,
            debug_print=debug_print,
        )

        # Normalize trials and choose best by our Objective (may differ from metric-only best)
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
                    config={"instructions": t.get("instructions")},
                )
            )
        best = (
            max(trials, key=lambda x: x.score) if trials else Trial(trial_id="baseline", score=0.0)
        )
        return OptimizeResult(
            best_score=best.score, best_config=dict(best.config), trials=trials, run_id=None
        )


__all__ = ["InstructionOptimizer"]
