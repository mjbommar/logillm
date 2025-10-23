from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from ..core.signatures.base import Signature
from ..core.types import AdapterFormat
from ..providers.base import BaseProvider
from .base.events import component_id, stage_span
from .base.orchestrator import BaseOrchestrator
from .evaluate import dataset as _eval_mod
from .observability import (
    Mutation,
    OptimizationEvent,
    OptimizationEventType,
)
from .propose.reflective import ReflectiveInstructionProposer


class ReflectiveOptimizer(BaseOrchestrator):
    """Baseline → reflective propose → evaluate loop using Explain-derived prompt update.

    Minimal, dependency-light reflective optimizer built on BaseOrchestrator.
    """

    def __init__(self, *, jsonl_path: str = "logs/optim.jsonl") -> None:
        super().__init__(jsonl_path=jsonl_path)

    def prepare_context(
        self,
        *,
        provider: BaseProvider,
        signature: type[Signature],
        dataset: Iterable[dict[str, Any]],
        adapter_format: AdapterFormat,
        categories: list[str],
        metric: str = "accuracy",
        initial_instructions: str | None = None,
        generation_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "provider": provider,
            "signature": signature,
            "dataset": list(dataset),
            "adapter_format": adapter_format,
            "categories": list(categories),
            "metric": metric,
            "instructions": initial_instructions,
            "generation_params": dict(generation_params or {}),
            "_did_propose": False,
        }

    def propose_next(self, *, context: dict[str, Any]) -> list[Mutation]:
        # Single reflective proposal after baseline
        if context.get("_did_propose"):
            return []
        proposer = ReflectiveInstructionProposer(categories=context["categories"])  # type: ignore[arg-type]
        prop = proposer.propose(
            target=context["signature"].__name__,
            from_text=context.get("instructions"),
            dataset=context.get("dataset"),
        )
        context["_did_propose"] = True
        # Record mutated text back into context for downstream evaluation
        if prop.artifacts.get("instructions"):
            context["mutated_instructions"] = prop.artifacts["instructions"]
        stage_id = f"stage_reflect_{int(time.time() * 1000) % 1_000_000}"
        with stage_span(
            writer=self.writer,
            run_id=self.run_id or "",
            stage_type="propose.instructions.reflect",
            component=ReflectiveInstructionProposer,
            stage_id=stage_id,
            config_snapshot={"categories": context.get("categories", [])},
        ):
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_MUTATIONS,
                    run_id=self.run_id,
                    stage_id=stage_id,
                    trial_id=None,
                    data={
                        "component_id": component_id(ReflectiveInstructionProposer),
                        "changes": [m.__dict__ for m in prop.mutations],
                    },
                )
            )
        return prop.mutations

    async def evaluate_proposal(
        self,
        *,
        context: dict[str, Any],
        trial_id: str,
        mutations: list[Mutation],
    ) -> tuple[float, dict[str, Any]]:
        instructions = context.get("instructions")
        # If we have a mutated instruction from the proposer, use it
        if context.get("mutated_instructions") and mutations:
            instructions = context["mutated_instructions"]
        score, details = await _eval_mod.evaluate_dataset(
            writer=self.writer,
            run_id=self.run_id or "",
            trial_id=trial_id,
            provider=context["provider"],
            signature=context["signature"],
            dataset=context["dataset"],
            adapter_format=context["adapter_format"],
            metric=context.get("metric", "accuracy"),
            instructions=instructions,
            generation_params=context.get("generation_params"),
        )
        return score, details


__all__ = ["ReflectiveOptimizer"]
