from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import Any

from ..budget.controller import BudgetController
from ..budget.types import Budget
from ..observability import (
    Mutation,
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
)
from .events import component_id


class BaseOrchestrator(ABC):
    """Composable orchestrator skeleton with budget/early-stopping and events.

    Subclasses implement `prepare_context`, `propose_next`, and `evaluate_proposal`.
    The orchestrator emits RUN/TRIAL events and tracks the best result.
    """

    def __init__(self, *, jsonl_path: str = "logs/optim.jsonl") -> None:
        self.writer = OptimizationJSONLWriter(jsonl_path)
        self.run_id: str | None = None
        self.best: dict[str, Any] | None = None
        self.trials: list[dict[str, Any]] = []

    # ---- Hooks for subclasses -------------------------------------------------
    @abstractmethod
    def prepare_context(self, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover - abstract
        """Return a dict with context for proposals/evaluation (e.g., provider, signature, dataset)."""
        raise NotImplementedError

    @abstractmethod
    def propose_next(
        self, *, context: dict[str, Any]
    ) -> list[Mutation]:  # pragma: no cover - abstract
        """Produce a list of typed Mutations to evaluate as a new trial."""
        raise NotImplementedError

    @abstractmethod
    async def evaluate_proposal(
        self, *, context: dict[str, Any], trial_id: str, mutations: list[Mutation]
    ) -> tuple[float, dict[str, Any]]:  # pragma: no cover - abstract
        """Evaluate the given mutations; return (fitness, details)."""
        raise NotImplementedError

    # ---- Orchestration --------------------------------------------------------
    async def run(
        self, *, budget: Budget | None = None, seed: int | None = None, **context_kwargs: Any
    ) -> dict[str, Any]:
        budget = budget or Budget(max_trials=5)
        controller = BudgetController(budget)
        ctx = self.prepare_context(**context_kwargs)
        self.run_id = f"run_{int(time.time() * 1000) % 1_000_000}"
        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=self.run_id,
                data={"seed": seed, "context_keys": sorted(ctx.keys())},
            )
        )

        try:
            # Baseline trial with empty mutation set
            baseline_id = f"trial_base_{int(time.time() * 1000) % 1_000_000}"
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_START,
                    run_id=self.run_id,
                    trial_id=baseline_id,
                    data={"proposed_by": "baseline", "changes": []},
                )
            )
            t0 = time.time()
            fitness, details = await self.evaluate_proposal(
                context=ctx, trial_id=baseline_id, mutations=[]
            )
            t1 = time.time()
            card = TrialCard(
                run_id=self.run_id,
                stage_id=None,
                trial_id=baseline_id,
                parent_trial_id=None,
                applied_changes=[],
                metrics=details.get("metrics", {}),
                fitness=fitness,
                usage=details.get("usage", {}),
                latency_ms_avg=details.get("latency_ms_avg"),
                errors=details.get("errors", {}),
                provider=details.get("provider", {}),
                adapter=details.get("adapter"),
                output_mode=details.get("output_mode"),
                mode_reason=details.get("mode_reason"),
                limit_clamps=details.get("limit_clamps", {}),
                notes="Baseline evaluation",
                generation_params=details.get("generation_params", {}),
            )
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_RESULT,
                    run_id=self.run_id,
                    trial_id=baseline_id,
                    data={"trial_card": asdict(card), "duration_ms": (t1 - t0) * 1000.0},
                )
            )
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_END,
                    run_id=self.run_id,
                    trial_id=baseline_id,
                    data={"status": "completed"},
                )
            )
            controller.update(
                fitness=fitness,
                cost_increment=float(details.get("usage", {}).get("total_cost", 0.0)),
            )
            self.best = {"fitness": fitness, "trial_id": baseline_id, "mutations": []}
            self.trials.append(
                {"trial_id": baseline_id, "fitness": fitness, "details": details, "mutations": []}
            )

            # Iterate proposals until budget stop
            while not controller.should_stop():
                muts = self.propose_next(context=ctx)
                if not muts:
                    break
                trial_id = f"trial_{int(time.time() * 1000) % 1_000_000}"
                self.writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_START,
                        run_id=self.run_id,
                        trial_id=trial_id,
                        data={
                            "proposed_by": component_id(self.propose_next),
                            "changes": [m.__dict__ for m in muts],
                        },
                    )
                )
                t2 = time.time()
                fitness, details = await self.evaluate_proposal(
                    context=ctx, trial_id=trial_id, mutations=muts
                )
                t3 = time.time()
                card = TrialCard(
                    run_id=self.run_id,
                    stage_id=None,
                    trial_id=trial_id,
                    parent_trial_id=baseline_id,
                    applied_changes=muts,
                    metrics=details.get("metrics", {}),
                    fitness=fitness,
                    usage=details.get("usage", {}),
                    latency_ms_avg=details.get("latency_ms_avg"),
                    errors=details.get("errors", {}),
                    provider=details.get("provider", {}),
                    adapter=details.get("adapter"),
                    output_mode=details.get("output_mode"),
                    mode_reason=details.get("mode_reason"),
                    limit_clamps=details.get("limit_clamps", {}),
                    notes="Candidate evaluation",
                    generation_params=details.get("generation_params", {}),
                )
                self.writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_RESULT,
                        run_id=self.run_id,
                        trial_id=trial_id,
                        data={"trial_card": asdict(card), "duration_ms": (t3 - t2) * 1000.0},
                    )
                )
                self.writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_END,
                        run_id=self.run_id,
                        trial_id=trial_id,
                        data={"status": "completed"},
                    )
                )
                controller.update(
                    fitness=fitness,
                    cost_increment=float(details.get("usage", {}).get("total_cost", 0.0)),
                )
                self.trials.append(
                    {
                        "trial_id": trial_id,
                        "fitness": fitness,
                        "details": details,
                        "mutations": [m.__dict__ for m in muts],
                    }
                )
                if self.best is None or fitness >= self.best.get("fitness", float("-inf")):
                    self.best = {
                        "fitness": fitness,
                        "trial_id": trial_id,
                        "mutations": [m.__dict__ for m in muts],
                    }

            # End run
            self.writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.RUN_END,
                    run_id=self.run_id,
                    data={
                        "best_fitness": (self.best or {}).get("fitness"),
                        "best_trial_id": (self.best or {}).get("trial_id"),
                        "stop_reason": controller.stop_reason,
                        "budget_snapshot": controller.snapshot(),
                    },
                )
            )
        finally:
            pass

        return {
            "best": self.best,
            "trials": self.trials,
            "run_id": self.run_id,
            "budget": controller.snapshot(),
        }


__all__ = ["BaseOrchestrator"]
