from __future__ import annotations

import time
from collections.abc import Awaitable, Sequence
from typing import Any, Callable

from ..base.events import component_id, stage_span
from ..observability import OptimizationEvent, OptimizationEventType, OptimizationJSONLWriter

StageFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class SequentialPipeline:
    """Compose multiple optimization stages with shared context and observability.

    Each stage is an async callable: `stage(context) -> dict`.
    The context is shared and may be mutated by stages to pass state forward.
    We emit a single RUN_START/RUN_END around the whole sequence, plus STAGE events
    for each stage using `stage_span`.
    """

    def __init__(self, stages: Sequence[StageFn], *, jsonl_path: str = "logs/optim.jsonl") -> None:
        self.stages = list(stages)
        self.writer = OptimizationJSONLWriter(jsonl_path)
        self.run_id: str | None = None

    async def run(self, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx: dict[str, Any] = dict(context or {})
        self.run_id = f"run_seq_{int(time.time() * 1000) % 1_000_000}"

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "stages": [getattr(fn, "__name__", component_id(fn)) for fn in self.stages],
                    "context_keys": sorted(ctx.keys()),
                },
            )
        )

        # Expose writer and run_id to stages for TRIAL events, evaluation, etc.
        ctx["run_id"] = self.run_id
        ctx["writer"] = self.writer

        all_trials: list[dict[str, Any]] = []
        best_overall: dict[str, Any] | None = None

        for idx, stage in enumerate(self.stages, start=1):
            stage_id = f"stage_seq_{idx}_{int(time.time() * 1000) % 1_000_000}"
            # Surface a snapshot of relevant configuration into the stage_start
            config_keys = ("provider", "signature", "adapter_format", "metric", "instructions")
            config_snapshot = {k: ctx[k] for k in config_keys if k in ctx}
            with stage_span(
                writer=self.writer,
                run_id=self.run_id,
                stage_type="pipeline.stage",
                component=stage,
                stage_id=stage_id,
                config_snapshot=config_snapshot,
            ):
                result = await stage(ctx)
                # Stages can optionally return trials and best
                stage_trials = result.get("trials") or []
                all_trials.extend(stage_trials)

                best = result.get("best") or {}
                # Normalize candidate score key for comparison
                score = best.get("score")
                if score is None and "fitness" in best:
                    score = best.get("fitness")

                # Store last stage result in context for downstream consumers
                ctx["last_stage_result"] = result

                if score is not None:
                    baseline = best_overall.get("score") if best_overall else None
                    if baseline is None and best_overall and "fitness" in best_overall:
                        baseline = best_overall.get("fitness")
                    threshold = float(baseline) if baseline is not None else float("-inf")
                    if best_overall is None or float(score) >= threshold:
                        best_overall = best

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_END,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "best": best_overall or {},
                    "trials_count": len(all_trials),
                },
            )
        )

        return {"run_id": self.run_id, "best": best_overall, "trials": all_trials, "context": ctx}


class IterativePipeline:
    """Repeat a sequence of stages until `max_cycles` or `patience` reached.

    Emits a single RUN_START/RUN_END with per-cycle stage spans. Tracks best across cycles.
    """

    def __init__(
        self,
        stages: Sequence[StageFn],
        *,
        max_cycles: int = 3,
        patience: int | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        self.stages = list(stages)
        self.max_cycles = int(max_cycles)
        self.patience = patience
        self.writer = OptimizationJSONLWriter(jsonl_path)
        self.run_id: str | None = None

    async def run(self, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx: dict[str, Any] = dict(context or {})
        self.run_id = f"run_iter_{int(time.time() * 1000) % 1_000_000}"

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "stages": [getattr(fn, "__name__", component_id(fn)) for fn in self.stages],
                    "max_cycles": self.max_cycles,
                    "patience": self.patience,
                    "context_keys": sorted(ctx.keys()),
                },
            )
        )

        # Expose writer and run_id to stages
        ctx["run_id"] = self.run_id
        ctx["writer"] = self.writer

        all_trials: list[dict[str, Any]] = []
        best_overall: dict[str, Any] | None = None
        no_improve = 0
        cycles_run = 0

        for cycle in range(1, self.max_cycles + 1):
            cycles_run = cycle
            cycle_id = f"cycle_{cycle}_{int(time.time() * 1000) % 1_000_000}"
            with stage_span(
                writer=self.writer,
                run_id=self.run_id,
                stage_type="pipeline.cycle",
                component=self,
                stage_id=cycle_id,
                config_snapshot={"cycle": cycle},
            ):
                pre_best = (best_overall.get("score") if best_overall else None) or (
                    best_overall.get("fitness") if best_overall else None
                )
                for idx, stage in enumerate(self.stages, start=1):
                    stage_id = f"stage_iter_{cycle}_{idx}_{int(time.time() * 1000) % 1_000_000}"
                    config_keys = (
                        "provider",
                        "signature",
                        "adapter_format",
                        "metric",
                        "instructions",
                    )
                    config_snapshot = {k: ctx[k] for k in config_keys if k in ctx}
                    with stage_span(
                        writer=self.writer,
                        run_id=self.run_id,
                        stage_type="pipeline.stage",
                        component=stage,
                        stage_id=stage_id,
                        config_snapshot=config_snapshot,
                    ):
                        result = await stage(ctx)
                        stage_trials = result.get("trials") or []
                        all_trials.extend(stage_trials)
                        best = result.get("best") or {}
                        score = best.get("score") if best else best.get("fitness")
                        ctx["last_stage_result"] = result
                        if score is not None:
                            baseline = best_overall.get("score") if best_overall else None
                            if baseline is None and best_overall and "fitness" in best_overall:
                                baseline = best_overall.get("fitness")
                            threshold = float(baseline) if baseline is not None else float("-inf")
                            if best_overall is None or float(score) >= threshold:
                                best_overall = best

                post_best = (best_overall.get("score") if best_overall else None) or (
                    best_overall.get("fitness") if best_overall else None
                )
                if pre_best is None or (
                    post_best is not None and float(post_best) > float(pre_best)
                ):
                    no_improve = 0
                else:
                    no_improve += 1

            if self.patience is not None and no_improve >= self.patience:
                break

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_END,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "best": best_overall or {},
                    "trials_count": len(all_trials),
                    "cycles_run": cycles_run,
                    "patience": self.patience,
                },
            )
        )

        return {"run_id": self.run_id, "best": best_overall, "trials": all_trials, "context": ctx}


class BranchingPipeline:
    """Run multiple branches (each a sequence of stages) and pick the best result.

    Executes branches sequentially but isolates per-branch spans for observability.
    """

    def __init__(
        self,
        branches: Sequence[Sequence[StageFn] | StageFn],
        *,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        # Normalize to list[list[StageFn]]
        norm: list[list[StageFn]] = []
        for br in branches:
            if callable(br):
                norm.append([br])
            else:
                norm.append(list(br))
        self.branches = norm
        self.writer = OptimizationJSONLWriter(jsonl_path)
        self.run_id: str | None = None

    async def run(self, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx0: dict[str, Any] = dict(context or {})
        self.run_id = f"run_branch_{int(time.time() * 1000) % 1_000_000}"

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_START,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "branches": len(self.branches),
                    "context_keys": sorted(ctx0.keys()),
                },
            )
        )

        # Expose writer and run_id to branches
        ctx0["run_id"] = self.run_id
        ctx0["writer"] = self.writer

        all_trials: list[dict[str, Any]] = []
        best_overall: dict[str, Any] | None = None
        best_branch_idx: int | None = None

        for bi, stages in enumerate(self.branches, start=1):
            branch_id = f"branch_{bi}_{int(time.time() * 1000) % 1_000_000}"
            with stage_span(
                writer=self.writer,
                run_id=self.run_id,
                stage_type="pipeline.branch",
                component=self,
                stage_id=branch_id,
                config_snapshot={"branch_index": bi, "stages": len(stages)},
            ):
                ctx = dict(ctx0)  # isolate per branch
                branch_best: dict[str, Any] | None = None
                for si, stage in enumerate(stages, start=1):
                    stage_id = f"stage_branch_{bi}_{si}_{int(time.time() * 1000) % 1_000_000}"
                    with stage_span(
                        writer=self.writer,
                        run_id=self.run_id,
                        stage_type="pipeline.stage",
                        component=stage,
                        stage_id=stage_id,
                        config_snapshot={
                            k: ctx[k]
                            for k in (
                                "provider",
                                "signature",
                                "adapter_format",
                                "metric",
                                "instructions",
                            )
                            if k in ctx
                        },
                    ):
                        result = await stage(ctx)
                        all_trials.extend(result.get("trials") or [])
                        best = result.get("best") or {}
                        score = best.get("score") if best else best.get("fitness")
                        ctx["last_stage_result"] = result
                        if score is not None:
                            threshold = float(
                                (branch_best.get("score") if branch_best else None)
                                or (branch_best.get("fitness") if branch_best else None)
                                or float("-inf")
                            )
                            if branch_best is None or float(score) >= threshold:
                                branch_best = best

                # Compare branch to global best
                if branch_best is not None:
                    s_any = branch_best.get("score") or branch_best.get("fitness")
                    s_val = float(s_any) if s_any is not None else float("-inf")
                    baseline_any = (best_overall.get("score") if best_overall else None) or (
                        best_overall.get("fitness") if best_overall else None
                    )
                    baseline_val = (
                        float(baseline_any) if baseline_any is not None else float("-inf")
                    )
                    if best_overall is None or s_val >= baseline_val:
                        best_overall = branch_best
                        best_branch_idx = bi

        self.writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.RUN_END,
                run_id=self.run_id,
                data={
                    "pipeline": component_id(self),
                    "best": best_overall or {},
                    "trials_count": len(all_trials),
                    "best_branch_index": best_branch_idx,
                },
            )
        )

        return {
            "run_id": self.run_id,
            "best": best_overall,
            "trials": all_trials,
            "context": ctx0,
            "best_branch_index": best_branch_idx,
        }


__all__ = ["SequentialPipeline", "IterativePipeline", "BranchingPipeline", "StageFn"]
