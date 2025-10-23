from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ..evaluate import dataset as _eval_mod
from ..observability import (
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
)
from ..propose.demos import select_top_k_demos
from ..propose.knn_fewshot import select_knn_representatives


async def evaluate_with_demos(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    demo_pool: list[dict[str, Any]],
    k: int,
    metric: str = "accuracy",
    instructions: str | None = None,
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_demos_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START, run_id=run_id, data={"objective": metric}
        )
    )
    # Propose demos
    prop = select_top_k_demos(demo_pool, k=k, target=signature.__name__)
    examples = prop.artifacts.get("examples", [])
    trial_id = f"trial_demos_{k}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_START,
            run_id=run_id,
            trial_id=trial_id,
            data={"changes": [m.__dict__ for m in prop.mutations]},
        )
    )
    t0 = time.time()
    score, details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=trial_id,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=adapter_format,
        metric=metric,
        instructions=instructions,
        examples=examples,
    )
    t1 = time.time()
    card = TrialCard(
        run_id=run_id,
        stage_id=None,
        trial_id=trial_id,
        parent_trial_id=None,
        applied_changes=prop.mutations,
        metrics=details.get("metrics", {}),
        fitness=score,
        usage=details.get("usage", {}),
        latency_ms_avg=details.get("latency_ms_avg"),
        errors=details.get("errors", {}),
        provider=details.get("provider", {}),
        adapter=adapter_format.value,
        notes=f"Evaluate with top-{k} demos",
        generation_params=details.get("generation_params", {}),
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_RESULT,
            run_id=run_id,
            trial_id=trial_id,
            data={"trial_card": asdict(card), "duration_ms": (t1 - t0) * 1000.0},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_END,
            run_id=run_id,
            trial_id=trial_id,
            data={"status": "completed"},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END,
            run_id=run_id,
            data={"best": {"trial_id": trial_id, "fitness": score}},
        )
    )
    return {"score": score, "details": details, "examples": examples, "run_id": run_id}


async def evaluate_with_knn_demos(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: list[dict[str, Any]],
    adapter_format: AdapterFormat,
    k_per_category: int,
    metric: str = "accuracy",
    instructions: str | None = None,
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_knn_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START, run_id=run_id, data={"objective": metric}
        )
    )
    prop = select_knn_representatives(
        dataset, k_per_category=k_per_category, target=signature.__name__
    )
    examples = prop.artifacts.get("examples", [])
    trial_id = f"trial_knn_{k_per_category}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_START,
            run_id=run_id,
            trial_id=trial_id,
            data={"changes": [m.__dict__ for m in prop.mutations]},
        )
    )
    t0 = time.time()
    score, details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=trial_id,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=adapter_format,
        metric=metric,
        instructions=instructions,
        examples=examples,
    )
    t1 = time.time()
    card = TrialCard(
        run_id=run_id,
        stage_id=None,
        trial_id=trial_id,
        parent_trial_id=None,
        applied_changes=prop.mutations,
        metrics=details.get("metrics", {}),
        fitness=score,
        usage=details.get("usage", {}),
        latency_ms_avg=details.get("latency_ms_avg"),
        errors=details.get("errors", {}),
        provider=details.get("provider", {}),
        adapter=adapter_format.value,
        notes=f"Evaluate with KNN few-shot (k_per_category={k_per_category})",
        generation_params=details.get("generation_params", {}),
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_RESULT,
            run_id=run_id,
            trial_id=trial_id,
            data={"trial_card": asdict(card), "duration_ms": (t1 - t0) * 1000.0},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_END,
            run_id=run_id,
            trial_id=trial_id,
            data={"status": "completed"},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END,
            run_id=run_id,
            data={"best": {"trial_id": trial_id, "fitness": score}},
        )
    )
    return {"score": score, "details": details, "examples": examples, "run_id": run_id}


__all__ = ["evaluate_with_demos", "evaluate_with_knn_demos"]
