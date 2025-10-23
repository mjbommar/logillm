from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...logging import get_logger
from ...providers.base import BaseProvider
from ..base.events import component_id, stage_span
from ..observability import (
    OptimizationEvent,
    OptimizationEventType,
    OptimizationJSONLWriter,
    TrialCard,
    build_reproduce_recipe,
    compute_dataset_hash,
)
from ..propose.adapter_format import propose_adapter_candidates

logger = get_logger(__name__)


async def compare_adapters(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    base_adapter: AdapterFormat,
    other_adapters: Sequence[AdapterFormat],
    instructions: str,
    metric: str = "accuracy",
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_adapter_{int(time.time())}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START,
            run_id=run_id,
            data={
                "objective": metric,
                "dataset_size": len(list(dataset)) if hasattr(dataset, "__len__") else None,
            },
        )
    )

    # Baseline evaluation
    baseline_trial = f"trial_base_{int(time.time() * 1000) % 1_000_000}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_START,
            run_id=run_id,
            trial_id=baseline_trial,
            data={"proposed_by": "baseline", "changes": []},
        )
    )
    t0 = time.time()
    _set_signature_instructions(signature, instructions)
    from ..evaluate import dataset as _eval_mod

    base_score, base_details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=baseline_trial,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=base_adapter,
        metric=metric,
        instructions=instructions,
    )
    t1 = time.time()
    base_card = TrialCard(
        run_id=run_id,
        stage_id=None,
        trial_id=baseline_trial,
        parent_trial_id=None,
        applied_changes=[],
        metrics=base_details.get("metrics", {}),
        fitness=base_score,
        usage=base_details.get("usage", {}),
        latency_ms_avg=base_details.get("latency_ms_avg"),
        errors=base_details.get("errors", {}),
        provider=base_details.get("provider", {}),
        adapter=base_adapter.value,
        notes="Baseline adapter evaluation",
        generation_params=base_details.get("generation_params", {}),
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_RESULT,
            run_id=run_id,
            trial_id=baseline_trial,
            data={"trial_card": asdict(base_card), "duration_ms": (t1 - t0) * 1000.0},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_END,
            run_id=run_id,
            trial_id=baseline_trial,
            data={"status": "completed"},
        )
    )

    best = {"score": base_score, "trial_id": baseline_trial, "adapter": base_adapter.value}
    trials: list[dict[str, Any]] = [
        {
            "trial_id": baseline_trial,
            "score": base_score,
            "adapter": base_adapter.value,
            "details": base_details,
        },
    ]

    # Propose alternative adapters
    stage_id = f"stage_adapter_{int(time.time() * 1000) % 1_000_000}"
    prop = propose_adapter_candidates(
        target=signature.__name__, current=base_adapter, candidates=other_adapters
    )
    with stage_span(
        writer=writer,
        run_id=run_id,
        stage_type="propose.adapter_format",
        component=propose_adapter_candidates,
        stage_id=stage_id,
        config_snapshot={
            "current": base_adapter.value,
            "candidates": [a.value for a in other_adapters],
        },
    ):
        for m in prop.mutations:
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_MUTATIONS,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=baseline_trial,
                    data={
                        "component_id": component_id(propose_adapter_candidates),
                        "changes": [m.__dict__],
                    },
                )
            )

    # Evaluate alternatives
    for m in prop.mutations:
        alt_adapter_value = m.to_value.get("adapter")  # type: ignore[assignment]
        trial_id = f"trial_adapter_{alt_adapter_value}"
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={
                    "proposed_by": component_id(propose_adapter_candidates),
                    "changes": [m.__dict__],
                },
            )
        )
        t2 = time.time()
        from ..evaluate import dataset as _eval_mod2

        score, details = await _eval_mod2.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=AdapterFormat(alt_adapter_value),
            metric=metric,
            instructions=instructions,
        )
        t3 = time.time()

        card = TrialCard(
            run_id=run_id,
            stage_id=None,
            trial_id=trial_id,
            parent_trial_id=baseline_trial,
            applied_changes=[m],
            metrics=details.get("metrics", {}),
            fitness=score,
            usage=details.get("usage", {}),
            latency_ms_avg=details.get("latency_ms_avg"),
            errors=details.get("errors", {}),
            provider=details.get("provider", {}),
            adapter=alt_adapter_value,
            notes=f"Adapter comparison candidate: {alt_adapter_value}",
            generation_params=details.get("generation_params", {}),
        )
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_RESULT,
                run_id=run_id,
                trial_id=trial_id,
                data={"trial_card": asdict(card), "duration_ms": (t3 - t2) * 1000.0},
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

        trials.append(
            {"trial_id": trial_id, "score": score, "adapter": alt_adapter_value, "details": details}
        )
        if score >= best["score"]:
            best = {"score": score, "trial_id": trial_id, "adapter": alt_adapter_value}

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END,
            run_id=run_id,
            data={
                "best_score": best["score"],
                "best_trial_id": best["trial_id"],
                "best_adapter": best["adapter"],
                "reproduce_recipe": build_reproduce_recipe(
                    provider=provider,
                    signature_name=signature.__name__,
                    adapter=best["adapter"],
                    instructions=instructions,
                    dataset_hash=compute_dataset_hash(
                        list(dataset) if hasattr(dataset, "__len__") else list(dataset)
                    ),
                    generation_params=None,
                    applied_changes=[],
                ),
            },
        )
    )

    return {"best": best, "trials": trials}


def _set_signature_instructions(sig: type[Signature], instructions: str) -> None:
    try:
        inst = sig()
        inst.instructions = instructions
    except Exception:
        pass


__all__ = ["compare_adapters"]
