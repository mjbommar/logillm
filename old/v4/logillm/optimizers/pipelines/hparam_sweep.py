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
from ..propose.hyperparameters import propose_temperature_grid

logger = get_logger(__name__)


async def sweep_temperature(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    temperatures: Sequence[float],
    instructions: str,
    metric: str = "accuracy",
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    """Simple pipeline that evaluates a grid of temperature values.

    Note: Provider backends may ignore temperature unless wired; we still record
    explicit hyperparameter Mutations for observability and reproducibility.
    """
    writer = OptimizationJSONLWriter(jsonl_path)

    run_id = f"run_sweep_temp_{int(time.time())}"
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

    # Baseline trial (no explicit temperature set)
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
    # Import here so tests can monkeypatch the module function
    from ..evaluate import dataset as _eval_mod

    base_score, base_details = await _eval_mod.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=baseline_trial,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=adapter_format,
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
        adapter=adapter_format.value,
        notes="Baseline before temperature sweep",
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

    best = {"score": base_score, "trial_id": baseline_trial, "temperature": None}
    trials: list[dict[str, Any]] = [
        {
            "trial_id": baseline_trial,
            "score": base_score,
            "temperature": None,
            "details": base_details,
        },
    ]

    # Propose grid
    stage_id = f"stage_hparams_{int(time.time() * 1000) % 1_000_000}"
    prop = propose_temperature_grid(
        target=signature.__name__, from_params=None, values=temperatures, source="grid"
    )
    with stage_span(
        writer=writer,
        run_id=run_id,
        stage_type="propose.hyperparameters",
        component=propose_temperature_grid,
        stage_id=stage_id,
        config_snapshot={"temperatures": list(temperatures)},
    ):
        for m in prop.mutations:
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_MUTATIONS,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=baseline_trial,
                    data={
                        "component_id": component_id(propose_temperature_grid),
                        "changes": [m.__dict__],
                    },
                )
            )

    # Evaluate each temperature as a new trial
    for m in prop.mutations:
        temp = m.to_value.get("temperature") if isinstance(m.to_value, dict) else None  # type: ignore[attr-defined]
        trial_id = f"trial_temp_{str(temp).replace('.', '_')}"
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={
                    "proposed_by": component_id(propose_temperature_grid),
                    "changes": [m.__dict__],
                },
            )
        )
        t2 = time.time()
        # In a future step, pass generation kwargs; for now, evaluate as-is
        from ..evaluate import dataset as _eval_mod2

        score, details = await _eval_mod2.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
            metric=metric,
            instructions=instructions,
            generation_params={"temperature": float(temp)} if temp is not None else None,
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
            adapter=adapter_format.value,
            notes=f"Temperature sweep candidate: {temp}",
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
            {"trial_id": trial_id, "score": score, "temperature": temp, "details": details}
        )
        if score >= best["score"]:
            best = {"score": score, "trial_id": trial_id, "temperature": temp}

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END,
            run_id=run_id,
            data={
                "best_score": best["score"],
                "best_trial_id": best["trial_id"],
                "best_temperature": best["temperature"],
                "reproduce_recipe": build_reproduce_recipe(
                    provider=provider,
                    signature_name=signature.__name__,
                    adapter=adapter_format.value,
                    instructions=instructions,
                    dataset_hash=compute_dataset_hash(
                        list(dataset) if hasattr(dataset, "__len__") else list(dataset)
                    ),
                    generation_params={"temperature": best["temperature"]}
                    if best.get("temperature") is not None
                    else None,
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


__all__ = ["sweep_temperature"]
