from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ..base.events import component_id, stage_span
from ..evaluate.dataset import evaluate_dataset
from ..observability import OptimizationEvent, OptimizationEventType, TrialCard
from ..propose.adapter_format import propose_adapter_candidates
from ..propose.hyperparameters import propose_temperature_grid
from ..propose.provider_model import propose_provider_model_candidates
from .core import StageFn


def make_stage_baseline(
    *,
    provider: Any,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    metric: str,
    instructions: str,
) -> StageFn:
    async def _stage(ctx: dict[str, Any]) -> dict[str, Any]:
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        stage_id = f"stage_baseline_{int(time.time() * 1000) % 1_000_000}"
        with stage_span(
            writer=writer,
            run_id=run_id,
            stage_type="stage.baseline",
            component=_stage,
            stage_id=stage_id,
            config_snapshot={
                "adapter_format": adapter_format.value,
                "metric": metric,
                "signature": signature.__name__,
            },
        ):
            trial_id = f"trial_base_{int(time.time() * 1000) % 1_000_000}"
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_START,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    data={"proposed_by": "baseline", "changes": []},
                )
            )
            score, details = await evaluate_dataset(
                writer=writer,
                run_id=run_id,
                trial_id=trial_id,
                provider=provider,
                signature=signature,
                dataset=dataset,
                adapter_format=adapter_format,
                metric=metric,
                instructions=instructions,
            )
            card = TrialCard(
                run_id=run_id,
                stage_id=stage_id,
                trial_id=trial_id,
                parent_trial_id=None,
                applied_changes=[],
                metrics=details.get("metrics", {}),
                fitness=score,
                usage=details.get("usage", {}),
                latency_ms_avg=details.get("latency_ms_avg"),
                errors=details.get("errors", {}),
                provider=details.get("provider", {}),
                adapter=adapter_format.value,
                notes="Baseline evaluation",
                generation_params=details.get("generation_params", {}),
            )
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_RESULT,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    data={"trial_card": asdict(card)},
                )
            )
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_END,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    data={"status": "completed"},
                )
            )
            return {
                "best": {"score": score, "trial_id": trial_id},
                "trials": [{"trial_id": trial_id, "score": score, "details": details}],
            }

    return _stage


def make_stage_sweep_temperature(
    *,
    provider: Any,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    temperatures: Sequence[float],
    metric: str,
    instructions: str,
) -> StageFn:
    async def _stage(ctx: dict[str, Any]) -> dict[str, Any]:
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        stage_id = f"stage_temp_{int(time.time() * 1000) % 1_000_000}"
        # Propose grid of temperatures
        proposal = propose_temperature_grid(
            target=signature.__name__,
            from_params=None,
            values=temperatures,
            source="grid",
        )
        trials: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None

        with stage_span(
            writer=writer,
            run_id=run_id,
            stage_type="stage.sweep_temperature",
            component=_stage,
            stage_id=stage_id,
            config_snapshot={"temperatures": list(temperatures)},
        ):
            for m in proposal.mutations:
                to_val = m.to_value or {}
                temp = to_val.get("temperature")
                trial_id = f"trial_temp_{str(temp).replace('.', '_')}"
                # Emit trial start + mutation
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_START,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"proposed_by": component_id(_stage), "changes": [m.__dict__]},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_MUTATIONS,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"changes": [m.__dict__]},
                    )
                )
                score, details = await evaluate_dataset(
                    writer=writer,
                    run_id=run_id,
                    trial_id=trial_id,
                    provider=provider,
                    signature=signature,
                    dataset=dataset,
                    adapter_format=adapter_format,
                    metric=metric,
                    instructions=instructions,
                    generation_params={"temperature": temp},
                )
                card = TrialCard(
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    parent_trial_id=None,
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
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"trial_card": asdict(card)},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_END,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"status": "completed"},
                    )
                )
                trials.append({"trial_id": trial_id, "score": score, "details": details})
                if best is None or score >= best.get("score", float("-inf")):
                    best = {"score": score, "trial_id": trial_id, "temperature": temp}

        return {"best": best, "trials": trials}

    return _stage


__all__ = ["make_stage_baseline", "make_stage_sweep_temperature"]


def make_stage_adapter_compare(
    *,
    provider: Any,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    base_adapter: AdapterFormat,
    other_adapters: Sequence[AdapterFormat],
    metric: str,
    instructions: str,
) -> StageFn:
    async def _stage(ctx: dict[str, Any]) -> dict[str, Any]:
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        stage_id = f"stage_adapter_{int(time.time() * 1000) % 1_000_000}"
        trials: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None

        proposal = propose_adapter_candidates(
            target=signature.__name__, current=base_adapter, candidates=other_adapters
        )
        with stage_span(
            writer=writer,
            run_id=run_id,
            stage_type="stage.adapter_compare",
            component=_stage,
            stage_id=stage_id,
            config_snapshot={
                "base": base_adapter.value,
                "candidates": [a.value for a in other_adapters],
            },
        ):
            for m in proposal.mutations:
                alt_adapter = (m.to_value or {}).get("adapter")
                trial_id = f"trial_adapter_{alt_adapter}"
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_START,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"proposed_by": component_id(_stage), "changes": [m.__dict__]},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_MUTATIONS,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"changes": [m.__dict__]},
                    )
                )
                score, details = await evaluate_dataset(
                    writer=writer,
                    run_id=run_id,
                    trial_id=trial_id,
                    provider=provider,
                    signature=signature,
                    dataset=dataset,
                    adapter_format=AdapterFormat(alt_adapter),
                    metric=metric,
                    instructions=instructions,
                )
                card = TrialCard(
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    parent_trial_id=None,
                    applied_changes=[m],
                    metrics=details.get("metrics", {}),
                    fitness=score,
                    usage=details.get("usage", {}),
                    latency_ms_avg=details.get("latency_ms_avg"),
                    errors=details.get("errors", {}),
                    provider=details.get("provider", {}),
                    adapter=alt_adapter,
                    notes=f"Adapter compare: {alt_adapter}",
                    generation_params=details.get("generation_params", {}),
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_RESULT,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"trial_card": asdict(card)},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_END,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"status": "completed"},
                    )
                )
                trials.append({"trial_id": trial_id, "score": score, "details": details})
                if best is None or score >= float(best.get("score", float("-inf"))):
                    best = {"score": score, "trial_id": trial_id, "adapter": alt_adapter}

        return {"best": best, "trials": trials}

    return _stage


def make_stage_provider_compare(
    *,
    baseline_provider: Any,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    candidates: Sequence[dict[str, str]],
    metric: str,
    instructions: str,
    build_provider: Any,
) -> StageFn:
    async def _stage(ctx: dict[str, Any]) -> dict[str, Any]:
        writer = ctx["writer"]
        run_id = ctx["run_id"]
        stage_id = f"stage_provider_{int(time.time() * 1000) % 1_000_000}"
        trials: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None

        current = {
            "provider": baseline_provider.provider_type.value,
            "model": baseline_provider.model,
        }
        proposal = propose_provider_model_candidates(
            target=signature.__name__, current=current, candidates=candidates
        )
        with stage_span(
            writer=writer,
            run_id=run_id,
            stage_type="stage.provider_compare",
            component=_stage,
            stage_id=stage_id,
            config_snapshot={"current": current, "candidates": list(candidates)},
        ):
            for m in proposal.mutations:
                to_val = m.to_value or {}
                provider_id = f"{to_val.get('provider')}_{to_val.get('model')}"
                trial_id = f"trial_provider_{provider_id}"
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_START,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"proposed_by": component_id(_stage), "changes": [m.__dict__]},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_MUTATIONS,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"changes": [m.__dict__]},
                    )
                )
                cand_provider = build_provider(to_val)
                score, details = await evaluate_dataset(
                    writer=writer,
                    run_id=run_id,
                    trial_id=trial_id,
                    provider=cand_provider,
                    signature=signature,
                    dataset=dataset,
                    adapter_format=adapter_format,
                    metric=metric,
                    instructions=instructions,
                )
                card = TrialCard(
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=trial_id,
                    parent_trial_id=None,
                    applied_changes=[m],
                    metrics=details.get("metrics", {}),
                    fitness=score,
                    usage=details.get("usage", {}),
                    latency_ms_avg=details.get("latency_ms_avg"),
                    errors=details.get("errors", {}),
                    provider=details.get("provider", {}),
                    adapter=adapter_format.value,
                    notes=f"Provider compare: {provider_id}",
                    generation_params=details.get("generation_params", {}),
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_RESULT,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"trial_card": asdict(card)},
                    )
                )
                writer.write(
                    OptimizationEvent(
                        event_type=OptimizationEventType.TRIAL_END,
                        run_id=run_id,
                        stage_id=stage_id,
                        trial_id=trial_id,
                        data={"status": "completed"},
                    )
                )
                trials.append({"trial_id": trial_id, "score": score, "details": details})
                if best is None or score >= float(best.get("score", float("-inf"))):
                    best = {
                        "score": score,
                        "trial_id": trial_id,
                        "provider": to_val.get("provider"),
                        "model": to_val.get("model"),
                    }

        return {"best": best, "trials": trials}

    return _stage


__all__ = [
    "make_stage_baseline",
    "make_stage_sweep_temperature",
    "make_stage_adapter_compare",
    "make_stage_provider_compare",
]
