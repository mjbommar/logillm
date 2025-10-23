from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from typing import Any, Callable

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
from ..propose.provider_model import propose_provider_model_candidates

logger = get_logger(__name__)


async def compare_providers(
    *,
    provider: BaseProvider,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    adapter_format: AdapterFormat,
    instructions: str,
    candidates: Sequence[Mapping[str, str]],
    metric: str = "accuracy",
    jsonl_path: str = "logs/optim.jsonl",
    build_provider: Callable[[Mapping[str, str]], BaseProvider] | None = None,
) -> dict[str, Any]:
    """Compare provider/model candidates.

    - candidates: list of {"provider": "openai|anthropic|google", "model": "model-id"}
    - build_provider: optional hook to construct a provider for a candidate; by default uses the baseline provider (unit-test friendly).
    """
    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"run_provider_{int(time.time())}"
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

    # Baseline eval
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
        notes="Baseline provider/model evaluation",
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

    best = {
        "score": base_score,
        "trial_id": baseline_trial,
        "provider": provider.provider_type.value,
        "model": provider.model,
    }
    trials: list[dict[str, Any]] = [
        {
            "trial_id": baseline_trial,
            "score": base_score,
            "provider": provider.provider_type.value,
            "model": provider.model,
            "details": base_details,
        },
    ]

    # Propose alternatives
    stage_id = f"stage_provider_{int(time.time() * 1000) % 1_000_000}"
    cur = {"provider": provider.provider_type.value, "model": provider.model}
    prop = propose_provider_model_candidates(
        target=signature.__name__, current=cur, candidates=candidates
    )
    with stage_span(
        writer=writer,
        run_id=run_id,
        stage_type="propose.provider_model",
        component=propose_provider_model_candidates,
        stage_id=stage_id,
        config_snapshot={"current": cur, "candidates": list(candidates)},
    ):
        for m in prop.mutations:
            writer.write(
                OptimizationEvent(
                    event_type=OptimizationEventType.TRIAL_MUTATIONS,
                    run_id=run_id,
                    stage_id=stage_id,
                    trial_id=baseline_trial,
                    data={
                        "component_id": component_id(propose_provider_model_candidates),
                        "changes": [m.__dict__],
                    },
                )
            )

    # Evaluate each candidate (use provided build_provider when available)
    def _build(cand: Mapping[str, str]) -> BaseProvider:
        if build_provider:
            return build_provider(cand)
        # Default: return the same provider (unit-test friendly); in real pipelines, pass a builder
        return provider

    for m in prop.mutations:
        cand = m.to_value or {}
        trial_id = f"trial_provider_{cand.get('provider')}_{cand.get('model')}"
        prov = _build(cand)
        t2 = time.time()
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.TRIAL_START,
                run_id=run_id,
                trial_id=trial_id,
                data={
                    "proposed_by": component_id(propose_provider_model_candidates),
                    "changes": [m.__dict__],
                },
            )
        )
        from ..evaluate import dataset as _eval_mod2

        score, details = await _eval_mod2.evaluate_dataset(
            writer=writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=prov,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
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
            adapter=adapter_format.value,
            notes=f"Provider/model comparison candidate: {cand}",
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
            {
                "trial_id": trial_id,
                "score": score,
                "provider": cand.get("provider"),
                "model": cand.get("model"),
                "details": details,
            }
        )
        if score >= best["score"]:
            best = {
                "score": score,
                "trial_id": trial_id,
                "provider": cand.get("provider"),
                "model": cand.get("model"),
            }

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_END,
            run_id=run_id,
            data={
                "best_score": best["score"],
                "best_trial_id": best["trial_id"],
                "best_provider": best["provider"],
                "best_model": best["model"],
                "reproduce_recipe": build_reproduce_recipe(
                    provider=provider,
                    signature_name=signature.__name__,
                    adapter=adapter_format.value,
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


__all__ = ["compare_providers"]
