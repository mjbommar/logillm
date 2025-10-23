from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ..core.signatures.base import Signature
from ..core.types import AdapterFormat
from ..providers.factory import ProviderFactory
from ..providers.registry import get_latest_models
from .observability import build_reproduce_recipe, compute_dataset_hash
from .pipelines.core import SequentialPipeline
from .pipelines.stages import (
    make_stage_adapter_compare,
    make_stage_baseline,
    make_stage_provider_compare,
    make_stage_sweep_temperature,
)


async def optimize(
    *,
    provider: Any,
    signature: type[Signature],
    dataset: Iterable[dict[str, Any]],
    instructions: str,
    metric: str = "accuracy",
    # Baseline adapter
    adapter_format: AdapterFormat = AdapterFormat.JSON,
    # Optional adapter comparison
    adapter_candidates: Sequence[AdapterFormat] | None = None,
    # Optional provider/model comparison
    provider_candidates: Sequence[dict[str, str]] | None = None,
    build_provider: Any | None = None,
    # Optional temperature sweep
    temperatures: Sequence[float] | None = None,
    # Logging
    jsonl_path: str = "logs/optim.jsonl",
) -> dict[str, Any]:
    """High-level convenience to optimize a simple classification prompt.

    Composes stages under a single run envelope with full observability:
    baseline → adapter compare → provider compare → temperature sweep
    (all optional after baseline).
    """
    stages = []
    stages.append(
        make_stage_baseline(
            provider=provider,
            signature=signature,
            dataset=dataset,
            adapter_format=adapter_format,
            metric=metric,
            instructions=instructions,
        )
    )
    if adapter_candidates:
        stages.append(
            make_stage_adapter_compare(
                provider=provider,
                signature=signature,
                dataset=dataset,
                base_adapter=adapter_format,
                other_adapters=adapter_candidates,
                metric=metric,
                instructions=instructions,
            )
        )
    if provider_candidates and build_provider is not None:
        stages.append(
            make_stage_provider_compare(
                baseline_provider=provider,
                signature=signature,
                dataset=dataset,
                adapter_format=adapter_format,
                candidates=provider_candidates,
                metric=metric,
                instructions=instructions,
                build_provider=build_provider,
            )
        )
    elif provider_candidates is None and build_provider is None:
        # Try to auto-propose provider/model candidates using env and registry
        cands = _default_provider_candidates(baseline_provider=provider)
        builder = _default_build_provider
        if cands:
            stages.append(
                make_stage_provider_compare(
                    baseline_provider=provider,
                    signature=signature,
                    dataset=dataset,
                    adapter_format=adapter_format,
                    candidates=cands,
                    metric=metric,
                    instructions=instructions,
                    build_provider=builder,
                )
            )
    if temperatures:
        stages.append(
            make_stage_sweep_temperature(
                provider=provider,
                signature=signature,
                dataset=dataset,
                adapter_format=adapter_format,
                temperatures=temperatures,
                metric=metric,
                instructions=instructions,
            )
        )

    pipe = SequentialPipeline(stages, jsonl_path=jsonl_path)
    # Populate context metadata for stage snapshots
    pt_attr = getattr(provider, "provider_type", None)
    provider_type = getattr(pt_attr, "value", None)
    ctx = {
        "provider": provider_type,
        "signature": signature.__name__,
        "adapter_format": adapter_format.value,
        "metric": metric,
        "instructions": instructions,
    }
    res = await pipe.run(context=ctx)

    # Build a compact reproduce recipe
    best = res.get("best") or {}
    # Determine adapter and provider/model from best or fall back
    adapter_val = best.get("adapter") or adapter_format.value
    # Try to locate best trial details to include generation_params and provider
    trials = res.get("trials") or []
    best_trial_id = best.get("trial_id")
    best_details = None
    for t in trials:
        if t.get("trial_id") == best_trial_id:
            best_details = t.get("details")
            break
    generation_params = (best_details or {}).get("generation_params") if best_details else None

    # Choose provider for recipe based on best trial if available
    provider_for_recipe: Any = provider
    if best_details and isinstance(best_details.get("provider"), dict):
        prov = best_details["provider"]
        prov_name = prov.get("provider")
        prov_model = prov.get("model")
        if prov_name and prov_model:
            # Build a lightweight shim with the expected attributes
            class _ProvShim:
                def __init__(self, name: str, model: str) -> None:
                    self.provider_type = type("PT", (), {"value": name})()
                    self.model = model

            provider_for_recipe = _ProvShim(str(prov_name), str(prov_model))

    recipe = build_reproduce_recipe(
        provider=provider_for_recipe,
        signature_name=signature.__name__,
        adapter=adapter_val,
        instructions=instructions,
        dataset_hash=compute_dataset_hash(
            list(dataset) if hasattr(dataset, "__len__") else list(dataset)
        ),
        generation_params=generation_params,
        applied_changes=None,
    )

    return {"run_id": res.get("run_id"), "best": best, "trials": trials, "reproduce_recipe": recipe}


__all__ = ["optimize"]


# ------------------------- Defaults: provider compare -------------------------


def _detect_env_providers() -> dict[str, str | None]:
    import os

    return {
        "openai": os.getenv("OPENAI_API_KEY"),
        "google": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
    }


def _default_provider_candidates(*, baseline_provider: Any) -> list[dict[str, str]]:
    """Use registry to recommend one model per available provider, excluding baseline."""
    avail = _detect_env_providers()
    latest = get_latest_models()  # {ProviderType: ModelRegistryEntry}
    baseline_name = getattr(getattr(baseline_provider, "provider_type", None), "value", None)
    baseline_model = getattr(baseline_provider, "model", None)
    cands: list[dict[str, str]] = []
    for pt, entry in latest.items():
        pname = pt.value
        if not avail.get(pname):
            continue
        model_name = getattr(entry, "model_name", None)
        if not model_name:
            continue
        if baseline_name == pname and baseline_model == model_name:
            continue
        cands.append({"provider": pname, "model": model_name})
    return cands


def _default_build_provider(spec: dict[str, str]) -> Any:  # noqa: ANN001
    name = str(spec.get("provider", "")).lower()
    model = spec.get("model")
    import os

    if name == "google":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ProviderFactory.create_google(api_key=api_key, model=model)
    if name == "openai":
        return ProviderFactory.create_openai(api_key=os.getenv("OPENAI_API_KEY", ""), model=model)
    if name == "anthropic":
        return ProviderFactory.create_anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            model=model,
        )
    raise ValueError(f"Unknown provider: {name}")
