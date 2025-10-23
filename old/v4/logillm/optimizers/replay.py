from __future__ import annotations

from typing import Any

from ..core.signatures.base import Signature
from ..core.types import AdapterFormat
from ..providers.base import BaseProvider
from ..providers.factory import ProviderFactory
from .observability import OptimizationEvent, OptimizationEventType, OptimizationJSONLWriter


async def replay_from_recipe(
    *,
    recipe: dict[str, Any],
    signature: type[Signature],
    dataset: list[dict[str, Any]],
    instructions: str,
    jsonl_path: str = "logs/replay.jsonl",
) -> tuple[float, dict[str, Any]]:
    """Replay a single evaluation from a reproduce recipe.

    Requires the original instructions text (recipe stores only a hash for safety).
    Uses provider/model and adapter from the recipe, plus generation_params.
    """
    provider_name = recipe.get("provider")
    model = recipe.get("model")
    adapter = recipe.get("adapter") or recipe.get("adapter_format")
    generation_params = recipe.get("generation_params") or {}

    if not provider_name or not model:
        raise ValueError("Recipe missing provider/model")
    if not adapter:
        raise ValueError("Recipe missing adapter")

    # Build provider from environment using ProviderFactory
    provider_name = str(provider_name).lower()
    provider: BaseProvider
    if provider_name == "google":
        provider = ProviderFactory.create_google(model=model)
    elif provider_name == "openai":
        provider = ProviderFactory.create_openai(api_key="", model=model)
    elif provider_name == "anthropic":
        provider = ProviderFactory.create_anthropic(api_key="", model=model)
    else:
        raise ValueError(f"Unknown provider in recipe: {provider_name}")

    writer = OptimizationJSONLWriter(jsonl_path)
    run_id = f"replay_{provider_name}_{model}"
    trial_id = f"trial_replay_{adapter}"
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.RUN_START,
            run_id=run_id,
            data={"replay": True},
        )
    )
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_START,
            run_id=run_id,
            trial_id=trial_id,
            data={"changes": []},
        )
    )

    # Import here so tests can monkeypatch evaluate_dataset
    from . import evaluate as _eval_mod  # type: ignore

    score, details = await _eval_mod.dataset.evaluate_dataset(
        writer=writer,
        run_id=run_id,
        trial_id=trial_id,
        provider=provider,
        signature=signature,
        dataset=dataset,
        adapter_format=AdapterFormat(str(adapter)),
        metric="accuracy",
        instructions=instructions,
        generation_params=generation_params,
    )

    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.TRIAL_RESULT,
            run_id=run_id,
            trial_id=trial_id,
            data={"metrics": details.get("metrics", {}), "fitness": score},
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
    return score, details


__all__ = ["replay_from_recipe"]
