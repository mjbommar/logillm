from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ...providers.base import BaseProvider
from ...providers.registry import ModelRegistry
from ..pipelines import provider_compare as _prov_mod
from .base import Objective, OptimizeResult, Trial


class ModelOptimizer:
    """Choose provider/model using registry capabilities and objective."""

    def __init__(
        self,
        provider: BaseProvider,
        signature: type[Signature],
        *,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        self.provider = provider
        self.signature = signature
        self.adapter_format = adapter_format
        self.objective = objective or Objective(metric="accuracy", alpha_cost=0.0)
        self.jsonl_path = jsonl_path

    def shortlist(
        self,
        *,
        prefer_native_json: bool = True,
        max_candidates: int = 6,
        max_input_price_per_1m: float | None = None,
        providers: Sequence[str] | None = None,
    ) -> list[Mapping[str, str]]:
        """Auto-build a reasonable candidate list from the registry.

        Filters by provider, optional price ceiling, and prefers native JSON mode.
        """
        reg = ModelRegistry()
        entries = list(reg._models.values())  # type: ignore[attr-defined]
        if providers:
            providers_set = {p.lower() for p in providers}
            entries = [e for e in entries if e.provider.value in providers_set]
        if max_input_price_per_1m is not None:
            entries = [
                e for e in entries if e.pricing.input_price_per_1m <= float(max_input_price_per_1m)
            ]
        if prefer_native_json:
            entries = [e for e in entries if bool(e.capabilities.supports_json_mode)]
        # Cheap-first, then tier
        entries.sort(key=lambda e: (e.pricing.input_price_per_1m, e.tier.value))
        out: list[Mapping[str, str]] = []
        seen = set()
        for e in entries:
            key = (e.provider.value, e.model_name)
            if key in seen:
                continue
            out.append({"provider": e.provider.value, "model": e.model_name})
            seen.add(key)
            if len(out) >= max_candidates:
                break
        return out

    async def optimize(
        self,
        dataset: Iterable[dict[str, Any]],
        *,
        instructions: str,
        candidates: Sequence[Mapping[str, str]],
        metric: str = "accuracy",
        build_provider: Callable[[Mapping[str, str]], BaseProvider] | None = None,
    ) -> OptimizeResult:
        res = await _prov_mod.compare_providers(
            provider=self.provider,
            signature=self.signature,
            dataset=dataset,
            adapter_format=self.adapter_format,
            instructions=instructions,
            candidates=candidates,
            metric=metric,
            jsonl_path=self.jsonl_path,
            build_provider=build_provider,
        )
        trials: list[Trial] = []
        for t in res.get("trials", []):
            details = t.get("details", {})
            trials.append(
                Trial(
                    trial_id=str(t.get("trial_id")),
                    score=self.objective.evaluate(details),
                    metrics=details.get("metrics", {}),
                    usage=details.get("usage", {}),
                    details=details,
                    config={"provider": t.get("provider"), "model": t.get("model")},
                )
            )
        best = (
            max(trials, key=lambda x: x.score) if trials else Trial(trial_id="baseline", score=0.0)
        )
        return OptimizeResult(
            best_score=best.score, best_config=dict(best.config), trials=trials, run_id=None
        )


__all__ = ["ModelOptimizer"]
