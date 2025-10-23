from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ..compose import CoOptimizeConfig, CoOptimizer
from ..simple import Objective


class CostAwareModelSelector:
    """Cost-aware model and adapter selector.

    Runs: Adapter → Model (with cost-aware objective)
    Good when cost is a first-class constraint and you want a quick comparison.
    """

    def __init__(
        self,
        provider: Any,
        signature: type[Signature],
        *,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        objective: Objective | None = None,
        jsonl_path: str = "logs/optim.jsonl",
    ) -> None:
        cfg = CoOptimizeConfig(
            adapter_format=adapter_format,
            objective=objective or Objective(metric="accuracy", alpha_cost=0.02),
            use_examples=False,
            use_instructions=False,
            use_hyperparams=False,
            use_adapter=True,
            use_model=True,
            jsonl_path=jsonl_path,
        )
        self._co = CoOptimizer(provider, signature, cfg)

    async def optimize(
        self,
        *,
        dataset: Iterable[dict[str, Any]],
        instructions: str,
        model_candidates: Sequence[Mapping[str, str]],
        build_provider: Callable[[Mapping[str, str]], Any],
    ) -> dict[str, Any]:
        return await self._co.optimize(
            dataset=dataset,
            instructions=instructions,
            model_candidates=list(model_candidates),
            build_provider=build_provider,
        )


__all__ = ["CostAwareModelSelector"]
