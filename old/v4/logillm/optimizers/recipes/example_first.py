from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ...core.signatures.base import Signature
from ...core.types import AdapterFormat
from ..compose import CoOptimizeConfig, CoOptimizer
from ..simple import Objective


class ExampleFirstTuner:
    """Example-first tuner.

    Runs: Examples → Instructions → Hyperparameters
    Good when you have a pool of labeled examples to select from.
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
            objective=objective or Objective(metric="accuracy"),
            use_examples=True,
            use_instructions=True,
            use_hyperparams=True,
            use_adapter=False,
            use_model=False,
            jsonl_path=jsonl_path,
        )
        self._co = CoOptimizer(provider, signature, cfg)

    async def optimize(
        self,
        *,
        dataset: Iterable[dict[str, Any]],
        train_pool: Sequence[dict[str, Any]],
        instructions: str,
        categories: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return await self._co.optimize(
            dataset=dataset,
            train_pool=list(train_pool),
            instructions=instructions,
            categories=list(categories or []),
        )


__all__ = ["ExampleFirstTuner"]
