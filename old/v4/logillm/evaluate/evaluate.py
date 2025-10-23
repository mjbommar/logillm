"""
Evaluate: A plain-English evaluator for simple program checks.

Plain-English description:
- Evaluate a signature on a small dataset with a simple metric (e.g., accuracy).
- Uses existing provider + adapter machinery and emits lightweight progress.
- Designed for quick checks, demos, and small experiments.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from typing import Any

from ..core.signatures import Signature, create_signature
from ..core.types import AdapterFormat
from ..optimizers.evaluate.dataset import evaluate_dataset
from ..optimizers.observability import OptimizationJSONLWriter
from ..providers import (
    BaseProvider,
    create_anthropic_provider,
    create_google_provider,
    create_openai_provider,
)


class Evaluate:
    """
    Evaluate(signature, provider=None, adapter_format=AdapterFormat.JSON)

    Minimal evaluator that runs a dataset through a signature and computes a metric.
    """

    def __init__(
        self,
        signature: str | type[Signature],
        *,
        provider: BaseProvider | None = None,
        adapter_format: AdapterFormat = AdapterFormat.JSON,
        writer: OptimizationJSONLWriter | None = None,
        log_path: str = "logs/optim.jsonl",
    ) -> None:
        self._signature = create_signature(signature) if isinstance(signature, str) else signature
        self._provider = provider or self._detect_provider()
        self._adapter_format = adapter_format
        self._writer = writer or OptimizationJSONLWriter(path=log_path)

    def _detect_provider(self) -> BaseProvider:
        if os.getenv("OPENAI_API_KEY"):
            from typing import cast as _cast

            return create_openai_provider(api_key=_cast(str, os.getenv("OPENAI_API_KEY")))
        if os.getenv("ANTHROPIC_API_KEY"):
            from typing import cast as _cast

            return create_anthropic_provider(api_key=_cast(str, os.getenv("ANTHROPIC_API_KEY")))
        if os.getenv("GOOGLE_API_KEY"):
            from typing import cast as _cast

            return create_google_provider(api_key=_cast(str, os.getenv("GOOGLE_API_KEY")))
        raise RuntimeError("No provider API key found in environment.")

    async def run(
        self,
        dataset: Iterable[dict[str, Any]],
        metric: str = "accuracy",
        instructions: str | None = None,
        generation_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_id = f"eval-{int(time.time())}"
        trial_id = f"trial-{int(time.time() * 1000)}"
        score, details = await evaluate_dataset(
            writer=self._writer,
            run_id=run_id,
            trial_id=trial_id,
            provider=self._provider,
            signature=self._signature
            if isinstance(self._signature, type)
            else type(self._signature),
            dataset=dataset,
            adapter_format=self._adapter_format,
            metric=metric,
            instructions=instructions,
            generation_params=generation_params,
        )
        return {"score": score, **details}
