from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterable
from typing import Any

from ..base import Trial, TrialResult


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine in a sync context, even if a loop is running.

    If no event loop is running, use asyncio.run(). If inside a running loop,
    execute the coroutine in a separate thread with its own loop.
    """
    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False
    if not running:
        return asyncio.run(coro)

    result: list[Any] = []
    error: list[BaseException] = []

    def _target() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as e:  # pragma: no cover - defensive
            error.append(e)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join()
    if error:
        raise error[0]
    return result[0]


class DatasetEvaluator:
    """Runs a module across a dataset and aggregates metric scores via Objective.

    Note: simple asyncio.run usage; future: anyio/loop-aware and concurrency.
    """

    def __init__(self, objective: Any, *, max_concurrency: int | None = None):
        self.objective = objective
        self.max_concurrency = max(1, int(max_concurrency)) if max_concurrency else None

    async def _call(self, module: Any, item: dict[str, Any]) -> Any:
        return await module(**item.get("inputs", {}))

    def evaluate(
        self,
        *,
        module: Any,
        dataset: Iterable[dict],
        objective: Any | None = None,
    ) -> TrialResult:
        start = time.time()
        objective = objective or self.objective
        ds_list = list(dataset)
        item_metrics: list[dict[str, float]] = [None] * len(ds_list)  # type: ignore[assignment]
        predictions: list[Any] = [None] * len(ds_list)  # type: ignore[assignment]

        async def _run_all() -> None:
            if self.max_concurrency and self.max_concurrency > 1:
                sem = asyncio.Semaphore(self.max_concurrency)

                async def _bounded_call(idx: int, it: dict[str, Any]) -> None:
                    async with sem:
                        pred = await self._call(module, it)
                        predictions[idx] = pred
                tasks = [
                    asyncio.create_task(_bounded_call(i, it)) for i, it in enumerate(ds_list)
                ]
                await asyncio.gather(*tasks)
            else:
                for i, it in enumerate(ds_list):
                    predictions[i] = await self._call(module, it)

        # Execute calls (concurrently if configured)
        _run_coro_sync(_run_all())

        # Score
        for i, item in enumerate(ds_list):
            pred = predictions[i]
            per_item: dict[str, float] = {}
            y_pred = pred.outputs
            y_true = item.get("outputs")
            for spec in objective.metrics:
                per_item[spec.name] = float(spec.scorer(y_pred=y_pred, y_true=y_true, item=item))
            item_metrics[i] = per_item

        fitness, agg_metrics, constraints = objective.score(item_metrics)
        return TrialResult(
            trial=Trial(id="eval", parent_id=None, mutations=[]),
            fitness=fitness,
            metrics=agg_metrics,
            constraints=constraints,
            predictions=predictions,
            duration_sec=time.time() - start,
        )


__all__ = ["DatasetEvaluator"]
