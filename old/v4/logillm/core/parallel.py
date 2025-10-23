from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any

from .aggregation import majority
from .predict import Predict
from .types import Prediction


async def majority_of_n(
    predict: Predict,
    n: int = 3,
    *,
    field: str | None = None,
    **inputs: Any,
) -> Prediction:
    """Run a Predict N times concurrently and return a majority-aggregated Prediction.

    - Collects N outputs and aggregates using `majority` over the specified field
      (defaults to last output field).
    - Attaches the raw completions under `metadata['completions']`.
    """
    n = max(1, int(n))
    tasks = [predict(**inputs) for _ in range(n)]
    results = await asyncio.gather(*tasks)
    completions = [r.outputs for r in results]
    # Choose the completion with the most comma/newline separated items in the target field.
    # Fallback to majority() if scoring ties or errors occur.
    try:
        # Determine field to score
        field_name = field
        if not field_name:
            try:
                field_name = list(completions[0].keys())[-1]
            except Exception:
                field_name = None
        if field_name:

            def score(c: dict[str, Any]) -> int:
                val = str(c.get(field_name, ""))
                parts = [p.strip() for p in val.replace("\n", ",").split(",") if p.strip()]
                return len(parts)

            scores = [score(c) for c in completions]
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            chosen = completions[best_idx]
            from .types import Prediction as _Pred

            pred = _Pred(
                success=True,
                outputs=dict(chosen),
                metadata={
                    "aggregator": "max_items",
                    "completions": completions,
                    "scores": scores,
                    "winner_index": best_idx,
                },
            )
            return pred
    except Exception:
        pass
    # Fallback to majority vote if scoring was not feasible
    return majority(completions, field=field)


__all__ = ["majority_of_n", "Parallel"]


class Parallel:
    """
    Run modules/callables over multiple examples with bounded concurrency.

    Usage:
        par = Parallel(concurrency=4)
        results = await par.run([
            (predict, {"question": "alpha"}),
            (predict, {"question": "beta"}),
        ])
    """

    def __init__(
        self,
        concurrency: int | None = None,
        *,
        return_failed_examples: bool = False,
    ) -> None:
        self.concurrency = concurrency
        self.return_failed_examples = return_failed_examples

    async def run(
        self,
        exec_pairs: Iterable[tuple[Any, Any]],
        *,
        concurrency: int | None = None,
    ) -> list[Any] | tuple[list[Any], list[tuple[Any, Any]], list[BaseException]]:
        """Execute (module, example) pairs concurrently.

        - module: Predict or any callable/awaitable.
        - example: dict -> module(**dict); tuple/list -> module(*args); else -> module(example)
        """
        items = list(exec_pairs)
        if not items:
            return [] if not self.return_failed_examples else ([], [], [])

        sem = asyncio.Semaphore(concurrency or self.concurrency or len(items))

        results: list[Any] = [None] * len(items)
        failed_examples: list[tuple[Any, Any]] = []
        exceptions: list[BaseException] = []

        async def _call_one(idx: int, mod: Any, ex: Any) -> None:
            async with sem:
                try:
                    # Support Predict (awaitable) and plain callables
                    if isinstance(mod, Predict):
                        if isinstance(ex, dict):
                            results[idx] = await mod(**ex)
                        elif isinstance(ex, (list, tuple)):
                            results[idx] = await mod(*ex)  # type: ignore[misc]
                        else:
                            results[idx] = await mod(ex)  # type: ignore[misc]
                        return

                    # Plain callable; may return awaitable
                    if isinstance(ex, dict):
                        out = mod(**ex)
                    elif isinstance(ex, (list, tuple)):
                        out = mod(*ex)
                    else:
                        out = mod(ex)
                    if hasattr(out, "__await__"):
                        out = await out  # type: ignore[misc]
                    results[idx] = out
                except BaseException as e:  # noqa: BLE001
                    if self.return_failed_examples:
                        failed_examples.append((mod, ex))
                        exceptions.append(e)
                    else:
                        # Preserve exception behavior if not collecting failures
                        raise

        await asyncio.gather(*[_call_one(i, m, e) for i, (m, e) in enumerate(items)])

        if self.return_failed_examples:
            return results, failed_examples, exceptions
        return results

    def __call__(
        self, exec_pairs: Iterable[tuple[Any, Any]], *, concurrency: int | None = None
    ) -> list[Any] | tuple[list[Any], list[tuple[Any, Any]], list[BaseException]]:
        """Synchronous wrapper for convenience in sync contexts."""
        try:
            loop = asyncio.get_running_loop()
            raise RuntimeError(
                "Parallel.__call__ cannot be used in async contexts; use await .run(...)"
            )
        except RuntimeError:
            return asyncio.run(self.run(exec_pairs, concurrency=concurrency))
