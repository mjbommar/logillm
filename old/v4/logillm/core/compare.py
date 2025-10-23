from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, Callable

from .predict import Predict
from .types import Prediction


def _default_score(outputs: dict[str, Any]) -> float:
    # Prefer last field if available
    if not outputs:
        return 0.0
    last_val = str(list(outputs.values())[-1])
    # Heuristic: score by number of comma- or newline-separated items
    parts = [p.strip() for p in last_val.replace("\n", ",").split(",") if p.strip()]
    return float(len(parts))


async def best_of_chains(
    chains: Iterable[Predict],
    *,
    inputs: dict[str, Any] | None = None,
    score_fn: Callable[[dict[str, Any]], float] | None = None,
) -> tuple[Prediction, list[Prediction]]:
    """Run multiple Predict chains and return the best by a scoring function.

    Returns (winner_prediction, all_predictions). Does not modify provider APIs.
    """
    inputs = inputs or {}
    score = score_fn or _default_score
    tasks = [chain(**inputs) for chain in chains]
    results = await asyncio.gather(*tasks)
    scored = [(score(r.outputs if hasattr(r, "outputs") else {}), i) for i, r in enumerate(results)]
    scored.sort(key=lambda x: x[0], reverse=True)
    winner = results[scored[0][1]] if results else Prediction(success=False, error="no results")
    # Attach diagnostics
    if hasattr(winner, "metadata") and isinstance(winner.metadata, dict):
        winner.metadata.setdefault("comparison", {})
        winner.metadata["comparison"].update(
            {
                "scores": [float(s) for (s, _) in scored],
                "winner_index": int(scored[0][1]) if scored else -1,
            }
        )
    return winner, results


__all__ = ["best_of_chains"]
