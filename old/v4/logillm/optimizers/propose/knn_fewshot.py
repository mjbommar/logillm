from __future__ import annotations

from typing import Any

from ..base.proposal import Proposal
from ..metrics.scorers import jaccard_tokens
from ..observability import make_change_examples


def select_knn_representatives(
    dataset: list[dict[str, Any]], *, k_per_category: int, target: str, source: str = "knn_fewshot"
) -> Proposal:
    """Select representative examples per category using simple lexical centrality.

    For each category, score each example by average Jaccard similarity to others
    in the same category and pick top-k.
    Returns signature-formatted examples and an examples mutation.
    """
    # Group by category
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in dataset:
        cat = str(item.get("category", ""))
        by_cat.setdefault(cat, []).append(item)

    selected: list[dict[str, Any]] = []
    for cat, items in by_cat.items():
        if not items:
            continue
        # Precompute text
        texts = [str(it.get("text") or it.get("ticket") or it.get("message") or "") for it in items]
        n = len(items)
        scores = []
        for i in range(n):
            sims = []
            for j in range(n):
                if i == j:
                    continue
                sims.append(jaccard_tokens(texts[i], texts[j], lowercase=True))
            scores.append(sum(sims) / max(1, len(sims)))
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)
        for idx in order[: max(0, int(k_per_category))]:
            it = items[idx]
            selected.append(
                {
                    "input": {
                        "text": str(it.get("text") or it.get("ticket") or it.get("message") or "")
                    },
                    "output": {"category": cat},
                }
            )

    mut = make_change_examples(
        change_id=f"chg_examples_knn_{len(selected)}",
        target=target,
        from_ref=None,
        to_ref={"count": len(selected)},
        rationale="Select central examples per category using token Jaccard",
        source=source,
    )
    return Proposal(
        mutations=[mut], artifacts={"examples": selected}, rationale="Central per-category examples"
    )


__all__ = ["select_knn_representatives"]
