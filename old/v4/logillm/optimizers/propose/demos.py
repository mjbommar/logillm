from __future__ import annotations

from typing import Any

from ..base.proposal import Proposal
from ..observability import make_change_examples


def select_top_k_demos(
    pool: list[dict[str, Any]], *, k: int, target: str, source: str = "demo_selector"
) -> Proposal:
    """Select top-K demos by 'score' field and emit an examples change mutation.

    Pool items should have: {"text": str, "category": str, "score": float?}
    Returns a Proposal with artifacts["examples"] in signature example format.
    """
    scored = sorted(pool, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    chosen = scored[: max(0, int(k))]
    examples = [
        {
            "input": {"text": str(item.get("text", ""))},
            "output": {"category": str(item.get("category", ""))},
        }
        for item in chosen
    ]
    mut = make_change_examples(
        change_id=f"chg_examples_top{len(examples)}",
        target=target,
        from_ref=None,
        to_ref={"count": len(examples)},
        rationale="Select top-K demonstrations by score to guide model",
        source=source,
    )
    return Proposal(mutations=[mut], artifacts={"examples": examples}, rationale="Top-K by score")


def select_diverse_demos(
    pool: list[dict[str, Any]], *, k: int, target: str, source: str = "demo_diverse"
) -> Proposal:
    """Select demos diversely across categories (one-per-category rotation)."""
    # Group by category preserving order
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in pool:
        cat = str(item.get("category", ""))
        by_cat.setdefault(cat, []).append(item)
    cats = list(by_cat.keys())
    examples: list[dict[str, Any]] = []
    idx_by_cat = dict.fromkeys(cats, 0)
    ci = 0
    while len(examples) < max(0, int(k)) and cats:
        cat = cats[ci % len(cats)]
        items = by_cat.get(cat, [])
        ii = idx_by_cat.get(cat, 0)
        if ii < len(items):
            it = items[ii]
            idx_by_cat[cat] = ii + 1
            examples.append(
                {
                    "input": {"text": str(it.get("text", ""))},
                    "output": {"category": cat},
                }
            )
        ci += 1
        if all(idx_by_cat.get(c, 0) >= len(by_cat.get(c, [])) for c in cats):
            break
    mut = make_change_examples(
        change_id=f"chg_examples_diverse_{len(examples)}",
        target=target,
        from_ref=None,
        to_ref={"count": len(examples)},
        rationale="Select demonstrations diversely across categories",
        source=source,
    )
    return Proposal(
        mutations=[mut], artifacts={"examples": examples}, rationale="Diverse per-category rotation"
    )


__all__ = ["select_top_k_demos", "select_diverse_demos"]
