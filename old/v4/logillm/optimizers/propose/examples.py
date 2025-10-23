from __future__ import annotations

from collections import Counter
from typing import Any

from ...core.modules.learn import Learn, LearnConfig
from ..base.proposal import Proposal
from ..observability import make_change_examples


def bootstrap_examples(
    dataset: list[dict[str, Any]],
    *,
    categories: list[str],
    max_new: int,
    balance: bool = True,
) -> Proposal:
    """Create synthetic paraphrases of existing examples.

    Provider-free and deterministic; designed for unit tests and smoke runs.
    Returns (new_examples, context_info).
    """
    if max_new <= 0 or not dataset:
        ctx = {"rationale": "No bootstrapping requested."}
        mut = make_change_examples(
            change_id="chg_examples_none",
            target="dataset",
            from_ref={"count": len(dataset)},
            to_ref={"count": len(dataset), "added": 0},
            rationale=ctx["rationale"],
            source="paraphrase+balance",
        )
        return Proposal(mutations=[mut], artifacts={"examples": []}, rationale=ctx["rationale"])

    synonyms = {
        "billing": [
            ("charged", "billed"),
            ("invoice", "bill"),
            ("refund", "reimbursement"),
        ],
        "technical": [
            ("crashes", "stops working"),
            ("error", "bug"),
            ("slow", "laggy"),
        ],
        "account": [
            ("password", "passcode"),
            ("login", "sign in"),
            ("email", "mail address"),
        ],
        "general": [
            ("how do I", "what is the way to"),
            ("where can I", "how can I"),
            ("do you have", "is there"),
        ],
    }

    counts = Counter(d.get("category") for d in dataset if d.get("category") in categories)
    order = list(categories)
    if balance:
        order.sort(key=lambda c: counts.get(c, 0))

    new_examples: list[dict[str, Any]] = []
    for category in order:
        cat_examples = [d for d in dataset if d.get("category") == category]
        if not cat_examples:
            continue
        pairs = synonyms.get(category, [])
        for ex in cat_examples:
            text = ex.get("text") or ex.get("ticket") or ex.get("message")
            if not isinstance(text, str):
                continue
            for a, b in pairs:
                if a in text:
                    paraphrased = text.replace(a, b)
                else:
                    paraphrased = f"{text} (regarding {category})"
                new_examples.append({"text": paraphrased, "category": category})
                if len(new_examples) >= max_new:
                    rationale = _bootstrap_rationale(counts, len(new_examples))
                    mut = make_change_examples(
                        change_id=f"chg_examples_{len(new_examples)}",
                        target="dataset",
                        from_ref={"count": len(dataset)},
                        to_ref={
                            "count": len(dataset) + len(new_examples),
                            "added": len(new_examples),
                        },
                        rationale=rationale,
                        source="paraphrase+balance",
                    )
                    return Proposal(
                        mutations=[mut], artifacts={"examples": new_examples}, rationale=rationale
                    )

    new_examples = new_examples[:max_new]
    rationale = _bootstrap_rationale(counts, len(new_examples))
    mut = make_change_examples(
        change_id=f"chg_examples_{len(new_examples)}",
        target="dataset",
        from_ref={"count": len(dataset)},
        to_ref={"count": len(dataset) + len(new_examples), "added": len(new_examples)},
        rationale=rationale,
        source="paraphrase+balance",
    )
    return Proposal(mutations=[mut], artifacts={"examples": new_examples}, rationale=rationale)


def _bootstrap_rationale(counts: Counter[str], n_added: int) -> str:
    dist = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return (
        f"Added {n_added} paraphrased examples to improve coverage and balance. "
        f"Original distribution: {dist}"
    )


__all__ = ["bootstrap_examples", "bootstrap_examples_learned"]


def bootstrap_examples_learned(
    dataset: list[dict[str, Any]],
    *,
    categories: list[str],
    max_new: int,
    balance: bool = True,
) -> Proposal:
    """Bootstrap examples using the Learn module to inform rationale.

    - Adds dataset items as Learn examples (input=text, expected_output=category)
    - Runs a lightweight learn_from_examples to surface patterns
    - Generates paraphrases using the same deterministic scheme as bootstrap_examples
    - Returns (new_examples, context) where context includes a rationale with learned insights
    """
    base = bootstrap_examples(dataset, categories=categories, max_new=max_new, balance=balance)

    # Use Learn to derive a short, human-readable rationale extension
    try:
        learner = Learn(LearnConfig(min_examples_for_learning=3))
        for item in dataset:
            text = item.get("text") or item.get("ticket") or item.get("message")
            cat = item.get("category")
            if isinstance(text, str) and isinstance(cat, str):
                learner.add_example({"text": text}, expected_output=cat)
        result = learner.learn_from_examples()
        learned_bits: list[str] = []
        if result.get("success"):
            if result.get("improvements"):
                learned_bits.append(
                    "improvements: " + ", ".join(result.get("improvements", [])[:3])
                )
        if learned_bits:
            suffix = " | learned: " + "; ".join(learned_bits)
            base.rationale = ((base.rationale or "") + suffix).strip()
            # Also propagate to mutation rationale for observability expectations
            for m in base.mutations:
                try:
                    m.rationale = (m.rationale or "") + suffix
                except Exception:
                    pass
    except Exception:
        # Learning is best-effort and must not break bootstrapping
        pass

    return base


def propose_examples_contrastive(
    dataset: list[dict[str, Any]],
    *,
    categories: list[str],
    per_category: int = 1,
    source: str = "contrastive",
) -> Proposal:
    """Create simple contrastive examples by generating near-miss phrasings.

    Deterministic and provider-free: picks one example per category and crafts a
    near-miss phrasing that could be confused with a neighboring class.
    """
    if not categories:
        return Proposal(
            mutations=[], artifacts={"examples": []}, rationale="No categories provided"
        )
    neighbor = {c: categories[(i + 1) % len(categories)] for i, c in enumerate(categories)}
    artifacts: list[dict[str, Any]] = []
    for cat in categories:
        base = next(
            (d for d in dataset if d.get("category") == cat and isinstance(d.get("text"), str)),
            None,
        )
        if not base:
            continue
        txt = base["text"]
        nn = neighbor.get(cat, cat)
        contrast = f"{txt} (not about {nn})"
        artifacts.append({"text": contrast, "category": cat})
        if len([a for a in artifacts if a["category"] == cat]) >= per_category:
            continue
    mut = make_change_examples(
        change_id=f"chg_examples_contrastive_{len(artifacts)}",
        target="dataset",
        from_ref={"count": len(dataset)},
        to_ref={"count": len(dataset) + len(artifacts), "added": len(artifacts)},
        rationale="Add contrastive near-miss phrasings to sharpen boundaries",
        source=source,
    )
    return Proposal(
        mutations=[mut],
        artifacts={"examples": artifacts},
        rationale="Contrastive near-miss synthesis",
    )
