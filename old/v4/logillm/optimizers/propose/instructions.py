from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from ..base.proposal import Proposal
from ..observability import make_change_prompt_instructions


def propose_instruction_clarify(
    *,
    target: str,
    from_text: str,
    categories: list[str],
    dataset: Iterable[dict[str, Any]] | None = None,
    source: str = "rule_based+explain",
) -> Proposal:
    """Propose clearer classification instructions with explicit categories and JSON output.

    Returns a Proposal containing a prompt_instructions Mutation and the concrete
    'instructions' artifact to apply.
    """
    cats = ", ".join(categories)
    to_text = (
        "You are a classifier. Label the support ticket into exactly one category.\n"
        f"Choose ONLY from: {cats}.\n"
        "Return a JSON object with field 'category' set to the chosen category."
    )

    # Build a compact rationale; optionally reference dataset balance if provided
    rationale = "Make allowed categories explicit and constrain output to JSON to reduce ambiguity and parse errors."
    if dataset is not None:
        counts = Counter(d.get("category") for d in dataset if d.get("category"))
        if counts:
            balance = "; ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            rationale += f" Dataset balance: {balance}."

    mut = make_change_prompt_instructions(
        change_id="chg_prompt_clarify",
        target=target,
        from_text=from_text,
        to_text=to_text,
        rationale=rationale,
        source=source,
    )

    return Proposal(mutations=[mut], artifacts={"instructions": to_text}, rationale=rationale)


def propose_instruction_reasoning(
    *,
    target: str,
    from_text: str | None,
    categories: list[str] | None = None,
    source: str | None = "reasoning",
    dataset: list[dict[str, Any]] | None = None,
) -> Proposal:
    """Propose instructions that encourage silent reasoning and stricter output.

    Adds analysis-first guidance and tie-breaking rules while keeping the output JSON-only.
    """
    cats = ", ".join(categories or [])
    to_text = (
        "You are a classifier. First, think silently about signals in the ticket (billing actions, errors, shipment state).\n"
        "Decide exactly one best category. Do NOT reveal your reasoning.\n"
        + (f"Choose ONLY from: {cats}.\n" if cats else "")
        + "Return a JSON object with field category set to the chosen category. If ambiguous, choose the closest by strongest evidence."
    )

    rationale = "Encourage private reasoning to improve decision quality while constraining outputs to strict JSON and explicit category set."
    mut = make_change_prompt_instructions(
        change_id="chg_prompt_reasoning",
        target=target,
        from_text=from_text,
        to_text=to_text,
        rationale=rationale,
        source=source,
    )
    return Proposal(mutations=[mut], artifacts={"instructions": to_text}, rationale=rationale)


__all__ = [
    "propose_instruction_clarify",
    "propose_instruction_reasoning",
    "propose_instruction_strict",
]


def propose_instruction_strict(
    *,
    target: str,
    from_text: str | None,
    categories: list[str] | None = None,
    source: str | None = "strict",
) -> Proposal:
    """Propose stricter instructions with explicit JSON-only output and validation hints."""
    cats = ", ".join(categories or [])
    to_text = (
        "You are a classifier. Choose exactly one best category. Do not output any prose.\n"
        + (f"Allowed categories: {cats}.\n" if cats else "")
        + 'Return exactly this JSON: {"category": <one of the allowed categories>}.'
    )
    rationale = "Tighten output to strict JSON and limit content to reduce parsing errors."
    mut = make_change_prompt_instructions(
        change_id="chg_prompt_strict",
        target=target,
        from_text=from_text,
        to_text=to_text,
        rationale=rationale,
        source=source,
    )
    return Proposal(mutations=[mut], artifacts={"instructions": to_text}, rationale=rationale)
