from __future__ import annotations

from collections.abc import Iterable

from ...core.types import AdapterFormat
from ..base.proposal import Proposal
from ..observability import Mutation, make_change_adapter_format


def propose_adapter_candidates(
    *,
    target: str,
    current: AdapterFormat,
    candidates: Iterable[AdapterFormat],
    source: str = "rule",
    rationale: str = "Compare adapter formats to reduce parse errors and improve structured output.",
) -> Proposal:
    muts: list[Mutation] = []
    for fmt in candidates:
        if fmt == current:
            continue
        muts.append(
            make_change_adapter_format(
                change_id=f"chg_adapter_{fmt.value}",
                target=target,
                from_value={"adapter": current.value},
                to_value={"adapter": fmt.value},
                rationale=rationale,
                source=source,
            )
        )
    return Proposal(mutations=muts)


__all__ = ["propose_adapter_candidates"]
