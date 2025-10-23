from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..base.proposal import Proposal
from ..observability import Mutation, make_change_provider_model


def propose_provider_model_candidates(
    *,
    target: str,
    current: Mapping[str, str] | None,
    candidates: Iterable[Mapping[str, str]],
    source: str = "rule",
    rationale: str = "Switch provider/model to improve capability, latency, or cost.",
) -> Proposal:
    """Propose provider/model swaps.

    - current: {"provider": "openai|anthropic|google", "model": "model-id"}
    - candidates: iterable of same-shaped dicts
    Returns typed Mutations for observability; does not apply changes.
    """
    cur = dict(current or {})
    muts: list[Mutation] = []
    for cand in candidates:
        to_val = {"provider": cand.get("provider"), "model": cand.get("model")}
        if not to_val["provider"] or not to_val["model"]:
            continue
        # Skip proposing the identical provider/model
        if (
            cur
            and cur.get("provider") == to_val["provider"]
            and cur.get("model") == to_val["model"]
        ):
            continue
        muts.append(
            make_change_provider_model(
                change_id=f"chg_provider_{to_val['provider']}_{to_val['model']}",
                target=target,
                from_value=cur or None,
                to_value=to_val,
                rationale=rationale,
                source=source,
                context={"capabilities": {}},
            )
        )
    return Proposal(mutations=muts)


__all__ = ["propose_provider_model_candidates"]
