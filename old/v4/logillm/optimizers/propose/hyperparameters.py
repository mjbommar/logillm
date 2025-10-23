from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..base.proposal import Proposal
from ..observability import Mutation, make_change_hyperparameters


def propose_temperature_grid(
    *,
    target: str,
    from_params: dict[str, Any] | None,
    values: Iterable[float],
    source: str = "grid",
    rationale: str | None = None,
) -> Proposal:
    """Propose a grid of temperature values as hyperparameter mutations.

    This function does not apply the changes; it only returns typed Mutations.
    An orchestrator/pipeline should apply/evaluate them in order.
    """
    muts: list[Mutation] = []
    base = from_params or {}
    for v in values:
        muts.append(
            make_change_hyperparameters(
                change_id=f"chg_temp_{str(v).replace('.', '_')}",
                target=target,
                from_value=base,
                to_value={**base, "temperature": float(v)},
                rationale=rationale or "Grid-search temperature for accuracy/consistency tradeoff",
                source=source,
            )
        )
    return Proposal(mutations=muts)


__all__ = ["propose_temperature_grid"]


def propose_params_grid(
    *,
    target: str,
    grid: Mapping[str, Sequence[Any]],
    base: dict[str, Any] | None = None,
    source: str = "grid",
) -> Proposal:
    """Propose a full grid of hyperparameter combinations."""
    from itertools import product

    keys = list(grid.keys())
    vals = [list(grid[k]) for k in keys]
    muts: list[Mutation] = []
    base_params = dict(base or {})
    for combo in product(*vals):
        params = dict(base_params)
        for k, v in zip(keys, combo, strict=False):
            params[k] = v
        cid = "chg_hparams_" + "_".join(
            f"{k}={str(v).replace('.', '_')}" for k, v in zip(keys, combo, strict=False)
        )
        muts.append(
            make_change_hyperparameters(
                change_id=cid[:64],
                target=target,
                from_value=base_params,
                to_value=params,
                rationale="Grid-search hyperparameters",
                source=source,
            )
        )
    return Proposal(mutations=muts)


def propose_params_lhs(
    *,
    target: str,
    space: Mapping[str, Any],
    n_samples: int,
    base: dict[str, Any] | None = None,
    seed: int | None = None,
) -> Proposal:
    """Propose hyperparameters using Latin Hypercube Sampling over the space."""
    from ..search.lhs import LatinHypercubeSearch

    lhs = LatinHypercubeSearch(dict(space), n_samples=int(n_samples), seed=seed)
    muts: list[Mutation] = []
    base_params = dict(base or {})
    for i, cfg in enumerate(lhs.suggest(n_samples), start=1):
        params = dict(base_params)
        params.update(cfg)
        muts.append(
            make_change_hyperparameters(
                change_id=f"chg_lhs_{i}",
                target=target,
                from_value=base_params,
                to_value=params,
                rationale="Latin Hypercube sample",
                source="lhs",
            )
        )
    return Proposal(mutations=muts)
