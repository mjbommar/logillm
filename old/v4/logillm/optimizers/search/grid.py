from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import product
from typing import Any, Dict, List, Tuple

from ..base.proposal import Proposal
from ..observability import Mutation, make_change_hyperparameters


def _normalize_space(space: Dict[str, Iterable[Any]]) -> List[Tuple[str, Tuple[Any, ...]]]:
    """Normalize a parameter space dict into a list of (name, tuple(values))."""
    norm: List[Tuple[str, Tuple[Any, ...]]] = []
    for k, v in space.items():
        vals = tuple(v if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else list(v))  # type: ignore[arg-type]
        norm.append((k, vals))
    return norm


def generate_grid(space: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    """Generate a full grid of parameter combinations from a discrete space.

    Example:
      generate_grid({"temperature": [0.1, 0.5], "top_p": [0.8, 0.9]})
      -> [{"temperature": 0.1, "top_p": 0.8}, {"temperature": 0.1, "top_p": 0.9}, ...]
    """
    items = _normalize_space(space)
    if not items:
        return []
    keys, values_lists = zip(*items)
    combos: List[Dict[str, Any]] = []
    for vals in product(*values_lists):
        combos.append({k: v for k, v in zip(keys, vals)})
    return combos


def propose_grid_hyperparameters(
    *,
    target: str,
    from_params: Dict[str, Any] | None,
    space: Dict[str, Iterable[Any]],
    source: str = "grid",
    rationale: str | None = None,
) -> Proposal:
    """Create hyperparameter Mutations for each grid combination.

    Returns a Proposal with one Mutation per combination. The Proposal does not apply
    or evaluate candidates — callers (pipelines/orchestrators) control execution and
    telemetry emission.
    """
    base = dict(from_params or {})
    muts: List[Mutation] = []
    for params in generate_grid(space):
        to_value = {**base, **params}
        # Stable change_id encoding: key=value joined by '__', values normalized to str
        suffix = (
            "__".join([f"{k}={str(v).replace('.', '_')}" for k, v in sorted(params.items())])
            or "base"
        )
        muts.append(
            make_change_hyperparameters(
                change_id=f"grid_{suffix}",
                target=target,
                from_value=base,
                to_value=to_value,
                rationale=rationale or "Grid search over hyperparameters",
                source=source,
            )
        )
    return Proposal(mutations=muts)


__all__ = ["generate_grid", "propose_grid_hyperparameters"]
