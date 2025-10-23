from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any, Dict, List, Tuple

from ..base.proposal import Proposal
from ..observability import Mutation, make_change_hyperparameters


def _coerce_range(value: Any) -> Tuple[float, float] | None:
    """Coerce a value to a (low, high) float tuple if it represents a numeric range.

    Accepts (low, high) tuples or dicts like {"min": x, "max": y}.
    """
    if isinstance(value, tuple) and len(value) == 2:
        lo, hi = value
        try:
            return float(lo), float(hi)
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, dict) and "min" in value and "max" in value:
        try:
            return float(value["min"]), float(value["max"])
        except Exception:  # noqa: BLE001
            return None
    return None


def sample_random(
    space: Dict[str, Iterable[Any] | Tuple[float, float] | Dict[str, Any]],
    *,
    n: int,
    seed: int | None = None,
) -> List[Dict[str, Any]]:
    """Randomly sample parameter sets from a mixed discrete/continuous space.

    - Discrete domains: sequences like [0.1, 0.5, 0.9]
    - Continuous ranges: (low, high) or {"min": low, "max": high}
    """
    rng = random.Random(seed)
    keys = list(space.keys())
    samples: List[Dict[str, Any]] = []
    for _ in range(max(0, int(n))):
        params: Dict[str, Any] = {}
        for k in keys:
            dom = space[k]
            r = _coerce_range(dom)
            if r is not None:
                lo, hi = r
                params[k] = lo + (hi - lo) * rng.random()
            else:
                seq = list(dom)  # type: ignore[arg-type]
                if not seq:
                    continue
                params[k] = rng.choice(seq)
        samples.append(params)
    return samples


def propose_random_hyperparameters(
    *,
    target: str,
    from_params: Dict[str, Any] | None,
    space: Dict[str, Iterable[Any] | Tuple[float, float] | Dict[str, Any]],
    n: int,
    source: str = "random",
    seed: int | None = None,
    rationale: str | None = None,
) -> Proposal:
    """Create hyperparameter Mutations for N random samples from the space."""
    base = dict(from_params or {})
    muts: List[Mutation] = []
    for params in sample_random(space, n=n, seed=seed):
        to_value = {**base, **params}
        suffix = (
            "__".join(
                [f"{k}={str(round(v, 6)).replace('.', '_')}" for k, v in sorted(params.items())]
            )
            or "base"
        )
        muts.append(
            make_change_hyperparameters(
                change_id=f"rand_{suffix}",
                target=target,
                from_value=base,
                to_value=to_value,
                rationale=rationale or "Random search over hyperparameters",
                source=source,
            )
        )
    return Proposal(mutations=muts)


__all__ = ["sample_random", "propose_random_hyperparameters"]
