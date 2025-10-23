from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..observability import Mutation


@dataclass
class Proposal:
    """Standard proposer return type.

    - mutations: typed, masked changes for observability
    - artifacts: concrete data needed to apply/evaluate the proposal (e.g., new instructions or examples)
    - rationale: optional human-readable summary
    - component_id: optional identifier for attribution
    """

    mutations: list[Mutation] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    rationale: str | None = None
    component_id: str | None = None


__all__ = ["Proposal"]
