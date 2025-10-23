from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MutationKind(str, Enum):
    PARAMETER = "parameter"
    PROMPT = "prompt"
    DEMO = "demo"


@dataclass
class Candidate:
    """Proposed change set before evaluation."""

    id: str
    mutations: list[Any]  # ParameterMutation | PromptMutation | DemoMutation
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    proposed_by: str = ""
    est_cost: float | None = None


class StopReason(str, Enum):
    MAX_TRIALS = "max_trials"
    MAX_TIME = "max_time"
    PATIENCE = "patience"
    MAX_COST = "max_cost"
    NO_SUGGESTIONS = "no_suggestions"
    USER = "user"


__all__ = ["MutationKind", "Candidate", "StopReason"]

