from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = 1


@dataclass
class SuggestionEvent:
    schema_version: int
    proposer: Any
    count: int
    rationale: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class BudgetStopEvent:
    schema_version: int
    reason: str
    snapshot: dict[str, Any]


__all__ = ["SCHEMA_VERSION", "SuggestionEvent", "BudgetStopEvent"]

