from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..base import DemoMutation
from ..base.types import Candidate


@dataclass
class ExampleProposer:
    """Propose demonstrations from dataset examples.

    Modes:
      - zero_shot: ignore dataset, returns empty or template demos (not implemented)
      - from_dataset: select top-k examples as labeled demos
    """

    k: int = 3

    def propose(self, n: int, *, dataset: list[dict[str, Any]]) -> list[Candidate]:
        # For now, pick first k examples as a single candidate selection
        selected = dataset[: self.k]
        cand = Candidate(
            id="demos1",
            mutations=[DemoMutation(payload={"selected": selected}, kind="demo")],
            rationale="top-k from dataset order",
            proposed_by=self.__class__.__name__,
        )
        return [cand]


__all__ = ["ExampleProposer"]

