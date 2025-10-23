from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..base import PromptMutation
from ..base.types import Candidate


@dataclass
class PromptProposer:
    """Compose full prompt candidates from instruction strings.

    Minimal: accept a catalog of instruction templates and wrap into candidates.
    """

    catalog: list[str]

    def propose(self, n: int, *, dataset: list[dict[str, Any]] | None = None) -> list[Candidate]:
        candidates: list[Candidate] = []
        for i, instr in enumerate(self.catalog[:n]):
            cand = Candidate(
                id=f"prompt{i+1}",
                mutations=[PromptMutation(payload={"instructions": instr}, kind="prompt")],
                rationale="catalog entry",
                proposed_by=self.__class__.__name__,
            )
            candidates.append(cand)
        return candidates


__all__ = ["PromptProposer"]

