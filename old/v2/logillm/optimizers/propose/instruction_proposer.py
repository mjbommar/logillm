from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..base import PromptMutation
from ..base.types import Candidate


@dataclass
class InstructionProposer:
    """Generate instruction candidates from a dataset summary.

    Minimal heuristic version: derives simple instructions from output keys/values.
    A provider-backed implementation can replace `propose` later.
    """

    seed: int | None = None

    def propose(self, n: int, *, dataset: list[dict[str, Any]]) -> list[Candidate]:
        # Heuristic: if outputs contain a single key with a common affirmative/negative,
        # propose instructions that bias towards the correct value.
        out_keys: set[str] = set()
        values: set[str] = set()
        for ex in dataset[:10]:
            outputs = ex.get("outputs", {}) or {}
            out_keys.update(outputs.keys())
            for v in outputs.values():
                if isinstance(v, str):
                    values.add(v.lower())

        candidates: list[Candidate] = []
        base_instr = "Follow the task carefully and answer accurately."
        options: list[str] = []
        if out_keys:
            key_list = ", ".join(sorted(out_keys))
            options.append(f"Given the inputs, produce correct values for: {key_list}.")
        if "yes" in values:
            options.append("If appropriate, answer YES concisely.")
        if "no" in values:
            options.append("If appropriate, answer NO concisely.")
        if not options:
            options = ["Return the requested outputs succinctly."]

        # Create up to n unique instruction candidates
        for i, opt in enumerate(options[: max(1, n)]):
            text = base_instr + " " + opt
            cand = Candidate(
                id=f"instr{i+1}",
                mutations=[PromptMutation(payload={"instructions": text}, kind="prompt")],
                rationale="dataset-derived instruction",
                proposed_by=self.__class__.__name__,
            )
            candidates.append(cand)
        return candidates[:n]


__all__ = ["InstructionProposer"]

