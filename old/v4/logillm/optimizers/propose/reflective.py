from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ...core.modules.explain import Explain, ExplainConfig
from ..base.proposal import Proposal
from ..observability import make_change_prompt_instructions


@dataclass
class ReflectiveInstructionProposer:
    """Heuristic reflective proposer using Explain for rationale.

    This minimal version does not require a provider. It crafts a clearer
    instruction that enumerates categories and requests JSON output, and it
    composes a rationale using the Explain module based on dataset balance.
    """

    categories: list[str]

    def __post_init__(self) -> None:
        self._explainer = Explain(ExplainConfig(detail_level="basic"))

    def propose(
        self,
        *,
        target: str,
        from_text: str | None,
        dataset: Iterable[dict[str, Any]] | None = None,
        source: str = "reflect+explain",
    ) -> Proposal:
        cats = ", ".join(self.categories)
        to_text = (
            "You are a classifier. Label the support ticket into exactly one category.\n"
            f"Choose ONLY from: {cats}.\n"
            "Return a JSON object with field 'category' set to the chosen category."
        )
        # Build concise rationale
        rationale = "Refine prompt for clarity; enumerate categories and fix JSON output."
        try:
            counts: dict[str, int] = {}
            if dataset is not None:
                for d in dataset:
                    c = d.get("category")
                    if isinstance(c, str):
                        counts[c] = counts.get(c, 0) + 1
            if counts:
                steps = self._explainer.explain_task(
                    task="improve classification prompt clarity",
                    context={"categories": self.categories, "dataset_balance": counts},
                )
                extra = "; ".join([s.outcome or s.description for s in steps[:2] if s])
                if extra:
                    rationale = rationale + " " + extra
        except Exception:
            pass

        mut = make_change_prompt_instructions(
            change_id="chg_prompt_reflect",
            target=target,
            from_text=from_text,
            to_text=to_text,
            rationale=rationale,
            source=source,
        )
        return Proposal(mutations=[mut], artifacts={"instructions": to_text}, rationale=rationale)


__all__ = ["ReflectiveInstructionProposer"]
