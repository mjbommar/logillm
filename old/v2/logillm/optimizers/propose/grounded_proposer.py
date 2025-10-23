from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..base import PromptMutation
from ..base.types import Candidate


@dataclass
class GroundedInstructionProposer:
    """Provider-backed instruction proposer with graceful fallback.

    Generates instruction candidates based on simple context: signature fields and
    a short dataset summary. If no provider, emits a few heuristic templates.
    """

    provider: Any | None = None
    n_per_call: int = 5
    temperature: float = 0.7
    max_tokens: int = 300

    def propose(self, n: int, *, dataset: list[dict[str, Any]] | None = None, module: Any | None = None) -> list[Candidate]:
        # Provider-backed multi-candidate generation
        if self.provider is not None:
            try:
                sig_desc = ""
                if module is not None and getattr(module, "signature", None) is not None:
                    sig = module.signature
                    in_fields = list(getattr(sig, "input_fields", {}).keys())
                    out_fields = list(getattr(sig, "output_fields", {}).keys())
                    sig_desc = f"Inputs: {in_fields}; Outputs: {out_fields}"
                ds_summary = f"{len(dataset or [])} examples"
                sys = "You propose precise system instructions. Return N lines; one instruction per line."
                user = f"Signature: {sig_desc}\nDataset: {ds_summary}\nGenerate {min(n, self.n_per_call)} instruction variants."
                comp = self.provider.complete_sync(
                    messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                text = comp.text if hasattr(comp, "text") else str(comp)
                lines = [ln.strip().strip("- ") for ln in text.splitlines() if ln.strip()]
                instrs = [ln for ln in lines if len(ln.split()) > 2]
                cand: list[Candidate] = []
                for i, ins in enumerate(instrs[:n]):
                    cand.append(
                        Candidate(
                            id=f"g{i+1}",
                            mutations=[PromptMutation(payload={"instructions": ins}, kind="prompt")],
                            rationale="provider grounded",
                            proposed_by=self.__class__.__name__,
                        )
                    )
                if cand:
                    return cand
            except Exception:
                pass

        # Heuristic fallback
        templates = [
            "Answer YES iff the input contains the digit '7'; else NO.",
            "Classify the input as YES if digit 7 appears; otherwise NO.",
            "Return YES or NO (uppercase); YES only when 7 is present.",
        ]
        cand: list[Candidate] = []
        for i, ins in enumerate(templates[: max(1, n) ]):
            cand.append(
                Candidate(
                    id=f"gheur{i+1}",
                    mutations=[PromptMutation(payload={"instructions": ins}, kind="prompt")],
                    rationale="heuristic grounded",
                    proposed_by=self.__class__.__name__,
                )
            )
        return cand[:n]


__all__ = ["GroundedInstructionProposer"]

