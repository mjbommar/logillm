"""
ProgramOfThought: Two-stage reasoning that drafts a plan, then executes it.

DX goals:
- Minimal, ergonomic class that composes existing Predict/CoT building blocks.
- Stage 1: produce plan steps from inputs.
- Stage 2: use Chain-of-Thought guided by the plan to produce final outputs.
"""

from __future__ import annotations

from typing import Any

from .cot import ChainOfThought
from .predict import Predict
from .signatures import DynamicSignature, Signature, create_signature, signature_to_string
from .signatures.base import Signature as SignatureBase


def _ensure_dynamic(
    sig_like: str | DynamicSignature | Signature | type[Signature],
) -> DynamicSignature:
    if isinstance(sig_like, DynamicSignature):
        return sig_like
    if isinstance(sig_like, str):
        return create_signature(sig_like)
    if isinstance(sig_like, type) and issubclass(sig_like, SignatureBase):
        return create_signature(signature_to_string(sig_like()))
    if isinstance(sig_like, SignatureBase):
        return create_signature(signature_to_string(sig_like))
    return create_signature("input: str -> output: str")


class ProgramOfThought:
    """
    ProgramOfThought(signature, provider=None)

    Drafts a small multi-step plan from inputs, then follows it with CoT
    to produce the signature outputs.
    """

    def __init__(
        self,
        signature: str | DynamicSignature | Signature | type[Signature],
        *,
        provider: Any = None,
    ) -> None:
        base = _ensure_dynamic(signature)
        # Stage 1: plan signature adds a list of steps
        plan_sig = _ensure_dynamic(base)
        plan_sig.add_output_field(
            "plan_steps", list[str], description="Step-by-step plan to solve the task"
        )
        plan_instr = [plan_sig.instructions or ""]
        plan_instr.append("Draft a concise, actionable plan (3-6 steps) to solve the task.")
        plan_sig.instructions = "\n".join(s for s in plan_instr if s)
        self._planner = Predict(plan_sig, provider=provider)

        # Stage 2: extraction uses base signature with CoT, guided by plan
        guided = _ensure_dynamic(base)
        guided.add_input_field(
            "plan_steps", list[str], description="Plan steps to follow", required=False, default=[]
        )
        self._extract = ChainOfThought(guided, provider=provider)

    async def __call__(self, /, **inputs: Any) -> Any:
        # Produce plan
        plan_pred = await self._planner(**inputs)
        steps = plan_pred.get_output("plan_steps", []) or []
        # Follow plan with CoT
        final = await self._extract(**inputs, plan_steps=steps)
        # Attach plan to metadata
        final.metadata = final.metadata or {}
        final.metadata["plan_steps"] = list(steps)
        return final


__all__ = ["ProgramOfThought"]
