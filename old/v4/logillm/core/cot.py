"""
ChainOfThought: A clear, minimal wrapper that adds a reasoning field.

Plain-English description:
- Wrap a base signature and add an extra `reasoning: str` output.
- Encourage step-by-step thinking by default via a short instruction.
- Behaves like Predict: callable with inputs, returns a Prediction.

Design:
- Keeps observability in the provider layer.
- Composable: just another small building block that uses signatures.
"""

from __future__ import annotations

from typing import Any, Union

from .predict import Predict
from .signatures import DynamicSignature, Signature, create_signature, signature_to_string


def _augment_with_reasoning(
    sig: Union[Signature, DynamicSignature, type[Signature]],
) -> DynamicSignature:
    """Return a DynamicSignature with a `reasoning: str` output added if missing."""
    if isinstance(sig, str):  # Not used here, but keep for consistency
        base = create_signature(sig)
    elif isinstance(sig, type):
        # Convert class to string then to dynamic
        s = signature_to_string(sig())
        base = create_signature(s)
    else:
        if isinstance(sig, DynamicSignature):
            base = sig
        else:
            base = create_signature(signature_to_string(sig))

    # Add reasoning if not present
    outputs = base.get_output_fields()
    if "reasoning" not in outputs:
        base.add_output_field("reasoning", str, description="Step-by-step reasoning")
    return base


class ChainOfThought:
    """
    ChainOfThought(signature, provider=None)

    A minimal reasoning wrapper that augments a signature with a
    `reasoning: str` output and a helpful default instruction.
    """

    def __init__(
        self,
        signature: str | type[Signature] | Signature | DynamicSignature,
        *,
        provider: Any = None,
        instruction: str | None = None,
    ) -> None:
        base = _augment_with_reasoning(
            signature if not isinstance(signature, str) else create_signature(signature)
        )
        if instruction is None:
            instruction = "Think step by step. Explain the reasoning before giving the answer."
        self._predict = Predict(base, provider=provider).with_instructions(instruction)

    async def __call__(self, /, **inputs: Any) -> Any:
        return await self._predict(**inputs)
