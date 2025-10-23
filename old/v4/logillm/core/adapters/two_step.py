"""
LogiLLM v3 Two-Step Adapter

Two-phase adapter inspired by dspy's TwoStepAdapter:
  1) Let the main model produce a freeform, high-quality response.
  2) Use a smaller/secondary model to extract structured fields from the freeform text.

This improves robustness for reasoning models that struggle with structured output.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field, create_model

from ..signatures.base import DynamicSignature, Signature
from ..types import AdapterFormat, Prediction
from .base import BaseAdapter
from .chat import ChatAdapter


class TwoStepAdapter(BaseAdapter):
    """
    Two-step adapter that separates reasoning from extraction.

    Usage:
        adapter = TwoStepAdapter(signature, extraction_model=my_small_model)
        agent = adapter.create_agent(main_model)
        pred = adapter.run_with_agent(agent, inputs)
    """

    def __init__(
        self,
        signature: Signature,
        extraction_model: Any,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
    ) -> None:
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.TEXT,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.extraction_model = extraction_model

    # ------------------------------------------------------------------
    # Step 1 formatting (freeform)
    # ------------------------------------------------------------------
    def format_system_prompt(self, **context: Any) -> str:
        if self.system_prompt_template:
            return self.system_prompt_template.format(**context)

        parts: list[str] = []
        if self.signature.instructions:
            parts.append(self.signature.instructions)
        else:
            parts.append(
                "You are a thoughtful assistant. Provide a complete, well-structured answer."
            )

        parts.append(
            "\nFocus on correctness and clarity. Ignore any strict schema; answer naturally."
        )
        return "".join(parts)

    def format_user_prompt(self, inputs: dict[str, Any], **context: Any) -> str:
        parts: list[str] = []
        input_fields = self.signature.get_input_fields()

        if len(input_fields) == 1 and inputs:
            _, value = next(iter(inputs.items()))
            parts.append(str(value))
        else:
            parts.append("Based on the following information, produce a detailed answer:")
            for fname, finfo in input_fields.items():
                if fname in inputs:
                    desc = finfo.get("description", fname)
                    parts.append(f"- {desc}: {inputs[fname]}")

        for k, v in context.items():
            if k not in inputs:
                parts.append(f"{k}: {v}")

        return "\n".join(parts)

    def create_result_model(self) -> type[BaseModel]:
        # Stage 1: capture freeform text
        return create_model(
            f"{self.signature.__class__.__name__}Stage1Result",
            text=(str, Field(description="Freeform response text")),
        )

    # ------------------------------------------------------------------
    # Parsing: Step 2 extraction using a ChatAdapter
    # ------------------------------------------------------------------
    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        t0 = perf_counter()

        # Extract stage-1 text
        if isinstance(result, BaseModel):
            stage1_text = str(result.model_dump().get("text", "")).strip()
        elif isinstance(result, dict):
            stage1_text = str(
                result.get("text") or result.get("response") or result.get("result") or ""
            ).strip()
        else:
            stage1_text = str(result).strip()

        # Build an extractor signature with text input + original outputs
        extractor_sig = self._make_extractor_signature()

        # Use ChatAdapter with structured_output to extract fields
        extractor_adapter = ChatAdapter(
            signature=extractor_sig,
            conversation_style="expert",
            structured_output=True,
            should_validate_outputs=True,
        )

        try:
            agent = extractor_adapter.create_agent(model=self.extraction_model)
            extraction_pred = extractor_adapter.run_with_agent(agent, {"text": stage1_text})
            outputs = extraction_pred.outputs

            # Final validation against original signature
            if self.should_validate_outputs:
                outputs = self.signature.validate_outputs(coerce=True, **outputs)

            t1 = perf_counter()
            return Prediction(
                outputs=outputs,
                success=True,
                agent_result=extraction_pred.agent_result,
                metadata={
                    "adapter_type": "two_step",
                    "adapter_format": self.adapter_format.value,
                    "validated": self.should_validate_outputs,
                    "stage1_text_preview": stage1_text[:200],
                    "extraction_parse_time_ms": int((t1 - t0) * 1000),
                },
            )
        except Exception as e:
            return Prediction(
                success=False,
                error=f"Two-step extraction failed: {e}",
                metadata={
                    "adapter_type": "two_step",
                    "adapter_format": self.adapter_format.value,
                    "stage1_text_preview": stage1_text[:200],
                },
            )

    def _make_extractor_signature(self) -> Signature:
        # Dynamic signature: text input + original outputs
        sig = DynamicSignature(
            instructions=(
                "Extract the required fields verbatim from the provided text. "
                "Return only the extracted content for each field."
            )
        )
        sig.add_input_field("text", str, description="Raw text to extract from", required=True)

        for name, info in self.signature.get_output_fields().items():
            python_type = info.get("type", str)
            desc = info.get("description") or name
            required = info.get("required", True)
            default = info.get("default")
            sig.add_output_field(
                name, python_type, description=desc, required=required, default=default
            )

        return sig

    # Two-step uses synchronous extraction; streaming not supported here
    def supports_streaming(self) -> bool:
        return False


__all__ = ["TwoStepAdapter"]
