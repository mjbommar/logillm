"""
LogiLLM v3 YAML Adapter

YAML-based adapter for semi-structured human-readable outputs.
Prompts the model to respond with a YAML mapping whose keys match the
signature output fields and parses back using PyYAML safe loading.
"""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel

from ...exceptions import DataValidationError
from ..signatures.base import Signature
from ..types import AdapterFormat, Prediction
from .base import StructuredAdapter


class YAMLAdapter(StructuredAdapter):
    """
    YAML adapter for structured yet readable outputs.

    - System prompt requests a YAML object (mapping) with one key per output field.
    - Parsing extracts code-fenced YAML or raw YAML text.
    - Strict mode enforces exact keys; lenient mode drops extras.
    """

    def __init__(
        self,
        signature: Signature,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
        yaml_format_strict: bool = True,
    ) -> None:
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.YAML,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.yaml_format_strict = yaml_format_strict

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------
    def format_system_prompt(self, **context: Any) -> str:
        if self.system_prompt_template:
            return self.system_prompt_template.format(**context)

        parts: list[str] = []

        if self.signature.instructions:
            parts.append(self.signature.instructions)
        else:
            parts.append("You are a helpful AI that outputs structured YAML.")

        parts.append("\nRespond ONLY with a YAML object (mapping) containing the following keys:")

        output_fields = self.signature.get_output_fields()
        for name, info in output_fields.items():
            desc = info.get("description", name)
            parts.append(f"\n- {name}: {desc}")

        if self.include_examples:
            example_lines: list[str] = ["```yaml"]
            for name in output_fields.keys() or ["result"]:
                example_lines.append(f"{name}: ...")
            example_lines.append("```")
            parts.append("\nExample YAML:\n" + "\n".join(example_lines))

        parts.append("\nRules:\n")
        parts.append("- Do not include any non-YAML text\n")
        if self.yaml_format_strict:
            parts.append("- Include exactly the requested keys; avoid additional keys\n")

        return "".join(parts)

    def format_user_prompt(self, inputs: dict[str, Any], **context: Any) -> str:
        parts: list[str] = []
        input_fields = self.signature.get_input_fields()

        if len(input_fields) == 1 and inputs:
            _, value = next(iter(inputs.items()))
            parts.append(str(value))
        else:
            for fname, finfo in input_fields.items():
                if fname in inputs:
                    desc = finfo.get("description", fname)
                    parts.append(f"{desc}: {inputs[fname]}")

        for k, v in context.items():
            if k not in inputs:
                parts.append(f"{k}: {v}")

        parts.append("\nPlease respond ONLY with the specified YAML object.")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        t0 = perf_counter()
        try:
            outputs: dict[str, Any]

            if isinstance(result, BaseModel):
                outputs = result.model_dump()
            elif isinstance(result, dict):
                outputs = result
            else:
                text = str(result).strip()
                outputs = self._parse_yaml_text(text)

            expected_keys = set(self.signature.get_output_fields().keys())
            received_keys = set(outputs.keys())
            unknown = list(received_keys - expected_keys)

            if self.should_validate_outputs:
                if self.yaml_format_strict and unknown:
                    raise DataValidationError(f"Unexpected keys in YAML output: {unknown}")
                if not self.yaml_format_strict and unknown:
                    outputs = {k: v for k, v in outputs.items() if k in expected_keys}

                # Validate via signature; allow scalar coercion
                outputs = self.signature.validate_outputs(**outputs)

                # Coerce nested Pydantic models if declared as such
                try:
                    specs = self.signature.get_output_fields()
                    for fname, spec in specs.items():
                        typ = spec.get("type")
                        if typ and isinstance(outputs.get(fname), dict):
                            from pydantic import BaseModel as _BM

                            if isinstance(typ, type) and issubclass(typ, _BM):
                                outputs[fname] = typ(**outputs[fname])
                except Exception:
                    pass

            t1 = perf_counter()
            return Prediction(
                outputs=outputs,
                success=True,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "yaml",
                    "adapter_format": self.adapter_format.value,
                    "validated": self.should_validate_outputs,
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )
        except Exception as e:
            return Prediction(
                success=False,
                error=f"Failed to parse YAML result: {e}",
                agent_result=agent_result,
                metadata={
                    "adapter_type": "yaml",
                    "adapter_format": self.adapter_format.value,
                    "parse_error": str(e),
                    "raw_result": (str(result)[:500] + "…") if result is not None else None,
                },
            )

    def _parse_yaml_text(self, text: str) -> dict[str, Any]:
        # Try to extract fenced YAML first
        fenced = re.search(r"```yaml\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)

        try:
            parsed = yaml.safe_load(text) or {}
            if isinstance(parsed, dict):
                return parsed
            # If it's a scalar and only one output, wrap
            outputs = self.signature.get_output_fields()
            if len(outputs) == 1:
                only = next(iter(outputs.keys()))
                return {only: parsed}
            return {"result": parsed}
        except Exception:
            # Attempt to salvage key: value pairs
            pairs: dict[str, Any] = {}
            for line in text.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if k:
                        pairs[k] = v
            return pairs

    def supports_streaming(self) -> bool:
        # YAML well-formedness under streaming is tricky; keep disabled
        return False


__all__ = ["YAMLAdapter"]
