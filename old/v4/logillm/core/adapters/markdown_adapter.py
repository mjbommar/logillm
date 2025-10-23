"""
LogiLLM v3 Markdown Adapter

Markdown-oriented adapter for human-readable, semi-structured outputs.
Produces Markdown sections keyed to output fields and parses them back
into structured Prediction objects with signature validation.
"""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from ...exceptions import DataValidationError
from ..signatures.base import Signature
from ..types import AdapterFormat, Prediction
from .base import StructuredAdapter


class MarkdownAdapter(StructuredAdapter):
    """
    Markdown adapter for semi-structured, human-friendly outputs.

    - System prompt requests Markdown with one section per output field.
    - Parsing extracts sections by header or key-value patterns.
    - Validates via signature; unknown keys ignored unless strict enabled.
    """

    def __init__(
        self,
        signature: Signature,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
        markdown_format_strict: bool = False,
    ) -> None:
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.MARKDOWN,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.markdown_format_strict = markdown_format_strict

    # ---------------------------------------------------------------------
    # Prompt formatting
    # ---------------------------------------------------------------------
    def format_system_prompt(self, **context: Any) -> str:
        if self.system_prompt_template:
            return self.system_prompt_template.format(**context)

        parts: list[str] = []

        # Base instruction
        if self.signature.instructions:
            parts.append(self.signature.instructions)
        else:
            parts.append("You are a helpful AI that produces clear Markdown output.")

        output_fields = self.signature.get_output_fields()
        parts.append("\nRespond in Markdown using the following structure:")

        if output_fields:
            parts.append("\n")
            for name, info in output_fields.items():
                title = self._display_name(name)
                desc = info.get("description", title)
                parts.append(f"### {title}\n[Your {desc.lower()}]\n\n")
        else:
            parts.append("\n### Result\n[Your response]\n\n")

        if (
            self.include_examples
            and hasattr(self.signature, "_examples")
            and self.signature._examples
        ):
            parts.append("Examples:\n")
            for i, ex in enumerate(self.signature._examples[:2], 1):
                parts.append(f"\nExample {i}:")
                if ex.get("input"):
                    parts.append("\nInputs:")
                    for k, v in ex["input"].items():
                        parts.append(f"- {k}: {v}")
                if ex.get("output"):
                    parts.append("\nOutput (Markdown snippet):\n")
                    for k, v in ex["output"].items():
                        title = self._display_name(k)
                        parts.append(f"### {title}\n{v}\n")

        parts.append("\nRules:\n")
        parts.append("- Use Markdown headings for each output field\n")
        parts.append("- Keep field names as section titles\n")
        if self.markdown_format_strict:
            parts.append("- Use exact field section titles; avoid extra sections\n")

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

        if not parts:
            parts.append("Please produce a Markdown-formatted response.")
        else:
            parts.append("\nPlease respond using the requested Markdown structure.")

        return "\n".join(parts)

    # ---------------------------------------------------------------------
    # Parsing
    # ---------------------------------------------------------------------
    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        t0 = perf_counter()
        try:
            outputs: dict[str, Any]
            text_content: str | None = None

            if isinstance(result, BaseModel):
                outputs = result.model_dump()
            elif isinstance(result, dict):
                outputs = result
            else:
                text_content = str(result)
                outputs = self._parse_markdown_text(text_content)

            # Strict unknown key handling
            expected_keys = set(self.signature.get_output_fields().keys())
            received_keys = set(outputs.keys())
            unknown = list(received_keys - expected_keys)

            if self.should_validate_outputs:
                if self.markdown_format_strict and unknown:
                    raise DataValidationError(f"Unexpected keys in Markdown output: {unknown}")
                if not self.markdown_format_strict and unknown:
                    outputs = {k: v for k, v in outputs.items() if k in expected_keys}

                outputs = self.signature.validate_outputs(**outputs)

            # In strict mode, also detect unknown sections present in the Markdown even if dropped
            if self.markdown_format_strict and text_content is not None:
                sections = self._extract_markdown_sections(text_content)
                titles_norm = {self._normalize_title(k) for k in sections.keys()}
                # Create set of acceptable normalized names (field variants)
                acceptable: set[str] = set()
                for fname in expected_keys:
                    acceptable.add(self._normalize_title(fname))
                    acceptable.add(self._normalize_title(self._display_name(fname)))
                    acceptable.add(self._normalize_title(fname.replace("_", " ")))
                extra_titles = sorted(t for t in titles_norm - acceptable if t)
                if extra_titles:
                    raise DataValidationError(
                        f"Unexpected section titles in Markdown: {extra_titles}"
                    )

            t1 = perf_counter()
            return Prediction(
                outputs=outputs,
                success=True,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "markdown",
                    "adapter_format": self.adapter_format.value,
                    "validated": self.should_validate_outputs,
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )
        except Exception as e:
            return Prediction(
                success=False,
                error=f"Failed to parse Markdown result: {e}",
                agent_result=agent_result,
                metadata={
                    "adapter_type": "markdown",
                    "adapter_format": self.adapter_format.value,
                    "parse_error": str(e),
                    "raw_result": (str(result)[:500] + "…") if result is not None else None,
                },
            )

    def _parse_markdown_text(self, text: str) -> dict[str, Any]:
        output_fields = self.signature.get_output_fields()
        if not output_fields:
            return {"result": text.strip()}

        # First try header-based sections
        sections = self._extract_markdown_sections(text)
        outputs: dict[str, Any] = {}

        if sections:
            # Map sections to fields by normalized name
            for fname in output_fields.keys():
                disp = self._display_name(fname)
                norm_keys = {self._normalize_title(k): v for k, v in sections.items()}
                for candidate in [disp, fname, fname.replace("_", " ")]:
                    norm = self._normalize_title(candidate)
                    if norm in norm_keys and norm_keys[norm].strip():
                        outputs[fname] = norm_keys[norm].strip()
                        break

        # Fallback: key: value patterns anywhere
        if not outputs:
            kv = self._extract_key_value_pairs(text)
            for fname in output_fields.keys():
                if fname in kv and kv[fname].strip():
                    outputs[fname] = kv[fname].strip()

        # Single-output fallback: whole text
        if not outputs and len(output_fields) == 1:
            only = next(iter(output_fields.keys()))
            outputs[only] = text.strip()

        return outputs

    def _extract_markdown_sections(self, text: str) -> dict[str, str]:
        # Capture headings and content until next heading
        pattern = re.compile(r"^\s*(#{1,6})\s*(.+?)\s*$", re.MULTILINE)
        sections: dict[str, str] = {}
        matches = list(pattern.finditer(text))
        if not matches:
            return {}

        for idx, m in enumerate(matches):
            title = m.group(2).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            content = text[start:end].strip()
            sections[title] = content
        return sections

    def _extract_key_value_pairs(self, text: str) -> dict[str, str]:
        result: dict[str, str] = {}
        # Patterns: "Field Name: value" or "field_name: value"
        for line in text.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                k = key.strip()
                v = val.strip()
                if k:
                    # Normalize key to field_name
                    norm = self._normalize_title(k).replace(" ", "_")
                    result[norm] = v
        return result

    def _display_name(self, field_name: str) -> str:
        # Convert snake_case to Title Case
        return field_name.replace("_", " ").strip().title()

    def _normalize_title(self, s: str) -> str:
        return re.sub(r"\s+", " ", s.replace("_", " ").strip().lower())

    # ---------------------------------------------------------------------
    # Streaming
    # ---------------------------------------------------------------------
    def supports_streaming(self) -> bool:  # Markdown can be reasonably partial-parsed
        return True

    def parse_streaming_result(
        self, partial_content: str, is_complete: bool = False
    ) -> Prediction | None:
        if not partial_content.strip():
            return None
        try:
            outputs = self._parse_markdown_text(partial_content)
            # Only validate on completion to avoid required-field failures
            if is_complete and self.should_validate_outputs and outputs:
                outputs = self.signature.validate_outputs(**outputs)
            return Prediction(
                outputs=outputs,
                success=True,
                metadata={
                    "adapter_type": "markdown",
                    "adapter_format": self.adapter_format.value,
                    "is_streaming": True,
                    "is_partial": not is_complete,
                    "is_complete": is_complete,
                },
            )
        except Exception:
            return None


__all__ = ["MarkdownAdapter"]
