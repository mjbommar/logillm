"""
LogiLLM v3 XML Adapter

XML-based adapter for structured outputs. Prompts the model to wrap each
output field in an XML tag and parses back into validated outputs.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from ...exceptions import DataValidationError
from ..signatures.base import Signature
from ..types import AdapterFormat, Prediction
from .base import StructuredAdapter


class XMLAdapter(StructuredAdapter):
    """
    XML adapter for structured data exchange.

    - System prompt requests XML with one tag per output field.
    - Parsing uses ElementTree with fallbacks to regex extraction.
    - Strict mode enforces exact fields; lenient mode ignores extras.
    """

    def __init__(
        self,
        signature: Signature,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
        xml_format_strict: bool = True,
        root_tag: str = "response",
    ) -> None:
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.XML,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.xml_format_strict = xml_format_strict
        self.root_tag = root_tag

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
            parts.append("You are a helpful AI that outputs structured XML.")

        parts.append(
            "\nRespond ONLY with XML that includes the following tags inside a single root element."
        )
        parts.append(f"\nRoot element: <{self.root_tag}>…</{self.root_tag}>")

        output_fields = self.signature.get_output_fields()
        if output_fields:
            parts.append("\nRequired child elements:")
            for name, info in output_fields.items():
                desc = info.get("description", name)
                parts.append(f"\n- <{name}>: {desc}")
        else:
            parts.append("\nRequired child elements: <result>")

        if (
            self.include_examples
            and hasattr(self.signature, "_examples")
            and self.signature._examples
        ):
            parts.append("\n\nExample structure:\n")
            parts.append(f"```xml\n<{self.root_tag}>\n")
            if output_fields:
                for name in output_fields.keys():
                    parts.append(f"  <{name}>…</{name}>\n")
            else:
                parts.append("  <result>…</result>\n")
            parts.append(f"</{self.root_tag}>\n```")

        parts.append("\nRules:\n")
        parts.append("- Do not include any non-XML text\n")
        if self.xml_format_strict:
            parts.append("- Include exactly the requested child elements; avoid additional tags\n")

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

        parts.append("\nPlease respond ONLY with the specified XML format.")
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
                xml_text = str(result).strip()
                outputs = self._extract_fields_from_xml(xml_text)

            expected_keys = set(self.signature.get_output_fields().keys())
            received_keys = set(outputs.keys())
            unknown = list(received_keys - expected_keys)

            if self.should_validate_outputs:
                if self.xml_format_strict and unknown:
                    raise DataValidationError(f"Unexpected tags in XML output: {unknown}")
                if not self.xml_format_strict and unknown:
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

            # Additional strictness: detect unexpected direct child tags of the root
            if self.xml_format_strict and isinstance(result, str):
                try:
                    root = ET.fromstring(result)
                except Exception:
                    try:
                        wrapped = f"<{self.root_tag}>\n{result}\n</{self.root_tag}>"
                        root = ET.fromstring(wrapped)
                    except Exception:
                        root = None
                if root is not None:
                    child_tags = {child.tag for child in list(root)}
                    # If the actual root is not the configured root, treat its direct children
                    # as the fields; otherwise use real root's direct children
                    allowed = set(expected_keys)
                    extras = sorted(t for t in (child_tags - allowed) if t != self.root_tag)
                    if extras:
                        raise DataValidationError(f"Unexpected XML tags present: {extras}")

            t1 = perf_counter()
            return Prediction(
                outputs=outputs,
                success=True,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "xml",
                    "adapter_format": self.adapter_format.value,
                    "validated": self.should_validate_outputs,
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )
        except Exception as e:
            return Prediction(
                success=False,
                error=f"Failed to parse XML result: {e}",
                agent_result=agent_result,
                metadata={
                    "adapter_type": "xml",
                    "adapter_format": self.adapter_format.value,
                    "parse_error": str(e),
                    "raw_result": (str(result)[:500] + "…") if result is not None else None,
                },
            )

    def _extract_fields_from_xml(self, xml_text: str) -> dict[str, Any]:
        output_fields = self.signature.get_output_fields()
        if not output_fields:
            # Return whole content
            return {"result": xml_text}

        # Try to parse as-is
        parsed_root: ET.Element | None = None
        try:
            parsed_root = ET.fromstring(xml_text)
        except Exception:
            # If missing root wrapper, wrap with configured root and try again
            try:
                wrapped = f"<{self.root_tag}>\n{xml_text}\n</{self.root_tag}>"
                parsed_root = ET.fromstring(wrapped)
            except Exception:
                parsed_root = None

        if parsed_root is not None:
            # Collect text content for expected fields anywhere in the tree
            outputs_tree: dict[str, Any] = {}
            for fname in output_fields.keys():
                elem = parsed_root.find(f".//{fname}")
                if elem is not None:
                    text = (elem.text or "").strip()
                    outputs_tree[fname] = text
            if outputs_tree:
                return outputs_tree

        # Fallback: regex extraction for <field>…</field>
        outputs_map: dict[str, Any] = {}
        for fname in output_fields.keys():
            pattern = rf"<{re.escape(fname)}\b[^>]*>(.*?)</{re.escape(fname)}>"
            m = re.search(pattern, xml_text, re.DOTALL | re.IGNORECASE)
            if m:
                outputs_map[fname] = m.group(1).strip()

        return outputs_map

    # XML streaming is not enabled by default (strictness and well-formedness)
    def supports_streaming(self) -> bool:
        return False


__all__ = ["XMLAdapter"]
