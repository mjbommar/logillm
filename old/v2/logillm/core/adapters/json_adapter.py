"""JSON adapter for structured outputs (zero-dependency).

Formats prompts that request JSON and parses JSON-looking responses back
into Python dicts. When possible, emits provider structured-output hints
via ``provider_kwargs`` using a JSON Schema derived from the signature.
"""

import json
from typing import Any, Optional

from ..types import AdapterFormat
from ..signatures.fields import get_field_desc
from .base import BaseAdapter, ParseError
from .utils import extract_json_object, repair_json_simple, ensure_all_output_fields


class JSONAdapter(BaseAdapter):
    """
    Adapter for JSON structured output.

    Formats prompts requesting JSON output and parses
    JSON responses.
    """

    def __init__(self, use_structured_output: bool = True):
        self.use_structured_output = use_structured_output
        # Set format type
        self.format_type = AdapterFormat.JSON

    def format_prompt(
        self, signature, inputs: dict[str, Any], demos: Optional[list[dict[str, Any]]] = None
    ) -> str:
        """Format prompt requesting JSON output."""
        lines = []

        # Instructions
        if hasattr(signature, "instructions") and signature.instructions:
            lines.append(f"Task: {signature.instructions}")
            lines.append("")

        lines.append("You will receive inputs and must provide outputs in JSON format.")
        lines.append("")

        # Field descriptions
        if hasattr(signature, "input_fields"):
            lines.append("Input fields:")
            for name, field in signature.input_fields.items():
                desc = get_field_desc(field) or f"The {name}"
                lines.append(f"- {name}: {desc}")
            lines.append("")

        if hasattr(signature, "output_fields"):
            lines.append("Output fields to provide in JSON:")
            for name, field in signature.output_fields.items():
                desc = get_field_desc(field) or f"The {name}"
                
                # Determine JSON type from python_type
                python_type = getattr(field, "python_type", None) or getattr(field, "annotation", None)
                field_type = "string"  # default
                
                if python_type:
                    from typing import get_origin
                    origin = get_origin(python_type)
                    
                    if origin is list or python_type is list:
                        field_type = "array"
                    elif python_type is int:
                        field_type = "integer"
                    elif python_type is float:
                        field_type = "number"
                    elif python_type is bool:
                        field_type = "boolean"
                    elif python_type is dict or origin is dict:
                        field_type = "object"
                
                lines.append(f"- {name} ({field_type}): {desc}")
            lines.append("")

        # Demonstrations
        if demos:
            lines.append("Examples:")
            for i, demo in enumerate(demos, 1):
                lines.append(f"\nExample {i}:")
                lines.append("Input:")
                lines.append(json.dumps(demo.get("inputs", {}), indent=2))
                lines.append("Output:")
                lines.append(json.dumps(demo.get("outputs", {}), indent=2))
            lines.append("")

        # Current input
        lines.append("Now process this input:")
        lines.append(json.dumps(inputs, indent=2))
        lines.append("")
        lines.append("Provide your output as valid JSON:")

        return "\n".join(lines)

    def parse_response(self, signature, response: str) -> dict[str, Any]:
        """Parse JSON response."""
        # Try to extract JSON from the response
        response = response.strip()

        # Look for JSON block markers
        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            if end > start:
                response = response[start:end].strip()
        elif "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            if end > start:
                response = response[start:end].strip()

        # Try to extract and parse JSON using our utilities
        json_str = extract_json_object(response)
        parsed = None
        if json_str:
            try:
                parsed = json.loads(json_str)
                if not isinstance(parsed, dict):
                    raise ParseError("JSONAdapter", response, f"Expected dict, got {type(parsed)}")
            except json.JSONDecodeError:
                pass

        # Try to repair the JSON if parsing failed
        if parsed is None:
            repaired = repair_json_simple(response)
            if repaired:
                if isinstance(repaired, dict):
                    parsed = repaired
                else:
                    raise ParseError(
                        "JSONAdapter", response, f"Expected dict after repair, got {type(repaired)}"
                    )
            else:
                raise ParseError("JSONAdapter", response, "Could not parse or repair JSON")
        
        # Guarantee all output fields are present (best-effort). Final defaults
        # are enforced by signature validation in Module.__call__.
        parsed = ensure_all_output_fields(signature, parsed)
        
        return parsed

    def _signature_to_json_schema(self, signature) -> dict[str, Any]:
        """Convert a signature's output fields to a JSON Schema object."""
        properties = {}
        required: list[str] = []

        if not hasattr(signature, "output_fields"):
            return {"type": "object", "properties": {}}

        # Map Python types to JSON Schema types
        def json_type(py_t) -> dict:
            from typing import get_origin, get_args

            origin = get_origin(py_t)
            if origin is list or py_t is list:
                # List of items
                items_type = get_args(py_t)[0] if origin is list and get_args(py_t) else str
                return {"type": "array", "items": json_type(items_type)}
            if origin is dict or py_t is dict:
                # Generic object map
                return {"type": "object"}
            if py_t is str:
                return {"type": "string"}
            if py_t is int:
                return {"type": "integer"}
            if py_t is float:
                return {"type": "number"}
            if py_t is bool:
                return {"type": "boolean"}
            return {"type": "string"}

        for name, field in signature.output_fields.items():
            # Determine type
            py_t = getattr(field, "python_type", None) or getattr(field, "annotation", str)
            properties[name] = json_type(py_t)

            # Determine requiredness
            is_required = (
                getattr(field, "required", None)
                if hasattr(field, "required")
                else (field.is_required() if hasattr(field, "is_required") else True)
            )
            if is_required:
                required.append(name)

        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema

    def provider_kwargs(
        self,
        signature,
        inputs: dict[str, Any],
        demos: Optional[list[dict[str, Any]]] = None,
        provider: Any | None = None,
    ) -> dict[str, Any]:
        """Emit structured-output hints for providers that support it."""
        try:
            if provider and hasattr(provider, "supports_structured_output") and provider.supports_structured_output():
                schema = self._signature_to_json_schema(signature)
                return {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": (getattr(signature, "__name__", None) or "LogiLLMOutput"),
                            "schema": schema,
                        },
                    }
                }
        except Exception:
            # Best-effort only; fall back silently
            pass
        # Fallback: hint generic JSON output when possible
        return {"response_format": {"type": "json_object"}}
