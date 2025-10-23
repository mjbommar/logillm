"""
LogiLLM v3 JSON Adapter

JSON-based adapter for structured output generation. Provides clean JSON formatting
with field descriptions, examples, and validation. Ideal for API-like interactions
and data extraction tasks.
"""

from __future__ import annotations

import json
import re
from time import perf_counter
from typing import Any
from typing import Union as TypingUnion

from pydantic import BaseModel, ValidationError

from ...exceptions import DataValidationError
from ..signatures.base import Signature
from ..signatures.fields import analyze_type_annotation
from ..types import AdapterFormat, Prediction
from .base import StructuredAdapter
from .types.handlers import (
    coerce_typed_output,
    get_field_adapter_type,
    type_instruction_snippets,
)


class JSONAdapter(StructuredAdapter):
    """
    JSON adapter for structured output generation.

    Generates system prompts that request JSON output with specific schemas,
    includes field descriptions and examples, and parses JSON responses back
    into LogiLLM Prediction objects.

    Example usage:
        ```python
        class SummarizeSignature(Signature):
            text: str = Input(description="Text to summarize")
            summary: str = Output(description="Generated summary")
            confidence: float = Output(description="Confidence score 0-1")

        adapter = JSONAdapter(SummarizeSignature())
        prediction = adapter.run_with_agent(agent, {"text": "Long text..."})
        ```
    """

    def __init__(
        self,
        signature: Signature,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
        json_format_strict: bool = True,
        include_field_descriptions: bool = True,
        *,
        coerce_outputs: bool = False,
    ):
        """
        Initialize JSON adapter.

        Args:
            signature: LogiLLM signature to adapt
            system_prompt_template: Custom system prompt template
            include_examples: Whether to include examples in prompts
            should_validate_outputs: Whether to validate outputs
            json_format_strict: Whether to enforce strict JSON formatting
            include_field_descriptions: Whether to include field descriptions in schema
        """
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.JSON,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.json_format_strict = json_format_strict
        self.include_field_descriptions = include_field_descriptions
        # Opt-in scalar coercion for outputs (default is strict)
        self.coerce_outputs = coerce_outputs

    def format_system_prompt(self, **context: Any) -> str:
        """
        Format the system prompt for JSON output.

        Args:
            **context: Additional context variables

        Returns:
            Formatted system prompt with JSON schema and instructions
        """
        if self.system_prompt_template:
            return self.system_prompt_template.format(**context)

        parts = []

        # Basic instructions
        if self.signature.instructions:
            parts.append(self.signature.instructions)
        else:
            parts.append("You are a helpful AI assistant that provides structured responses.")

        # JSON format requirements
        parts.append("\nYou must respond with valid JSON in the following format:")

        # Generate JSON schema (real JSON Schema)
        schema = self.get_json_schema()
        parts.append(f"\n```json\n{json.dumps(schema, indent=2)}\n```")

        # Field descriptions
        if self.include_field_descriptions:
            output_fields = self.signature.get_output_fields()
            if output_fields:
                parts.append("\nField descriptions:")
                for field_name, field_info in output_fields.items():
                    desc = field_info.get("description", f"Output field: {field_name}")
                    # Avoid degenerate 1-2 char descriptions that can bias the model (e.g., 'a')
                    if not desc or len(str(desc).strip()) < 3:
                        desc = f"Value for '{field_name}'"
                    parts.append(f"- {field_name}: {desc}")
                    # Type-aware guidance
                    atype = get_field_adapter_type(field_info, field_name)
                    if atype:
                        for snippet in type_instruction_snippets(atype):
                            parts.append(f"  • {snippet}")
                # Generic guidance for list-like responses in string fields
                parts.append(
                    "\nIf the instructions ask for multiple items but the field type is a string, "
                    "return all items in that string, separated by commas."
                )

        # Examples
        if self.include_examples:
            examples_text = self._format_examples()
            if examples_text:
                parts.append(f"\n{examples_text}")

        # Format requirements
        parts.append("\nImportant:")
        parts.append("- Respond ONLY with valid JSON")
        parts.append("- Do not include any text before or after the JSON")
        parts.append("- Ensure all required fields are included")
        if self.json_format_strict:
            parts.append("- Use exact field names as specified")
            parts.append("- Follow the data types exactly")
        parts.append(
            "- If inputs are empty or unspecified, still complete the task as per the instructions; do not ask for more details."
        )

        return "".join(parts)

    def format_user_prompt(self, inputs: dict[str, Any], **context: Any) -> str:
        """
        Format the user prompt with input values.

        Args:
            inputs: Input field values
            **context: Additional context variables

        Returns:
            Formatted user prompt
        """
        parts = []

        # Add input values; if missing/empty, provide a neutral directive that
        # nudges the model to follow system instructions without asking for more info.
        input_fields = self.signature.get_input_fields()

        # Detect if we effectively have no meaningful user input
        def _is_empty(v: Any) -> bool:
            return v is None or (isinstance(v, str) and not v.strip())

        if not inputs or all(_is_empty(v) for v in inputs.values()):
            # Reinforce by restating instructions as the task when present
            instr = getattr(self.signature, "instructions", None)
            if instr and isinstance(instr, str) and instr.strip():
                parts.append(instr.strip())
            else:
                parts.append("Follow the above instructions and produce the required output now.")
        elif len(input_fields) == 1:
            # Single input - just use the value directly
            field_name, field_value = next(iter(inputs.items()))
            parts.append(str(field_value))
        else:
            # Multiple inputs - format as structured data
            for field_name, field_info in input_fields.items():
                if field_name in inputs:
                    value = inputs[field_name]
                    desc = field_info.get("description", field_name)
                    parts.append(f"{desc}: {value}")

        # Add context if provided
        for key, value in context.items():
            if key not in inputs:  # Don't duplicate input fields
                parts.append(f"{key}: {value}")

        prompt = "\n".join(parts) if parts else "Please process this request."

        # Add reminder about JSON format
        prompt += "\n\nPlease respond with the requested JSON format."

        return prompt

    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        """
        Parse the agent result into a LogiLLM Prediction.

        Args:
            result: Structured result from pydantic-ai (should be the result model instance)
            agent_result: Raw agent result object

        Returns:
            LogiLLM Prediction object
        """
        t0 = perf_counter()
        try:
            # If result is already a model instance, extract the fields
            if isinstance(result, BaseModel):
                outputs = result.model_dump()
            elif isinstance(result, dict):
                outputs = result
            else:
                # Try to parse as JSON if it's a string; be robust to extra text
                if isinstance(result, str):
                    raw_text = result.strip()
                    try:
                        # Fast path: direct JSON
                        outputs = json.loads(raw_text)
                    except json.JSONDecodeError:
                        # Try code-fence extraction and embedded JSON
                        parsed = self._try_parse_complete_json(raw_text)
                        if parsed is not None:
                            outputs = parsed
                        else:
                            # Try extracting nested objects for declared output fields
                            nested = self._extract_nested_objects_for_fields(raw_text)
                            if nested:
                                outputs = nested
                            else:
                                # As a last resort, attempt partial field extraction
                                partial = self._extract_partial_json(raw_text)
                                if partial:
                                    outputs = partial
                                else:
                                    outputs = {"result": raw_text}
                else:
                    outputs = {"result": str(result)}

            # Normalize: if a single expected field of object/model type is present
            # but the parsed output is a bare object, wrap it under that field name.
            try:
                expected_fields = self.signature.get_output_fields()
                if isinstance(outputs, dict) and len(expected_fields) == 1:
                    only_field = next(iter(expected_fields.keys()))
                    if only_field not in outputs:
                        expected_type = expected_fields[only_field].get("type")
                        from pydantic import BaseModel as _BM

                        is_model = isinstance(expected_type, type) and issubclass(
                            expected_type, _BM
                        )
                        if is_model or expected_type is dict:
                            outputs = {only_field: outputs}
            except Exception:
                pass

            # Enforce unknown key handling first when strict
            expected_keys_set = set(self.signature.get_output_fields().keys())
            received_keys = set(outputs.keys()) if isinstance(outputs, dict) else set()
            unknown_keys = list(received_keys - expected_keys_set)

            if self.should_validate_outputs:
                if self.json_format_strict and unknown_keys:
                    raise DataValidationError(f"Unexpected keys in JSON output: {unknown_keys}")
                # If not strict, drop unknown keys
                if not self.json_format_strict and unknown_keys:
                    outputs = {k: v for k, v in outputs.items() if k in expected_keys_set}

                # Pre-coercion: instantiate nested Pydantic models where expected
                try:
                    output_specs = self.signature.get_output_fields()
                    for fname, spec in output_specs.items():
                        expected_type = spec.get("type")
                        if not expected_type:
                            continue
                        # Coerce dict -> Pydantic model if declared
                        from pydantic import BaseModel as _BM

                        if isinstance(expected_type, type) and issubclass(expected_type, _BM):
                            val = outputs.get(fname)
                            if isinstance(val, dict):
                                try:
                                    outputs[fname] = expected_type(**val)
                                except Exception:
                                    # leave as dict; validation will surface error details if needed
                                    pass
                            elif isinstance(val, str):
                                # Type-aware coercion for known types (e.g., code)
                                atype_m = get_field_adapter_type(spec, fname)
                                if atype_m is not None:
                                    try:
                                        outputs[fname] = coerce_typed_output(atype_m, val)
                                        continue
                                    except Exception:
                                        pass
                                # If a string slipped through for a model-typed field, attempt lenient JSON parse
                                parsed_obj = self._attempt_parse_object_from_string(val)
                                if isinstance(parsed_obj, dict):
                                    try:
                                        outputs[fname] = expected_type(**parsed_obj)
                                    except Exception:
                                        pass
                                else:
                                    # Best-effort heuristic extraction for common person-like fields
                                    coerced = self._heuristic_coerce_string_to_model(
                                        val, expected_type
                                    )
                                    if coerced is not None:
                                        outputs[fname] = coerced
                        else:
                            # Handle list-of-model coercion and type-aware coercion (citations, history, document, code)
                            atype = get_field_adapter_type(spec, fname)
                            if atype is not None:
                                try:
                                    outputs[fname] = coerce_typed_output(atype, outputs.get(fname))
                                except Exception:
                                    pass
                except Exception:
                    pass

                # Validate outputs against signature; optionally coerce scalar types
                outputs = self.signature.validate_outputs(**outputs, coerce=self.coerce_outputs)

            # Create prediction
            t1 = perf_counter()
            prediction = Prediction(
                outputs=outputs,
                success=True,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "json",
                    "adapter_name": self.__class__.__name__,
                    "adapter_format": self.adapter_format.value,
                    "validated": self.should_validate_outputs,
                    "schema_field_count": len(self.signature.get_output_fields()),
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )

            return prediction

        except (json.JSONDecodeError, ValidationError, DataValidationError) as e:
            # Handle parsing/validation errors
            error_msg = f"Failed to parse JSON result: {e}"
            # Provide basic diagnostics on keys
            expected_keys = list(self.signature.get_output_fields().keys())
            got_keys = []
            try:
                if isinstance(result, BaseModel):
                    got_keys = list(result.model_dump().keys())
                elif isinstance(result, dict):
                    got_keys = list(result.keys())
                elif isinstance(result, str):
                    parsed = json.loads(result)
                    if isinstance(parsed, dict):
                        got_keys = list(parsed.keys())
            except Exception:
                got_keys = []
            t1 = perf_counter()
            return Prediction(
                success=False,
                error=error_msg,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "json",
                    "adapter_name": self.__class__.__name__,
                    "parse_error": str(e),
                    "expected_keys": expected_keys,
                    "received_keys": got_keys,
                    "raw_result": (str(result)[:500] + "…") if result is not None else None,
                    "adapter_format": self.adapter_format.value,
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )
        except Exception as e:
            # Handle unexpected errors
            error_msg = f"Unexpected error parsing result: {e}"
            return Prediction(
                success=False,
                error=error_msg,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "json",
                    "adapter_name": self.__class__.__name__,
                    "unexpected_error": str(e),
                    "raw_result": str(result),
                    "adapter_format": self.adapter_format.value,
                },
            )

    # Legacy helper removed; use get_json_schema() instead for real JSON Schema

    def _format_examples(self) -> str:
        """
        Format examples for inclusion in the system prompt.

        Returns:
            Formatted examples string or empty string if no examples
        """
        if not hasattr(self.signature, "_examples") or not self.signature._examples:
            return ""

        parts = ["\nExamples:"]

        for i, example in enumerate(self.signature._examples[:3], 1):  # Limit to 3 examples
            # Format input
            input_data = example.get("input", {})
            output_data = example.get("output", {})

            if input_data:
                parts.append(f"\nExample {i} Input:")
                for key, value in input_data.items():
                    parts.append(f"  {key}: {value}")

            if output_data:
                parts.append(f"Example {i} Output:")
                parts.append(f"```json\n{json.dumps(output_data, indent=2)}\n```")

        return "".join(parts)

    def get_json_schema(self) -> dict[str, Any]:
        """
        Get the JSON schema for this adapter's output format.

        Returns:
            JSON schema dictionary
        """
        output_fields = self.signature.get_output_fields()
        properties = {}
        required = []

        for field_name, field_info in output_fields.items():
            field_type = field_info["type"]
            description = field_info.get("description", f"Output field: {field_name}")
            is_required = field_info.get("required", True)

            type_info = field_info.get("type_info") or analyze_type_annotation(field_type)
            properties[field_name] = {
                **self._schema_for_type_info(type_info),
                "description": description,
            }

            if is_required:
                required.append(field_name)

        schema = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

        return schema

    def _schema_for_type_info(self, type_info: dict[str, Any]) -> dict[str, Any]:
        """Recursively build JSON Schema for a type_info structure."""
        # Optionality is expressed via top-level "required" list, not union with null
        # Handle unions (including complex) as anyOf of member schemas (excluding NoneType)
        origin = type_info.get("origin")
        args = list(type_info.get("args") or [])
        is_union = (
            origin is TypingUnion
            or getattr(origin, "__module__", "") == "types"
            and getattr(origin, "__qualname__", "") == "UnionType"
        )
        if is_union and args:
            # Drop None from Optional
            non_none_args = [a for a in args if a is not type(None)]
            # If Optional[T] or single non-None union, just use base type
            if len(non_none_args) == 1:
                return self._schema_for_type_info(analyze_type_annotation(non_none_args[0]))
            # General union: anyOf
            schemas = [
                self._schema_for_type_info(analyze_type_annotation(a)) for a in non_none_args
            ]
            return {"anyOf": schemas} if schemas else {"type": "string"}

        # Basic builtins
        base = type_info.get("base_type", type_info.get("raw_type"))

        def simple(py: Any) -> dict[str, Any]:
            if py is str:
                return {"type": "string"}
            if py is int:
                return {"type": "integer"}
            if py is float:
                return {"type": "number"}
            if py is bool:
                return {"type": "boolean"}
            if py is list:
                return {"type": "array", "items": {"type": "string"}}
            if py is dict:
                return {"type": "object"}
            # Unknown/complex → string fallback
            try:
                name = getattr(py, "__name__", str(py))
            except Exception:
                name = "unknown"
            return {"type": "string", "x-original-type": name}

        # Container types
        if type_info.get("is_list"):
            elem = type_info.get("base_type") or str
            elem_info = analyze_type_annotation(elem)
            return {"type": "array", "items": self._schema_for_type_info(elem_info)}
        if type_info.get("is_dict"):
            val = type_info.get("base_type") or str
            val_info = analyze_type_annotation(val)
            return {"type": "object", "additionalProperties": self._schema_for_type_info(val_info)}

        # Simple base types
        return simple(base)

    def validate_json_output(self, json_output: str) -> dict[str, Any]:
        """
        Validate JSON output against the signature schema.

        Args:
            json_output: JSON string to validate

        Returns:
            Parsed and validated JSON data

        Raises:
            DataValidationError: If validation fails
        """
        try:
            # Parse JSON
            data = json.loads(json_output)
        except json.JSONDecodeError as e:
            raise DataValidationError(f"Invalid JSON format: {e}") from e

        # Validate against signature
        return self.signature.validate_outputs(**data, coerce=self.coerce_outputs)

    def parse_streaming_result(
        self, partial_content: str, is_complete: bool = False
    ) -> Prediction | None:
        """
        Parse partial streaming content into a prediction.

        This method handles incremental JSON parsing for streaming responses,
        attempting to extract valid JSON structure from incomplete content.

        Args:
            partial_content: Partial content from streaming
            is_complete: Whether this is the final chunk

        Returns:
            Prediction object if parseable, None otherwise
        """
        if not partial_content.strip():
            return None

        try:
            # Try direct JSON parsing first
            parsed_data = self._try_parse_complete_json(partial_content)
            if parsed_data:
                return self._create_streaming_prediction(parsed_data, partial_content, is_complete)

            # If complete JSON failed, try partial JSON extraction
            if not is_complete:
                partial_data = self._extract_partial_json(partial_content)
                if partial_data:
                    return self._create_streaming_prediction(
                        partial_data, partial_content, is_complete, partial=True
                    )

            return None

        except Exception as e:
            # Return error prediction for streaming context
            return Prediction(
                success=False,
                error=f"Streaming JSON parse error: {e}",
                metadata={
                    "adapter_type": "json",
                    "streaming_error": True,
                    "partial_content": partial_content[:200],  # First 200 chars for debugging
                    "is_complete": is_complete,
                },
            )

    def _try_parse_complete_json(self, content: str) -> dict[str, Any] | None:
        """
        Attempt to parse complete JSON from content.

        Args:
            content: Content to parse

        Returns:
            Parsed JSON data or None if parsing fails
        """
        # Look for JSON blocks in various formats
        json_patterns: list[tuple[str, bool]] = [
            (r"```json\s*(.*?)\s*```", True),
            (r"```\s*(.*?)\s*```", True),
            (r"\{.*\}", False),
            (r"\[.*\]", False),
        ]

        expected_keys = set(self.signature.get_output_fields().keys())

        for pattern, is_fenced in json_patterns:
            match = re.search(pattern, content, re.DOTALL)
            if match:
                json_text = match.group(1) if match.groups() else match.group(0)
                try:
                    parsed = json.loads(json_text)
                    if isinstance(parsed, dict):
                        if is_fenced or (set(parsed.keys()) & expected_keys):
                            return parsed
                        # Otherwise keep searching for a more relevant object
                        continue
                    else:
                        return None
                except json.JSONDecodeError:
                    # Attempt sanitation (remove trailing commas, comments, etc.) and retry
                    fixed = self._sanitize_lenient_json(json_text)
                    try:
                        parsed = json.loads(fixed)
                        if isinstance(parsed, dict):
                            if is_fenced or (set(parsed.keys()) & expected_keys):
                                return parsed
                            continue
                        else:
                            return None
                    except Exception:
                        continue

        # Try parsing the entire content as JSON
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed if (set(parsed.keys()) & expected_keys) else None
            else:
                return None
        except json.JSONDecodeError:
            # Try lenient sanitation
            fixed = self._sanitize_lenient_json(content)
            try:
                parsed = json.loads(fixed)
                if isinstance(parsed, dict):
                    return parsed if (set(parsed.keys()) & expected_keys) else None
                else:
                    return None
            except Exception:
                pass
            return None

    def _sanitize_lenient_json(self, s: str) -> str:
        """Apply simple cleanups to salvage near-JSON without external deps."""
        # Remove // and /* */ comments
        s = re.sub(r"//.*?$", "", s, flags=re.MULTILINE)
        s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
        # Remove trailing commas before } or ]
        s = re.sub(r",\s*([}\]])", r"\1", s)
        # Replace single quotes around keys/strings with double quotes conservatively
        # Keys: {'key': value} -> {"key": value}
        s = re.sub(r"'([^'\\]+)'\s*:", r'"\1":', s)
        # Strings: : 'value' -> : "value"
        s = re.sub(r":\s*'([^'\\]*)'", r': "\1"', s)
        return s

    def _extract_nested_objects_for_fields(self, content: str) -> dict[str, Any] | None:
        """Extract nested JSON-like objects for declared output fields.

        Useful when the model writes prose and then includes a key-specific object.
        """
        output_specs = self.signature.get_output_fields()
        results: dict[str, Any] = {}
        for fname, spec in output_specs.items():
            expected_type = spec.get("type")
            # Only attempt for dict or pydantic model types
            is_model = False
            try:
                from pydantic import BaseModel as _BM

                is_model = isinstance(expected_type, type) and issubclass(expected_type, _BM)
            except Exception:
                is_model = False
            if expected_type not in (dict,) and not is_model:
                continue
            obj = self._extract_object_after_key(content, fname)
            if isinstance(obj, dict):
                results[fname] = obj
        return results or None

    def _extract_object_after_key(self, content: str, key: str) -> dict[str, Any] | None:
        """Find and parse a JSON-like object after a given JSON key in text."""
        # Find the key occurrence (quoted or unquoted forms)
        patterns: list[str] = [rf'"{re.escape(key)}"\s*:\s*\{{', rf"{re.escape(key)}\s*:\s*\{{"]
        for pat in patterns:
            m = re.search(pat, content)
            if not m:
                continue
            start = content.find("{", m.start())
            if start == -1:
                continue
            # Brace matching
            depth = 0
            i = start
            while i < len(content):
                c = content[i]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        segment = content[start : i + 1]
                        # Try parse with lenient sanitation
                        try:
                            parsed_obj = json.loads(segment)
                            return parsed_obj if isinstance(parsed_obj, dict) else None
                        except Exception:
                            fixed = self._sanitize_lenient_json(segment)
                            try:
                                parsed_obj2 = json.loads(fixed)
                                return parsed_obj2 if isinstance(parsed_obj2, dict) else None
                            except Exception:
                                return None
                i += 1
        return None

    def _attempt_parse_object_from_string(self, s: str) -> dict[str, Any] | None:
        """Try to parse a dict object from a string value."""
        s = s.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                return obj if isinstance(obj, dict) else None
            except Exception:
                fixed = self._sanitize_lenient_json(s)
                try:
                    obj2 = json.loads(fixed)
                    return obj2 if isinstance(obj2, dict) else None
                except Exception:
                    return None
        # Extract object within fences if any
        obj3 = self._extract_object_after_key(f'"obj": {s}', "obj")
        return obj3 if isinstance(obj3, dict) else None

    def _heuristic_coerce_string_to_model(self, text: str, model_cls: Any) -> Any | None:
        """Attempt a light heuristic parse for common BaseModel fields from natural text.

        This is a last-resort fallback for providers that ignore JSON schema and return prose.
        We purposefully keep this narrow and conservative to avoid mis-coercion.
        """
        try:
            from pydantic import BaseModel as _BM

            if not (isinstance(model_cls, type) and issubclass(model_cls, _BM)):
                return None
            fields = getattr(model_cls, "model_fields", {})
        except Exception:
            return None

        lower = text.strip()

        data: dict[str, Any] = {}

        # Common heuristics for person-like fields
        # name: consecutive capitalized words (2+), prefer at start
        if "name" in fields:
            m = re.search(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", text)
            if m:
                data["name"] = m.group(1)

        # age: '28-year-old' or standalone number near 'age' or after name
        if "age" in fields:
            m = re.search(r"\b(\d{1,3})[- ]?year[- ]?old\b", lower, flags=re.IGNORECASE)
            if not m:
                m = re.search(r"\bage\b[^\d]{0,10}(\d{1,3})", lower, flags=re.IGNORECASE)
            if not m:
                m = re.search(r"\b(\d{1,3})\b", lower)
            if m:
                try:
                    data["age"] = int(m.group(1))
                except Exception:
                    pass

        # city: 'from X' or 'in X'
        if "city" in fields:
            m = re.search(r"\bfrom\s+([A-Z][A-Za-z\- ]+)\b", text)
            if not m:
                m = re.search(r"\bin\s+([A-Z][A-Za-z\- ]+)\b", text)
            if m:
                city = m.group(1).strip().rstrip(",")
                data["city"] = city

        # occupation: after 'a ' or 'an ' up to ' from| who|,|.' (skip age phrase)
        if "occupation" in fields:
            # drop leading age pattern like '28-year-old '
            t2 = re.sub(r"\b\d{1,3}[- ]?year[- ]?old\b\s+", "", text)
            m = re.search(
                r"\b(?:a|an)\s+([a-zA-Z][a-zA-Z \-]{2,}?)\s+(?:from|who|which|that|,|\.|$)", t2
            )
            if m:
                occ = m.group(1).strip().rstrip(",")
                data["occupation"] = occ

        # If we found at least one field, try model instantiation; require that all required fields are present
        if data:
            # Verify required fields
            required_fields = []
            try:
                # Pydantic v2 FieldInfo has is_required()
                for k, v in fields.items():
                    if hasattr(v, "is_required") and callable(v.is_required):
                        if v.is_required():
                            required_fields.append(k)
                    else:
                        # Fallback: consider as required if default is Ellipsis
                        if getattr(v, "default", None) is ...:
                            required_fields.append(k)
            except Exception:
                # If introspection fails, require keys we parsed
                required_fields = list(data.keys())
            if all(k in data for k in required_fields):
                try:
                    return model_cls(**data)
                except Exception:
                    return None
        return None

    def _extract_partial_json(self, content: str) -> dict[str, Any] | None:
        """
        Extract partial JSON structure from incomplete content.

        This method attempts to recover partial JSON by identifying
        field-value pairs and building a partial object.

        Args:
            content: Partial content to parse

        Returns:
            Partial JSON data or None
        """
        # Look for field-value pairs in various formats
        field_patterns = [
            r'"([^"]+)":\s*"([^"]*)"',  # String values
            r'"([^"]+)":\s*(\d+\.?\d*)',  # Numeric values
            r'"([^"]+)":\s*(true|false)',  # Boolean values
            r'"([^"]+)":\s*null',  # Null values
        ]

        partial_data: dict[str, Any] = {}

        for pattern in field_patterns:
            matches = re.findall(pattern, content, flags=re.IGNORECASE)
            for match in matches:
                if len(match) == 2:
                    field_name, field_value = match

                    # Parse the value appropriately
                    if pattern.endswith("(true|false)"):
                        partial_data[field_name] = field_value.lower() == "true"
                    elif pattern.endswith("null"):
                        partial_data[field_name] = None
                    elif pattern.endswith(r"(\d+\.?\d*)"):
                        try:
                            partial_data[field_name] = (
                                float(field_value) if "." in field_value else int(field_value)
                            )
                        except ValueError:
                            partial_data[field_name] = field_value
                    else:  # String
                        partial_data[field_name] = field_value

        return partial_data if partial_data else None

    def _create_streaming_prediction(
        self, data: dict[str, Any], raw_content: str, is_complete: bool, partial: bool = False
    ) -> Prediction:
        """
        Create a prediction from streaming data.

        Args:
            data: Parsed JSON data
            raw_content: Original content
            is_complete: Whether streaming is complete
            partial: Whether this is partial data

        Returns:
            Streaming-aware Prediction object
        """
        try:
            # Validate outputs if not partial or if complete
            if not partial or is_complete:
                if self.should_validate_outputs:
                    validated_data = self.signature.validate_outputs(
                        **data, coerce=self.coerce_outputs
                    )
                else:
                    validated_data = data
            else:
                # For partial data, don't validate required fields
                validated_data = data

            return Prediction(
                outputs=validated_data,
                success=True,
                metadata={
                    "adapter_type": "json",
                    "adapter_format": self.adapter_format.value,
                    "is_streaming": True,
                    "is_partial": partial,
                    "is_complete": is_complete,
                    "validated": not partial and self.validate_outputs,
                    "raw_content_length": len(raw_content),
                    "field_count": len(validated_data),
                },
            )

        except Exception as e:
            # Validation failed, but we can still return partial data
            return Prediction(
                outputs=data,  # Use unvalidated data
                success=not is_complete,  # Only consider it a failure if complete
                error=f"Validation failed: {e}" if is_complete else None,
                metadata={
                    "adapter_type": "json",
                    "is_streaming": True,
                    "is_partial": True,
                    "validation_failed": True,
                    "validation_error": str(e),
                    "raw_content_length": len(raw_content),
                },
            )

    def get_streaming_instructions(self) -> str:
        """
        Get additional instructions for streaming JSON output.

        Note: Streaming support is currently deprioritized due to conflicts with
        strict structured output. These instructions are retained for future work
        but are not actively used when `supports_streaming()` is False.

        Returns:
            Streaming-specific instructions
        """
        return (
            "\n\nFor streaming output:\n"
            "- Build JSON incrementally with complete field-value pairs\n"
            "- Ensure each chunk ends with valid JSON structure when possible\n"
            "- Use consistent field ordering\n"
            "- Include opening/closing braces for object structure"
        )

    def supports_streaming(self) -> bool:
        """
        Check if this adapter supports streaming.

        Returns:
            False — streaming is currently disabled to favor structured reliability.
        """
        return False


__all__ = ["JSONAdapter"]
