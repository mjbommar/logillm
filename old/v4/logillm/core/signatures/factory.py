"""
LogiLLM v3 Signature Factory

Signature factory and introspection tools for creating, analyzing, and
converting signatures. Provides migration helpers from v2 to v3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .base import DynamicSignature, Signature
from .parser import parse_function_signature, parse_signature_string


class SignatureFactory:
    """Factory for creating signatures from various sources."""

    def __init__(self, custom_types: dict[str, type] | None = None):
        self.custom_types = custom_types or {}

    def from_string(
        self,
        signature_str: str,
        instructions: str | None = None,
        examples: list[dict[str, Any]] | None = None,
    ) -> DynamicSignature:
        """Create signature from string representation."""
        sig = parse_signature_string(signature_str, self.custom_types, instructions=instructions)

        if examples:
            for ex in examples:
                if "input" in ex and "output" in ex:
                    sig.add_example(**ex["input"], **ex["output"])

        return sig

    def from_function(
        self,
        func: Callable,
        instructions: str | None = None,
        examples: list[dict[str, Any]] | None = None,
    ) -> DynamicSignature:
        """Create signature from function annotations."""
        try:
            sig = parse_function_signature(func)
        except (TypeError, ValueError):
            # Handle edge cases like Mock objects or invalid functions
            # Create a basic signature with minimal information
            sig = DynamicSignature(instructions=instructions or getattr(func, "__doc__", None))

            # Store function metadata if available
            if hasattr(func, "__name__") and isinstance(func.__name__, str):
                sig._function_name = func.__name__
            sig._syntax_style = "fallback"

        if instructions:
            sig.instructions = instructions

        if examples:
            for ex in examples:
                if "input" in ex and "output" in ex:
                    sig.add_example(**ex["input"], **ex["output"])

        return sig

    def from_dict(self, data: dict[str, Any]) -> DynamicSignature:
        """Create signature from dictionary representation."""
        sig = DynamicSignature(instructions=data.get("instructions"))

        # Add input fields
        for name, field_info in data.get("input_fields", {}).items():
            python_type = self._resolve_type(field_info.get("type", "str"))
            sig.add_input_field(
                name=name,
                python_type=python_type,
                description=field_info.get("description"),
                required=field_info.get("required", True),
                default=field_info.get("default"),
            )

        # Add output fields
        for name, field_info in data.get("output_fields", {}).items():
            python_type = self._resolve_type(field_info.get("type", "str"))
            sig.add_output_field(
                name=name,
                python_type=python_type,
                description=field_info.get("description"),
                required=field_info.get("required", True),
                default=field_info.get("default"),
            )

        # Add examples
        for example in data.get("examples", []):
            if "input" in example and "output" in example:
                sig.add_example(**example["input"], **example["output"])

        return sig

    def _resolve_type(self, type_str: str) -> type[Any]:
        """Resolve type string to actual type."""
        if isinstance(type_str, str):
            # Common type mappings
            type_mapping = {
                "str": str,
                "int": int,
                "float": float,
                "bool": bool,
                "bytes": bytes,
                "list": list,
                "dict": dict,
                "tuple": tuple,
                "set": set,
                **self.custom_types,
            }
            return type_mapping.get(type_str, str)
        elif type_str is None:
            # Handle None case - fall back to str
            return str
        return type_str

    def from_examples(
        self, examples: list[dict[str, Any]], instructions: str | None = None
    ) -> DynamicSignature:
        """Create signature by inferring from examples."""
        sig = DynamicSignature(instructions=instructions)

        if examples:
            first_example = examples[0]

            # Add input fields from first example
            input_data = first_example.get("input", {})
            for field_name, value in input_data.items():
                # Infer type from value
                inferred_type = type(value) if value is not None else str
                sig.add_input_field(
                    name=field_name, python_type=inferred_type, description="Inferred from examples"
                )

            # Add output fields from first example
            output_data = first_example.get("output", {})
            for field_name, value in output_data.items():
                # Infer type from value
                inferred_type = type(value) if value is not None else str
                sig.add_output_field(
                    name=field_name, python_type=inferred_type, description="Inferred from examples"
                )

            # Add all examples
            for example in examples:
                if "input" in example and "output" in example:
                    sig.add_example(**example["input"], **example["output"])

        return sig

    def create_empty(self, instructions: str | None = None) -> DynamicSignature:
        """Create empty signature for manual field addition."""
        return DynamicSignature(instructions=instructions)

    def create_simple(
        self,
        input_fields: list[str] | dict[str, type],
        output_fields: list[str] | dict[str, type],
        instructions: str | None = None,
    ) -> DynamicSignature:
        """Create simple signature with field names and optional types."""
        sig = DynamicSignature(instructions=instructions)

        # Add input fields
        if isinstance(input_fields, list):
            for field_name in input_fields:
                sig.add_input_field(field_name, str)
        else:
            for field_name, field_type in input_fields.items():
                sig.add_input_field(field_name, field_type)

        # Add output fields
        if isinstance(output_fields, list):
            for field_name in output_fields:
                sig.add_output_field(field_name, str)
        else:
            for field_name, field_type in output_fields.items():
                sig.add_output_field(field_name, field_type)

        return sig


class SignatureInspector:
    """Tools for introspecting and analyzing signatures."""

    @staticmethod
    def analyze(signature: Signature | DynamicSignature) -> dict[str, Any]:
        """Comprehensive analysis of a signature."""
        input_fields = signature.get_input_fields()
        output_fields = signature.get_output_fields()

        return {
            "summary": {
                "input_field_count": len(input_fields),
                "output_field_count": len(output_fields),
                "total_field_count": len(input_fields) + len(output_fields),
                "has_instructions": signature.instructions is not None,
                "example_count": len(getattr(signature, "_examples", [])),
                "signature_type": signature.__class__.__name__,
            },
            "input_fields": {
                name: {
                    "type": getattr(info["type"], "__name__", str(info["type"])),
                    "required": info["required"],
                    "has_default": info["default"] is not None,
                    "has_description": info.get("description") is not None,
                }
                for name, info in input_fields.items()
            },
            "output_fields": {
                name: {
                    "type": getattr(info["type"], "__name__", str(info["type"])),
                    "required": info["required"],
                    "has_default": info["default"] is not None,
                    "has_description": info.get("description") is not None,
                }
                for name, info in output_fields.items()
            },
        }

    @staticmethod
    def compare_signatures(
        sig1: Signature | DynamicSignature, sig2: Signature | DynamicSignature
    ) -> dict[str, Any]:
        """Compare two signatures and report differences."""
        sig1_inputs = set(sig1.get_input_fields().keys())
        sig2_inputs = set(sig2.get_input_fields().keys())
        sig1_outputs = set(sig1.get_output_fields().keys())
        sig2_outputs = set(sig2.get_output_fields().keys())

        return {
            "field_differences": {
                "input": {
                    "only_in_sig1": list(sig1_inputs - sig2_inputs),
                    "only_in_sig2": list(sig2_inputs - sig1_inputs),
                    "common": list(sig1_inputs & sig2_inputs),
                },
                "output": {
                    "only_in_sig1": list(sig1_outputs - sig2_outputs),
                    "only_in_sig2": list(sig2_outputs - sig1_outputs),
                    "common": list(sig1_outputs & sig2_outputs),
                },
            },
            "compatibility": {
                "compatible": sig1_inputs == sig2_inputs and sig1_outputs == sig2_outputs,
                "issues": [],
            },
        }

    @staticmethod
    def get_signature_summary(signature: Signature | DynamicSignature) -> str:
        """Get a concise human-readable summary of the signature."""
        input_count = len(signature.get_input_fields())
        output_count = len(signature.get_output_fields())
        example_count = len(getattr(signature, "_examples", []))

        parts = []
        if input_count > 0:
            parts.append(f"{input_count} input{'s' if input_count != 1 else ''}")
        if output_count > 0:
            parts.append(f"{output_count} output{'s' if output_count != 1 else ''}")
        if example_count > 0:
            parts.append(f"{example_count} example{'s' if example_count != 1 else ''}")

        return " | ".join(parts) if parts else "Empty signature"


def create_signature(
    source: str | Callable | dict[str, Any] | list[dict[str, Any]], **kwargs: Any
) -> DynamicSignature:
    """
    Universal signature creation function - the main entry point.

    This is the primary function users should use to create signatures from any source.

    Args:
        source: Source to create signature from:
            - str: Parse signature string ("func(input: str) -> output: str")
            - Callable: Extract from function annotations
            - Dict: Load from dictionary representation
            - List[Dict]: Infer from examples
        **kwargs: Additional arguments passed to the appropriate factory method

    Returns:
        DynamicSignature instance

    Examples:
        >>> create_signature("classify(text: str) -> sentiment: str")
        >>> create_signature(my_function)
        >>> create_signature([{"input": {"text": "hello"}, "output": {"result": "greeting"}}])
    """
    custom_types = kwargs.pop("custom_types", None)
    factory = SignatureFactory(custom_types)

    if isinstance(source, str):
        return factory.from_string(source, **kwargs)
    elif callable(source):
        return factory.from_function(source, **kwargs)
    elif isinstance(source, dict):
        return factory.from_dict(source)
    elif isinstance(source, list):
        return factory.from_examples(source, **kwargs)
    else:
        raise TypeError(
            f"Cannot create signature from type: {type(source)}. "
            "Supported types: str, Callable, Dict[str, Any], List[Dict[str, Any]]"
        )


def save_signature(signature: Signature | DynamicSignature, file_path: str | Path) -> None:
    """Save signature to JSON file."""
    file_path = Path(file_path)
    with open(file_path, "w") as f:
        json.dump(signature.to_dict(), f, indent=2, default=str)


def load_signature(file_path: str | Path) -> DynamicSignature:
    """Load signature from JSON file."""
    file_path = Path(file_path)
    with open(file_path) as f:
        data = json.load(f)
    return default_factory.from_dict(data)


# Global factory instance for convenience
default_factory = SignatureFactory()


__all__ = [
    "SignatureFactory",
    "SignatureInspector",
    "create_signature",
    "save_signature",
    "load_signature",
    "default_factory",
]
