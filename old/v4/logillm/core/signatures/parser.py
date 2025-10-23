"""
LogiLLM v3 Signature Parser

Modern signature parser supporting all common syntax patterns with excellent error handling.

Supports:
- Simple: "question -> answer"
- Typed: "question: str -> answer: str, confidence: float"
- Method style: "classify(text: str) -> category: str"
- Complex types: "items: list[str] -> summary: dict[str, int]"
- Optional fields: "text: str, context: str = None -> response: str"
"""

from __future__ import annotations

import inspect
import re
import typing
from typing import Any, Callable, get_type_hints

from ...exceptions import SignatureError
from .base import DynamicSignature, Signature


def parse_signature_string(
    signature_str: str,
    custom_types: dict[str, type] | None = None,
    allow_legacy: bool = True,
    instructions: str | None = None,
) -> DynamicSignature:
    """
    Parse signature from string format with comprehensive syntax support.

    Args:
        signature_str: Signature string to parse
        custom_types: Custom type mappings for parsing
        allow_legacy: Whether to allow legacy syntax without arrows
        instructions: Optional instructions for the signature

    Returns:
        DynamicSignature instance

    Raises:
        SignatureError: If parsing fails with helpful suggestions

    Examples:
        >>> parse_signature_string("classify(text: str) -> sentiment: str")
        >>> parse_signature_string("question: str -> answer: str, confidence: float")
        >>> parse_signature_string("text -> summary")
    """
    signature_str = signature_str.strip()

    if not signature_str:
        raise SignatureError("Empty signature string provided")

    try:
        # Detect method-style syntax: function_name(params) -> outputs
        method_match = re.match(r"^(\w+)\s*\((.*?)\)\s*(?:->\s*(.+))?$", signature_str)
        if method_match:
            return _parse_method_style(method_match, custom_types, instructions)

        # Parse arrow-based syntax: inputs -> outputs
        if "->" in signature_str:
            return _parse_arrow_style(signature_str, custom_types, instructions)

        # Parse legacy simple format (just inputs)
        elif allow_legacy:
            return _parse_legacy_simple(signature_str, custom_types, instructions)

        else:
            raise SignatureError(
                f"Invalid signature format: '{signature_str}'\n"
                "Expected formats:\n"
                "  - Method style: 'function_name(param: type) -> output: type'\n"
                "  - Arrow style: 'input: type -> output: type'\n"
                "  - Simple style: 'input1, input2' (legacy)"
            )

    except SignatureError:
        raise
    except Exception as e:
        raise SignatureError(
            f"Failed to parse signature '{signature_str}': {str(e)}\n"
            "Please check syntax and type annotations."
        ) from e


def _parse_method_style(
    match: re.Match, custom_types: dict[str, type] | None = None, instructions: str | None = None
) -> DynamicSignature:
    """Parse method-style signature like 'classify(text: str) -> sentiment: str'."""
    method_name, params_str, output_str = match.groups()

    signature = DynamicSignature(instructions=instructions or f"Method: {method_name}")

    # Store method metadata
    signature._method_name = method_name
    signature._syntax_style = "method"

    # Parse parameters as input fields
    if params_str.strip():
        input_fields = _parse_field_list(params_str.strip(), "input", custom_types)
        for name, field_info in input_fields.items():
            signature.add_input_field(
                name=name,
                python_type=field_info["type"],
                description=field_info.get("description"),
                required=field_info["required"],
                default=field_info["default"],
                examples=field_info.get("examples", []),
            )

    # Parse output fields if present
    if output_str and output_str.strip():
        output_fields = _parse_field_list(output_str.strip(), "output", custom_types)
        for name, field_info in output_fields.items():
            signature.add_output_field(
                name=name,
                python_type=field_info["type"],
                description=field_info.get("description"),
                required=field_info["required"],
                default=field_info["default"],
                examples=field_info.get("examples", []),
            )

    return signature


def _parse_arrow_style(
    signature_str: str, custom_types: dict[str, type] | None = None, instructions: str | None = None
) -> DynamicSignature:
    """Parse arrow-style signature like 'text: str -> sentiment: str'."""
    arrow_count = signature_str.count("->")
    if arrow_count != 1:
        raise SignatureError(
            f"Invalid signature format: '{signature_str}'.\n"
            f"Expected exactly one '->' but found {arrow_count}.\n"
            "Use format: 'input1: type1, input2: type2 -> output1: type1, output2: type2'"
        )

    input_str, output_str = signature_str.split("->", 1)
    input_str = input_str.strip()
    output_str = output_str.strip()

    signature = DynamicSignature(instructions=instructions)
    signature._syntax_style = "arrow"

    # Parse input fields
    if input_str:
        input_fields = _parse_field_list(input_str, "input", custom_types)
        for name, field_info in input_fields.items():
            signature.add_input_field(
                name=name,
                python_type=field_info["type"],
                description=field_info.get("description"),
                required=field_info["required"],
                default=field_info["default"],
                examples=field_info.get("examples", []),
            )
    else:
        # For arrow-style signatures, require inputs (a signature with no inputs seems invalid)
        raise SignatureError(
            f"Invalid signature format: '{signature_str}'\n"
            "Arrow-style signatures must specify input fields before the arrow."
        )

    # Parse output fields
    if output_str:
        output_fields = _parse_field_list(output_str, "output", custom_types)
        for name, field_info in output_fields.items():
            # Remove out_ prefix if present (legacy compatibility)
            clean_name = name[4:] if name.startswith("out_") else name
            signature.add_output_field(
                name=clean_name,
                python_type=field_info["type"],
                description=field_info.get("description"),
                required=field_info["required"],
                default=field_info["default"],
                examples=field_info.get("examples", []),
            )

    return signature


def _parse_legacy_simple(
    signature_str: str, custom_types: dict[str, type] | None = None, instructions: str | None = None
) -> DynamicSignature:
    """Parse simple legacy signature without arrow - assume all inputs."""
    signature = DynamicSignature(instructions=instructions)
    signature._syntax_style = "legacy_simple"

    input_fields = _parse_field_list(signature_str, "input", custom_types)
    for name, field_info in input_fields.items():
        signature.add_input_field(
            name=name,
            python_type=field_info["type"],
            description=field_info.get("description"),
            required=field_info["required"],
            default=field_info["default"],
            examples=field_info.get("examples", []),
        )

    return signature


def _parse_field_list(
    fields_str: str,
    field_type: str,  # \"input\" or \"output\"
    custom_types: dict[str, type] | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse comma-separated list of fields with type support."""
    fields: dict[str, dict[str, Any]] = {}
    if not fields_str.strip():
        return fields

    # Split on commas while respecting brackets
    tokens = _split_respecting_delimiters(fields_str, ",")

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        field_info = _parse_single_field(token, field_type, custom_types)
        field_name = field_info["name"]
        fields[field_name] = field_info

    return fields


def _parse_single_field(
    field_str: str, field_type: str, custom_types: dict[str, type] | None = None
) -> dict[str, Any]:
    """Parse a single field definition."""
    field_str = field_str.strip()

    # Check for default value assignment
    default_value = None
    required = True

    if "=" in field_str and _find_delimiter_outside_brackets(field_str, "=") is not None:
        field_str, default_part = field_str.split("=", 1)
        field_str = field_str.strip()
        default_part = default_part.strip()
        required = False
        default_value = _parse_default_value(default_part)

    # Check for type annotation
    if ":" in field_str and _find_delimiter_outside_brackets(field_str, ":") is not None:
        name, type_str = field_str.split(":", 1)
        name = name.strip()
        type_str = type_str.strip()

        if not name.isidentifier():
            raise SignatureError(f"Invalid field name: '{name}'")

        python_type = _parse_type_expression(type_str, custom_types)
    else:
        # No type annotation
        name = field_str
        if not name.isidentifier():
            raise SignatureError(f"Invalid field name: '{name}'")
        python_type = str

    return {
        "name": name,
        "type": python_type,
        "required": required,
        "default": default_value,
        "description": None,  # Can be enhanced later
        "examples": [],
    }


from typing import cast


def _parse_type_expression(type_str: str, custom_types: dict[str, type] | None = None) -> type[Any]:
    """Parse a type expression string into a Python type."""
    custom_types = custom_types or {}

    # Build namespace for type evaluation
    namespace = {
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "List": list,
        "Dict": dict,
        "Tuple": tuple,
        "Set": set,
        "Optional": typing.Optional,
        "Union": typing.Union,
        "Any": typing.Any,
        "None": type(None),
        **custom_types,
    }

    type_str = type_str.strip()
    # Fast-path pattern handling for common typing aliases
    lowered = type_str.lower()
    if lowered.startswith("list["):
        return list
    if lowered.startswith("dict["):
        return dict
    if lowered.startswith("tuple["):
        return tuple
    if lowered.startswith("set["):
        return set

    # Handle Union shorthand (|)
    if "|" in type_str and not type_str.startswith(("Union[", "Optional[")):
        parts = [part.strip() for part in type_str.split("|")]
        type_str = f"Union[{', '.join(parts)}]"

    # Try to evaluate safely
    try:
        result = eval(type_str, {"__builtins__": {}}, namespace)

        # Handle special typing constructs
        # Handle special typing constructs and generics
        # typing.Optional/Union and friends
        if hasattr(result, "__class__") and result.__class__.__name__ == "_SpecialForm":
            return object
        # PEP 585 generics and typing generics expose __origin__
        origin = getattr(result, "__origin__", None)
        if origin is not None:
            # Normalize typing.Optional/Union to generic object type
            import typing as _typing

            if origin in (_typing.Union, getattr(_typing, "Optional", object)):
                return object
            return origin
        # Builtin generics in newer Python may have __args__ and behave like types.GenericAlias
        if getattr(result, "__class__", None).__name__ == "GenericAlias":
            # Map to builtin container name by checking repr
            rep = repr(result)
            if rep.startswith("list["):
                return list
            if rep.startswith("dict["):
                return dict
            if rep.startswith("tuple["):
                return tuple
            if rep.startswith("set["):
                return set

        # If it's a proper type, return it
        if isinstance(result, type):
            return cast(type[Any], result)

        # Fallback to object for complex types
        return object
    except Exception:
        return str


def _parse_default_value(default_str: str) -> Any:
    """Parse a default value string."""
    default_str = default_str.strip()

    # Handle string literals
    if (default_str.startswith('"') and default_str.endswith('"')) or (
        default_str.startswith("'") and default_str.endswith("'")
    ):
        return default_str[1:-1]

    # Handle None
    if default_str.lower() == "none":
        return None

    # Handle boolean
    if default_str.lower() == "true":
        return True
    if default_str.lower() == "false":
        return False

    # Try numeric types
    try:
        if "." in default_str:
            return float(default_str)
        else:
            return int(default_str)
    except ValueError:
        pass

    return default_str


def _split_respecting_delimiters(text: str, delimiter: str) -> list[str]:
    """
    Split text on delimiter while respecting bracket nesting and string quotes.

    This handles complex cases like:
    - func(a: List[str, int], b: Dict[str, Any])
    - field: str = "default, with comma", other: int
    """
    parts = []
    current = ""
    bracket_depth = 0
    in_string = False
    string_char = None
    i = 0

    while i < len(text):
        char = text[i]

        # Handle string literals
        if not in_string and char in ('"', "'"):
            in_string = True
            string_char = char
            current += char
        elif in_string and char == string_char:
            # Check for escaped quote
            if i > 0 and text[i - 1] != "\\":
                in_string = False
                string_char = None
            current += char
        elif in_string:
            current += char

        # Handle brackets (only when not in string)
        elif not in_string:
            if char in "([{":
                bracket_depth += 1
                current += char
            elif char in ")]}":
                bracket_depth -= 1
                current += char
            elif char == delimiter and bracket_depth == 0:
                token = current.strip()
                if token:
                    parts.append(token)
                current = ""
            else:
                current += char

        i += 1

    token = current.strip()
    if token:
        parts.append(token)

    return parts


def _find_delimiter_outside_brackets(text: str, delimiter: str) -> int | None:
    """
    Find the position of a delimiter that's not inside brackets or strings.

    Args:
        text: Text to search
        delimiter: Delimiter character to find

    Returns:
        Position of delimiter, or None if not found outside brackets/strings
    """
    bracket_depth = 0
    in_string = False
    string_char = None

    for i, char in enumerate(text):
        # Handle string literals
        if not in_string and char in ('"', "'"):
            in_string = True
            string_char = char
        elif in_string and char == string_char:
            # Check for escaped quote
            if i > 0 and text[i - 1] != "\\":
                in_string = False
                string_char = None

        # Handle brackets (only when not in string)
        elif not in_string:
            if char in "([{":
                bracket_depth += 1
            elif char in ")]}":
                bracket_depth -= 1
            elif char == delimiter and bracket_depth == 0:
                return i

    return None


def parse_function_signature(func: Callable) -> DynamicSignature:
    """Create signature from function annotations and docstring."""
    sig = inspect.signature(func)
    type_hints = get_type_hints(func)

    signature = DynamicSignature(instructions=func.__doc__)
    if hasattr(func, "__name__"):
        signature._function_name = func.__name__
    signature._syntax_style = "function_annotation"

    # Parse parameters as input fields
    for param_name, param in sig.parameters.items():
        if param_name in {"self", "cls"}:
            continue

        python_type = type_hints.get(param_name, str)
        # Normalize typing generics to their origin types (e.g., Dict -> dict)
        try:
            origin = getattr(python_type, "__origin__", None)
            if origin is not None:
                python_type = origin
        except Exception:
            pass
        required = param.default == param.empty
        default = None if param.default == param.empty else param.default

        signature.add_input_field(
            name=param_name, python_type=python_type, required=required, default=default
        )

    # Parse return annotation
    return_type = type_hints.get("return")
    if return_type and return_type is not type(None):
        try:
            origin = getattr(return_type, "__origin__", None)
            if origin is not None:
                return_type = origin
        except Exception:
            pass
        signature.add_output_field(
            name="result", python_type=return_type, description="Function return value"
        )

    return signature


def signature_to_string(signature: DynamicSignature | Signature, style: str = "arrow") -> str:
    """
    Convert signature back to string representation.

    Args:
        signature: Signature to convert
        style: Output style - "arrow", "method", or "auto"

    Returns:
        String representation of the signature
    """
    input_fields = signature.get_input_fields()
    output_fields = signature.get_output_fields()

    # Build input parts
    input_parts = []
    for name, field_info in input_fields.items():
        type_name = getattr(field_info["type"], "__name__", str(field_info["type"]))
        part = f"{name}: {type_name}"

        if not field_info["required"] and field_info["default"] is not None:
            part += f" = {repr(field_info['default'])}"
        input_parts.append(part)

    # Build output parts
    output_parts = []
    for name, field_info in output_fields.items():
        type_name = getattr(field_info["type"], "__name__", str(field_info["type"]))
        output_parts.append(f"{name}: {type_name}")

    input_str = ", ".join(input_parts)
    output_str = ", ".join(output_parts)

    # Choose output format
    if style == "method" or (style == "auto" and hasattr(signature, "_method_name")):
        method_name = getattr(signature, "_method_name", "func")
        if output_str:
            return f"{method_name}({input_str}) -> {output_str}"
        else:
            return f"{method_name}({input_str})"

    # Default arrow style
    if output_str:
        return f"{input_str} -> {output_str}" if input_str else f"() -> {output_str}"
    else:
        return input_str or "()"


__all__ = ["parse_signature_string", "parse_function_signature", "signature_to_string"]
