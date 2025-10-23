"""
LogiLLM v3 Signature System - Field Definitions

Clean, intuitive field definition functions that work seamlessly with Pydantic.
Provides Input() and Output() functions for marking fields in signature classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union, get_args, get_origin

from pydantic import Field

from ..types import FieldType


@dataclass
class FieldInfo:
    """Metadata container for signature fields."""

    field_type: FieldType
    description: str | None = None
    examples: list[Any] | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}


def Input(
    default: Any = ...,
    *,
    description: str | None = None,
    examples: list[Any] | None = None,
    alias: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """
    Mark a field as an input field in a signature.

    Args:
        default: Default value for the field (use ... for required fields)
        description: Human-readable description of the field
        examples: List of example values for this field
        alias: Alternative name for the field in serialization
        title: Display title for the field
        **kwargs: Additional Pydantic field arguments

    Returns:
        Pydantic Field with LogiLLM input metadata

    Examples:
        ```python
        class MySignature(Signature):
            text: str = Input(description="Text to process")
            max_length: int = Input(100, description="Maximum output length")
            optional_context: str = Input(None, description="Optional context")
        ```
    """
    # Prepare metadata
    metadata = kwargs.pop("metadata", {})
    metadata.update(
        {
            "logillm_field_type": FieldType.INPUT,
            "logillm_examples": examples or [],
        }
    )

    # Create Pydantic Field with our metadata
    return Field(
        default=default,
        description=description,
        alias=alias,
        title=title,
        json_schema_extra=metadata,
        **kwargs,
    )


def Output(
    default: Any = ...,
    *,
    description: str | None = None,
    examples: list[Any] | None = None,
    alias: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """
    Mark a field as an output field in a signature.

    Args:
        default: Default value for the field (use ... for required fields)
        description: Human-readable description of the field
        examples: List of example values for this field
        alias: Alternative name for the field in serialization
        title: Display title for the field
        **kwargs: Additional Pydantic field arguments

    Returns:
        Pydantic Field with LogiLLM output metadata

    Examples:
        ```python
        class MySignature(Signature):
            summary: str = Output(description="Generated summary")
            confidence: float = Output(0.0, description="Confidence score")
            metadata: dict = Output(dict, description="Additional metadata")
        ```
    """
    # Prepare metadata
    metadata = kwargs.pop("metadata", {})
    metadata.update(
        {
            "logillm_field_type": FieldType.OUTPUT,
            "logillm_examples": examples or [],
        }
    )

    # Create Pydantic Field with our metadata
    return Field(
        default=default,
        description=description,
        alias=alias,
        title=title,
        json_schema_extra=metadata,
        **kwargs,
    )


# Backward compatibility aliases (for migration from v2)
def InputField(*args: Any, **kwargs: Any) -> Any:
    """Backward compatibility alias for Input()."""
    import warnings

    warnings.warn("InputField is deprecated, use Input() instead", DeprecationWarning, stacklevel=2)
    return Input(*args, **kwargs)


def OutputField(*args: Any, **kwargs: Any) -> Any:
    """Backward compatibility alias for Output()."""
    import warnings

    warnings.warn(
        "OutputField is deprecated, use Output() instead", DeprecationWarning, stacklevel=2
    )
    return Output(*args, **kwargs)


def get_field_info(field_info: Any) -> FieldInfo | None:
    """
    Extract LogiLLM field information from a Pydantic field.

    Args:
        field_info: Pydantic FieldInfo object

    Returns:
        FieldInfo object if this is a LogiLLM field, None otherwise
    """
    if not hasattr(field_info, "json_schema_extra") or not field_info.json_schema_extra:
        return None

    metadata = field_info.json_schema_extra
    field_type = metadata.get("logillm_field_type")

    if field_type is None:
        return None

    return FieldInfo(
        field_type=field_type,
        description=field_info.description,
        examples=metadata.get("logillm_examples", []),
        metadata=metadata,
    )


def is_input_field(field_info: Any) -> bool:
    """Check if a field is marked as an input field."""
    info = get_field_info(field_info)
    return info is not None and info.field_type == FieldType.INPUT


def is_output_field(field_info: Any) -> bool:
    """Check if a field is marked as an output field."""
    info = get_field_info(field_info)
    return info is not None and info.field_type == FieldType.OUTPUT


def analyze_type_annotation(annotation: type[Any]) -> dict[str, Any]:
    """
    Analyze a type annotation and extract useful information.

    Args:
        annotation: Python type annotation

    Returns:
        Dictionary with type information
    """
    info: dict[str, Any] = {
        "raw_type": annotation,
        "origin": get_origin(annotation),
        "args": get_args(annotation),
        "is_optional": False,
        "is_list": False,
        "is_dict": False,
        "base_type": annotation,
    }

    # Handle Union types (including Optional[T] which is Union[T, None])
    if info["origin"] is Union:
        args = info["args"]
        if len(args) == 2 and type(None) in args:
            # This is Optional[T]
            info["is_optional"] = True
            info["base_type"] = next(arg for arg in args if arg is not type(None))
        else:
            # General union - use first non-None type as base
            non_none_args = [arg for arg in args if arg is not type(None)]
            if non_none_args:
                info["base_type"] = non_none_args[0]

    # Handle generic types
    elif info["origin"] is not None:
        if info["origin"] is list or (
            hasattr(info["origin"], "__name__") and info["origin"].__name__ == "list"
        ):
            info["is_list"] = True
            if info["args"]:
                info["base_type"] = info["args"][0]
        elif info["origin"] is dict or (
            hasattr(info["origin"], "__name__") and info["origin"].__name__ == "dict"
        ):
            info["is_dict"] = True
            if len(info["args"]) >= 2:
                info["base_type"] = info["args"][1]  # Value type

    return info


__all__ = [
    # Main field functions
    "Input",
    "Output",
    # Backward compatibility
    "InputField",
    "OutputField",
    # Utilities
    "FieldInfo",
    "get_field_info",
    "is_input_field",
    "is_output_field",
    "analyze_type_annotation",
]
