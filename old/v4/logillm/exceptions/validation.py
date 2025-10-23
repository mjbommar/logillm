"""Validation-related exceptions for LogiLLM v3.

This module defines exceptions for data validation and signature errors.
"""

from __future__ import annotations

from typing import Any

from .base import UserError, format_context


class SignatureError(UserError):
    """Signature definition and validation errors.

    Raised when there are issues with signature definitions, including
    invalid types, missing fields, or incompatible configurations.
    """

    pass


class DataValidationError(UserError):
    """Data validation errors.

    Raised when input or output data fails validation against the
    defined schema or constraints.

    Args:
        message: Error message.
        field: Field that failed validation.
        value: Invalid value.
        expected_type: Expected type or format.
    """

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        value: Any = None,
        expected_type: str | None = None,
    ) -> None:
        """Initialize validation error."""
        context = format_context(
            field=field,
            value=value,
            expected_type=expected_type,
        )

        suggestions = []

        # Provide specific suggestions based on the error
        if field and "missing" in message.lower():
            suggestions.append(f"Ensure the field '{field}' is included in the response")
            suggestions.append(f"Add '{field}' to your output with appropriate value")
        elif field and expected_type:
            actual_type = type(value).__name__ if value is not None else "None"
            suggestions.append(f"Convert '{field}' from {actual_type} to {expected_type}")
            if expected_type == "float" and isinstance(value, str):
                suggestions.append(f"Example: float('{value}') or use numeric value")
            elif expected_type == "int" and isinstance(value, str):
                suggestions.append(f"Example: int('{value}') or use integer value")
            elif expected_type == "str":
                suggestions.append(f"Example: str({value})")
        elif "unexpected" in message.lower() and "key" in message.lower():
            suggestions.append("Remove extra fields that aren't in the output schema")
            suggestions.append("Use only defined output field names")
        elif expected_type:
            suggestions.append(f"Ensure value matches type: {expected_type}")

        # Only add generic message if no specific suggestions
        if not suggestions:
            suggestions.append("Review the expected output format and types")

        super().__init__(
            message,
            context=context,
            suggestions=suggestions,
        )
