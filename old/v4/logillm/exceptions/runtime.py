"""Runtime exceptions for LogiLLM v3.

This module defines exceptions for runtime operations including
module execution, adapter errors, and serialization issues.
"""

from __future__ import annotations

from typing import Any

from .base import LogiLLMRuntimeError, format_context


class ModuleError(LogiLLMRuntimeError):
    """Module execution errors.

    Raised when module execution fails, including issues with chaining,
    composition, or internal module logic.

    Args:
        message: Error message.
        module_name: Name of the failing module.
        stage: Execution stage where error occurred.
    """

    def __init__(
        self,
        message: str,
        *,
        module_name: str | None = None,
        stage: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Initialize module error."""
        context = context or {}
        if module_name:
            context["module_name"] = module_name
        if stage:
            context["stage"] = stage

        super().__init__(
            message,
            context=context,
            suggestions=["Check module configuration", "Verify input data"],
            recoverable=True,
        )


class UnexpectedModelBehavior(LogiLLMRuntimeError):
    """Unexpected model responses or behavior.

    Raised when the model produces output that doesn't match expected
    patterns or violates constraints.
    """

    pass


class AdapterError(LogiLLMRuntimeError):
    """Format conversion and parsing errors.

    Raised when adapters fail to convert between formats or parse
    model responses.

    Args:
        message: Error message.
        adapter_type: Type of adapter (e.g., "json", "xml").
        input_format: Input format.
        output_format: Target output format.
    """

    def __init__(
        self,
        message: str,
        *,
        adapter_type: str | None = None,
        input_format: str | None = None,
        output_format: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Initialize adapter error."""
        context = context or {}
        context.update(
            format_context(
                adapter_type=adapter_type,
                input_format=input_format,
                output_format=output_format,
            )
        )

        super().__init__(
            message,
            context=context,
            suggestions=["Check format compatibility", "Validate adapter configuration"],
            recoverable=False,
        )


class SerializationError(AdapterError):
    """Serialization/deserialization errors.

    Raised when objects cannot be serialized to or deserialized from
    a specific format.
    """

    pass


class StreamingError(LogiLLMRuntimeError):
    """Streaming operation errors.

    Raised when streaming operations fail, including buffer overflows,
    validation failures, or parsing errors during streaming.

    Args:
        message: Error message.
        stream_id: ID of the failing stream.
        buffer_state: Current state of the streaming buffer.
    """

    def __init__(
        self,
        message: str,
        *,
        stream_id: str | None = None,
        buffer_state: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Initialize streaming error."""
        context = context or {}
        if stream_id:
            context["stream_id"] = stream_id
        if buffer_state:
            context["buffer_state"] = buffer_state

        super().__init__(
            message,
            context=context,
            suggestions=[
                "Check streaming configuration",
                "Validate buffer size limits",
                "Review progressive validation settings",
            ],
            recoverable=True,
        )
