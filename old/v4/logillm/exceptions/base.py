"""Base exceptions for LogiLLM v3.

This module defines the core exception hierarchy and base classes used
throughout LogiLLM.
"""

from __future__ import annotations

import sys
from typing import Any

# Python 3.11+ has ExceptionGroup built-in
if sys.version_info >= (3, 11):
    from builtins import ExceptionGroup
else:
    # For older Python versions, use a basic implementation
    class ExceptionGroup(Exception):
        """Basic ExceptionGroup for Python < 3.11."""

        def __init__(self, message: str, exceptions: list[Exception]) -> None:
            super().__init__(message)
            self.exceptions = exceptions


class LogiLLMError(Exception):
    """Base exception for all LogiLLM errors with enhanced context.

    Provides rich error information including context data, suggestions for
    resolution, and whether the error is potentially recoverable.

    Args:
        message: Human-readable error message.
        context: Additional context about the error.
        suggestions: List of suggested fixes or next steps.
        recoverable: Whether the error might be recoverable with retry.

    Examples:
        >>> raise LogiLLMError(
        ...     "Connection failed",
        ...     context={"host": "api.openai.com", "timeout": 30},
        ...     suggestions=["Check network connection", "Increase timeout"],
        ...     recoverable=True
        ... )
    """

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        suggestions: list[str] | None = None,
        recoverable: bool = True,
    ) -> None:
        """Initialize exception with enhanced error information."""
        super().__init__(message)
        self.message = message
        self.context = context or {}
        self.suggestions = suggestions or []
        self.recoverable = recoverable

    def __str__(self) -> str:
        """Enhanced string representation with context and suggestions."""
        parts = [self.message]

        if self.context:
            context_str = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
            parts.append(f"Context: {context_str}")

        if self.suggestions:
            parts.append(f"Suggestions: {'; '.join(self.suggestions)}")

        if not self.recoverable:
            parts.append("(Non-recoverable)")

        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dictionary for serialization.

        Returns:
            Dictionary representation of the exception.
        """
        return {
            "type": self.__class__.__name__,
            "message": self.message,
            "context": self.context,
            "suggestions": self.suggestions,
            "recoverable": self.recoverable,
        }

    def with_context(self, **kwargs) -> LogiLLMError:
        """Add additional context to the exception.

        Args:
            **kwargs: Additional context key-value pairs.

        Returns:
            Self for chaining.

        Examples:
            >>> raise LogiLLMError("Failed").with_context(
            ...     attempt=3,
            ...     endpoint="api.openai.com"
            ... )
        """
        self.context.update(kwargs)
        return self


class UserError(LogiLLMError):
    """Error caused by incorrect usage (development-time errors).

    These are errors that should be fixed by the developer, not handled
    at runtime. Examples include configuration errors, invalid signatures,
    or incorrect API usage.

    Examples:
        >>> raise UserError(
        ...     "Invalid signature definition",
        ...     context={"field": "output_type", "value": "not_a_type"},
        ...     suggestions=["Use a Pydantic model for output_type"],
        ...     recoverable=False
        ... )
    """

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        suggestions: list[str] | None = None,
    ) -> None:
        """Initialize user error (always non-recoverable)."""
        super().__init__(
            message,
            context=context,
            suggestions=suggestions,
            recoverable=False,
        )


class LogiLLMRuntimeError(LogiLLMError):
    """Base for errors occurring during execution (runtime errors).

    These are errors that occur during actual LLM operations and may be
    recoverable through retry or fallback strategies.
    """

    pass


# Helper functions for exception context
def format_context(**kwargs) -> dict[str, Any]:
    """Format context dictionary for exceptions.

    Args:
        **kwargs: Context key-value pairs.

    Returns:
        Formatted context dictionary.
    """
    return {k: v for k, v in kwargs.items() if v is not None}


def create_suggestions(*suggestions: str) -> list[str]:
    """Create suggestions list for exceptions.

    Args:
        *suggestions: Suggestion strings.

    Returns:
        List of non-empty suggestions.
    """
    return [s for s in suggestions if s]
