"""Tool control exceptions for LogiLLM v3.

This module defines exceptions for tool control flow,
compatible with pydantic-ai patterns.
"""

from __future__ import annotations

from typing import Any


class ModelRetry(Exception):
    """Request model to retry tool execution.

    This exception can be raised within a tool to signal that the model
    should retry the operation, optionally with a modified message.

    Args:
        message: Message to pass to the model for retry.

    Examples:
        >>> raise ModelRetry("Invalid format, please use JSON")
    """

    def __init__(self, message: str) -> None:
        """Initialize retry request."""
        self.message = message
        super().__init__(message)

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source: type[Any],
        handler: Any,
    ) -> Any:
        """Enable Pydantic serialization for logging/optimization."""
        try:
            from pydantic_core import core_schema as _core_schema  # type: ignore
        except Exception:
            return {}

        # Keep schema integration minimal to avoid static analysis issues
        return _core_schema.any_schema()


class CallDeferred(Exception):
    """Defer tool call execution for later processing.

    This exception signals that a tool call should be deferred and
    handled outside the normal execution flow.
    """

    pass


class ApprovalRequired(Exception):
    """Require human approval for tool execution.

    Raised when a tool call requires human approval before proceeding.

    Args:
        tool_name: Name of the tool requiring approval.
        reason: Reason for requiring approval.
    """

    def __init__(self, tool_name: str, reason: str | None = None) -> None:
        """Initialize approval requirement."""
        self.tool_name = tool_name
        self.reason = reason
        message = f"Approval required for tool: {tool_name}"
        if reason:
            message += f" ({reason})"
        super().__init__(message)


class ToolRetryError(Exception):
    """Internal tool retry signaling.

    Used internally to signal tool retry logic. Not typically raised
    by user code.
    """

    pass
