"""Advanced feature exceptions for LogiLLM v3.

This module defines exceptions for advanced features like
fallback strategies and graph-based workflows.
"""

from __future__ import annotations

from .base import ExceptionGroup, LogiLLMRuntimeError, UserError, format_context


class FallbackExceptionGroup(ExceptionGroup):
    """Multiple failures when using fallback models.

    Contains exceptions from all failed fallback attempts.
    """

    pass


class GraphSetupError(UserError):
    """Graph configuration errors for advanced workflows.

    Raised when graph-based workflows have configuration issues.
    """

    pass


class GraphRuntimeError(LogiLLMRuntimeError):
    """Graph execution errors.

    Raised when graph execution fails at runtime.
    """

    pass


class GraphNodeStatusError(GraphRuntimeError):
    """Invalid node status for execution.

    Raised when a graph node is in an invalid state for the
    requested operation.

    Args:
        message: Error message.
        node_name: Name of the node.
        current_status: Current node status.
        expected_status: Expected node status.
    """

    def __init__(
        self,
        message: str,
        *,
        node_name: str | None = None,
        current_status: str | None = None,
        expected_status: str | None = None,
    ) -> None:
        """Initialize node status error."""
        context = format_context(
            node_name=node_name,
            current_status=current_status,
            expected_status=expected_status,
        )

        super().__init__(
            message,
            context=context,
            suggestions=["Check node dependencies", "Verify graph configuration"],
            recoverable=False,
        )
