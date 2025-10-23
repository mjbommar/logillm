"""System-level exceptions for LogiLLM v3.

This module defines exceptions for system operations including
configuration, timeouts, caching, and optimization.
"""

from __future__ import annotations

from .base import LogiLLMRuntimeError, UserError, format_context


class ConfigurationError(UserError):
    """Configuration and setup errors.

    Raised when there are issues with system configuration, including
    invalid settings, missing requirements, or incompatible options.
    """

    pass


class OperationTimeout(LogiLLMRuntimeError):
    """Operation timeout errors.

    Raised when an operation exceeds its time limit.

    Args:
        message: Error message.
        operation: Operation that timed out.
        timeout: Timeout value in seconds.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: str | None = None,
        timeout: float | None = None,
    ) -> None:
        """Initialize timeout error."""
        context = format_context(
            operation=operation,
            timeout=timeout,
        )

        super().__init__(
            message,
            context=context,
            suggestions=["Increase timeout", "Optimize operation", "Use async execution"],
            recoverable=True,
        )


class CacheError(LogiLLMRuntimeError):
    """Cache operation errors.

    Raised when cache operations fail, including read/write errors
    or cache invalidation issues.
    """

    pass


class OptimizationError(LogiLLMRuntimeError):
    """Optimization process errors.

    Raised when optimization strategies fail or produce invalid results.

    Args:
        message: Error message.
        optimizer: Name of the optimizer.
        iteration: Iteration number where error occurred.
        metric_value: Current metric value if available.
    """

    def __init__(
        self,
        message: str,
        *,
        optimizer: str | None = None,
        iteration: int | None = None,
        metric_value: float | None = None,
    ) -> None:
        """Initialize optimization error."""
        context = format_context(
            optimizer=optimizer,
            iteration=iteration,
            metric_value=metric_value,
        )

        super().__init__(
            message,
            context=context,
            suggestions=[
                "Check dataset quality",
                "Adjust hyperparameters",
                "Use different optimizer",
            ],
            recoverable=True,
        )
