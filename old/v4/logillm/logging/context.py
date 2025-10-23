"""
Context management and correlation utilities for LogiLLM v3 logging.

This module provides:
- Context managers for automatic operation correlation
- Thread-safe context propagation
- Request and session tracking
- Async context support
- Context inheritance and merging
"""

from __future__ import annotations

import threading
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

from .base import LogRecord

# Context variables for async support
REQUEST_ID: ContextVar[str | None] = cast(
    ContextVar[str | None], ContextVar("request_id", default=None)
)
CORRELATION_ID: ContextVar[str | None] = cast(
    ContextVar[str | None], ContextVar("correlation_id", default=None)
)
USER_ID: ContextVar[str | None] = cast(ContextVar[str | None], ContextVar("user_id", default=None))
SESSION_ID: ContextVar[str | None] = cast(
    ContextVar[str | None], ContextVar("session_id", default=None)
)
OPERATION_NAME: ContextVar[str | None] = cast(
    ContextVar[str | None], ContextVar("operation_name", default=None)
)
PARENT_OPERATION: ContextVar[str | None] = cast(
    ContextVar[str | None], ContextVar("parent_operation", default=None)
)


@dataclass
class LoggingContext:
    """Container for logging context information."""

    request_id: str | None = None
    correlation_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    operation_name: str | None = None
    parent_operation: str | None = None
    custom_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert context to dictionary."""
        result = {}

        if self.request_id:
            result["request_id"] = self.request_id
        if self.correlation_id:
            result["correlation_id"] = self.correlation_id
        if self.user_id:
            result["user_id"] = self.user_id
        if self.session_id:
            result["session_id"] = self.session_id
        if self.operation_name:
            result["operation_name"] = self.operation_name
        if self.parent_operation:
            result["parent_operation"] = self.parent_operation

        if self.custom_data:
            result.update(self.custom_data)

        return result

    def merge(self, other: LoggingContext) -> LoggingContext:
        """Merge this context with another, giving precedence to non-None values."""
        return LoggingContext(
            request_id=other.request_id or self.request_id,
            correlation_id=other.correlation_id or self.correlation_id,
            user_id=other.user_id or self.user_id,
            session_id=other.session_id or self.session_id,
            operation_name=other.operation_name or self.operation_name,
            parent_operation=other.parent_operation or self.parent_operation,
            custom_data={**self.custom_data, **other.custom_data},
        )


class ContextManager:
    """
    Thread-safe context manager for logging context.

    Handles both sync and async context propagation with automatic
    cleanup and inheritance support.
    """

    def __init__(self):
        self._thread_local = threading.local()
        self._lock = threading.RLock()

    def get_current_context(self) -> LoggingContext:
        """Get the current logging context for this manager instance."""
        return getattr(self._thread_local, "context", LoggingContext())

    def set_context(self, context: LoggingContext) -> None:
        """Set the current logging context."""
        # Only set in thread-local for instance isolation
        self._thread_local.context = context

    def clear_context(self) -> None:
        """Clear the current logging context."""
        # Clear only this manager's thread-local context
        self._thread_local.context = LoggingContext()

    def update_context(self, **updates) -> None:
        """Update specific fields in the current context."""
        current = self.get_current_context()

        # Update fields
        if "request_id" in updates:
            current.request_id = updates["request_id"]
        if "correlation_id" in updates:
            current.correlation_id = updates["correlation_id"]
        if "user_id" in updates:
            current.user_id = updates["user_id"]
        if "session_id" in updates:
            current.session_id = updates["session_id"]
        if "operation_name" in updates:
            current.operation_name = updates["operation_name"]
        if "parent_operation" in updates:
            current.parent_operation = updates["parent_operation"]

        # Update custom data
        for key, value in updates.items():
            if key not in [
                "request_id",
                "correlation_id",
                "user_id",
                "session_id",
                "operation_name",
                "parent_operation",
            ]:
                current.custom_data[key] = value

        self.set_context(current)

    def create_child_context(
        self, operation_name: str | None = None, **additional_data
    ) -> LoggingContext:
        """
        Create a child context inheriting from current context.

        Args:
            operation_name: Name of the child operation
            **additional_data: Additional context data

        Returns:
            New child context
        """
        current = self.get_current_context()

        child = LoggingContext(
            request_id=current.request_id,
            correlation_id=current.correlation_id,
            user_id=current.user_id,
            session_id=current.session_id,
            operation_name=operation_name,
            parent_operation=current.operation_name,
            custom_data={**current.custom_data, **additional_data},
        )

        return child


# Global context manager
_context_manager = ContextManager()


def get_context_manager() -> ContextManager:
    """Get the global context manager."""
    return _context_manager


def get_current_context() -> LoggingContext:
    """Get the current logging context.

    Prefers contextvars (for async contexts); falls back to global manager's
    thread-local context when no contextvars are set.
    """
    ctx_from_vars = LoggingContext(
        request_id=REQUEST_ID.get(),
        correlation_id=CORRELATION_ID.get(),
        user_id=USER_ID.get(),
        session_id=SESSION_ID.get(),
        operation_name=OPERATION_NAME.get(),
        parent_operation=PARENT_OPERATION.get(),
    )
    if any(
        [
            ctx_from_vars.request_id,
            ctx_from_vars.correlation_id,
            ctx_from_vars.user_id,
            ctx_from_vars.session_id,
            ctx_from_vars.operation_name,
            ctx_from_vars.parent_operation,
        ]
    ):
        return ctx_from_vars
    return _context_manager.get_current_context()


def set_context(context: LoggingContext) -> None:
    """Set the current logging context."""
    _context_manager.set_context(context)


def update_context(**updates) -> None:
    """Update the current logging context."""
    _context_manager.update_context(**updates)


def clear_context() -> None:
    """Clear the current logging context."""
    _context_manager.clear_context()


@contextmanager
def logging_context(
    request_id: str | None = None,
    correlation_id: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    operation_name: str | None = None,
    **custom_data,
) -> Generator[LoggingContext, None, None]:
    """
    Context manager for setting logging context.

    Args:
        request_id: Request identifier
        correlation_id: Correlation identifier
        user_id: User identifier
        session_id: Session identifier
        operation_name: Operation name
        **custom_data: Additional custom context data

    Yields:
        The active logging context
    """
    # Get current context to preserve existing values
    current = get_current_context()

    # Create new context with provided values, preserving existing if not specified
    new_context = LoggingContext(
        request_id=request_id or current.request_id,
        correlation_id=correlation_id or current.correlation_id,
        user_id=user_id or current.user_id,
        session_id=session_id or current.session_id,
        operation_name=operation_name,
        parent_operation=current.operation_name,
        custom_data={**current.custom_data, **custom_data},
    )

    # Set new context
    previous = current
    set_context(new_context)

    try:
        yield new_context
    finally:
        # Restore previous context
        set_context(previous)


@asynccontextmanager
async def async_logging_context(
    request_id: str | None = None,
    correlation_id: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    operation_name: str | None = None,
    **custom_data,
) -> AsyncGenerator[LoggingContext, None]:
    """
    Async context manager for setting logging context.

    Similar to logging_context but for async operations.
    """
    # Copy current context to preserve in async environment
    copy_context()

    # Get current context
    current = get_current_context()

    # Create new context
    new_context = LoggingContext(
        request_id=request_id or current.request_id,
        correlation_id=correlation_id or current.correlation_id,
        user_id=user_id or current.user_id,
        session_id=session_id or current.session_id,
        operation_name=operation_name,
        parent_operation=current.operation_name,
        custom_data={**current.custom_data, **custom_data},
    )

    # Set context in context vars
    REQUEST_ID.set(new_context.request_id)
    CORRELATION_ID.set(new_context.correlation_id)
    USER_ID.set(new_context.user_id)
    SESSION_ID.set(new_context.session_id)
    OPERATION_NAME.set(new_context.operation_name)
    PARENT_OPERATION.set(new_context.parent_operation)

    try:
        yield new_context
    finally:
        # Context vars automatically restore when context ends
        pass


def new_request_context(
    user_id: str | None = None, session_id: str | None = None, **custom_data
) -> LoggingContext:
    """
    Create a new request context with fresh IDs.

    Args:
        user_id: User identifier
        session_id: Session identifier (created if not provided)
        **custom_data: Additional custom context data

    Returns:
        New request context
    """
    return LoggingContext(
        request_id=str(uuid4()),
        correlation_id=str(uuid4()),
        user_id=user_id,
        session_id=session_id or str(uuid4()),
        custom_data=custom_data,
    )


def enhance_log_record(record: LogRecord) -> LogRecord:
    """
    Enhance a log record with current context information.

    Args:
        record: Log record to enhance

    Returns:
        Enhanced log record
    """
    context = get_current_context()

    # Update record with context if not already set
    if not record.request_id:
        record.request_id = context.request_id
    if not record.correlation_id:
        record.correlation_id = context.correlation_id
    if not record.user_id:
        record.user_id = context.user_id
    if not record.session_id:
        record.session_id = context.session_id

    # Merge custom data
    if context.custom_data:
        record.data = {**context.custom_data, **record.data}

    # Add operation information as tags
    if context.operation_name:
        if not any(t.startswith("operation:") for t in record.tags):
            record.tags.append(f"operation:{context.operation_name}")
    if context.parent_operation:
        if not any(t.startswith("parent:") for t in record.tags):
            record.tags.append(f"parent:{context.parent_operation}")

    return record
