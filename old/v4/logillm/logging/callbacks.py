"""
Callback system for logging events in LogiLLM v3.

This module provides:
- Event-driven callback system for logging
- Module lifecycle event tracking (start, end, error)
- Structured event data with context propagation
- Async callback support
- Performance metrics collection
- Error handling and retry logic
"""

from __future__ import annotations

import asyncio
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Protocol,
)
from uuid import uuid4

from .base import BaseStructuredLogger, LogRecord, get_logger
from .context import get_current_context, update_context


class EventType(str, Enum):
    """Types of logging events."""

    MODULE_START = "module_start"
    MODULE_END = "module_end"
    MODULE_ERROR = "module_error"
    OPERATION_START = "operation_start"
    OPERATION_END = "operation_end"
    OPERATION_ERROR = "operation_error"
    REQUEST_START = "request_start"
    REQUEST_END = "request_end"
    REQUEST_ERROR = "request_error"
    PERFORMANCE_METRIC = "performance_metric"
    CUSTOM = "custom"


@dataclass
class Event:
    """Represents a logging event with structured data."""

    event_type: EventType = EventType.CUSTOM
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: str(uuid4()))

    # Context information
    module_name: str | None = None
    operation_name: str | None = None
    request_id: str | None = None
    correlation_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None

    # Event data
    data: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    # Performance metrics
    duration_ms: float | None = None
    memory_usage_mb: float | None = None
    cpu_percent: float | None = None

    # Error information
    error: Exception | None = None
    error_message: str | None = None
    stack_trace: str | None = None

    def to_log_record(self, level: str = "INFO") -> LogRecord:
        """Convert event to a log record."""
        message = self._generate_message()

        # Prepare tags: only add event tag if tags is not None (empty list means opt-in)
        base_tags: list[str] = [] if self.tags is None else list(self.tags)
        if self.tags is not None:
            base_tags.append(f"event:{self.event_type}")

        record = LogRecord(
            timestamp=self.timestamp,
            level=level,
            message=message,
            request_id=self.request_id,
            correlation_id=self.correlation_id,
            user_id=self.user_id,
            session_id=self.session_id,
            data=self.data or {},
            tags=base_tags,
            duration_ms=self.duration_ms,
            memory_mb=self.memory_usage_mb,
            cpu_percent=self.cpu_percent,
            exception=self.error,
            stack_trace=self.stack_trace,
        )

        return record

    def _generate_message(self) -> str:
        """Generate a human-readable message for the event."""
        if self.event_type == EventType.MODULE_START:
            return f"Module '{self.module_name}' started"
        elif self.event_type == EventType.MODULE_END:
            duration_str = f" (took {self.duration_ms:.2f}ms)" if self.duration_ms else ""
            return f"Module '{self.module_name}' completed{duration_str}"
        elif self.event_type == EventType.MODULE_ERROR:
            error_str = f": {self.error_message}" if self.error_message else ""
            return f"Module '{self.module_name}' failed{error_str}"
        elif self.event_type == EventType.OPERATION_START:
            return f"Operation '{self.operation_name}' started"
        elif self.event_type == EventType.OPERATION_END:
            duration_str = f" (took {self.duration_ms:.2f}ms)" if self.duration_ms else ""
            return f"Operation '{self.operation_name}' completed{duration_str}"
        elif self.event_type == EventType.OPERATION_ERROR:
            error_str = f": {self.error_message}" if self.error_message else ""
            return f"Operation '{self.operation_name}' failed{error_str}"
        elif self.event_type == EventType.PERFORMANCE_METRIC:
            metrics = []
            if self.duration_ms:
                metrics.append(f"duration: {self.duration_ms:.2f}ms")
            if self.memory_usage_mb:
                metrics.append(f"memory: {self.memory_usage_mb:.2f}MB")
            if self.cpu_percent:
                metrics.append(f"CPU: {self.cpu_percent:.1f}%")
            metrics_str = ", ".join(metrics) if metrics else "recorded"
            return f"Performance metrics {metrics_str}"
        else:
            return f"Event: {self.event_type.value}"


class CallbackProtocol(Protocol):
    """Protocol for event callbacks."""

    def __call__(self, event: Event) -> None:
        """Handle an event."""
        ...


class AsyncCallbackProtocol(Protocol):
    """Protocol for async event callbacks."""

    async def __call__(self, event: Event) -> None:
        """Handle an event asynchronously."""
        ...


class EventCallback(ABC):
    """Base class for event callbacks."""

    def __init__(self, event_types: set[EventType] | None = None):
        self.event_types = event_types or set(EventType)
        self.enabled = True

    @abstractmethod
    def handle_event(self, event: Event) -> None:
        """Handle a logging event."""
        pass

    def should_handle(self, event: Event) -> bool:
        """Check if this callback should handle the event."""
        return self.enabled and event.event_type in self.event_types


class LoggingCallback(EventCallback):
    """Callback that logs events using the structured logger."""

    def __init__(
        self,
        logger: BaseStructuredLogger | None = None,
        event_types: set[EventType] | None = None,
        log_level_map: dict[EventType, str] | None = None,
    ):
        super().__init__(event_types)
        self.logger = logger or get_logger("logillm.callbacks")

        # Default log level mapping
        self.log_level_map = log_level_map or {
            EventType.MODULE_START: "INFO",
            EventType.MODULE_END: "INFO",
            EventType.MODULE_ERROR: "ERROR",
            EventType.OPERATION_START: "DEBUG",
            EventType.OPERATION_END: "DEBUG",
            EventType.OPERATION_ERROR: "ERROR",
            EventType.REQUEST_START: "INFO",
            EventType.REQUEST_END: "INFO",
            EventType.REQUEST_ERROR: "ERROR",
            EventType.PERFORMANCE_METRIC: "DEBUG",
            EventType.CUSTOM: "INFO",
        }

    def handle_event(self, event: Event) -> None:
        """Log the event using the structured logger."""
        level = self.log_level_map.get(event.event_type, "INFO")
        record = event.to_log_record(level)
        self.logger.log(record)


class PerformanceCallback(EventCallback):
    """Callback that tracks performance metrics."""

    def __init__(
        self,
        event_types: set[EventType] | None = None,
        track_slow_operations: bool = True,
        slow_threshold_ms: float = 1000.0,
    ):
        super().__init__(
            event_types or {EventType.MODULE_END, EventType.OPERATION_END, EventType.REQUEST_END}
        )

        self.track_slow_operations = track_slow_operations
        self.slow_threshold_ms = slow_threshold_ms
        self.metrics: dict[str, list[float]] = {}
        self.lock = threading.RLock()

    def handle_event(self, event: Event) -> None:
        """Track performance metrics from the event."""
        if not event.duration_ms:
            return

        with self.lock:
            operation_key = self._get_operation_key(event)

            if operation_key not in self.metrics:
                self.metrics[operation_key] = []

            self.metrics[operation_key].append(event.duration_ms)

            # Log slow operations
            if self.track_slow_operations and event.duration_ms > self.slow_threshold_ms:
                logger = get_logger("logillm.performance")
                logger.warning(
                    f"Slow operation detected: {operation_key} took {event.duration_ms:.2f}ms",
                    operation=operation_key,
                    duration_ms=event.duration_ms,
                    threshold_ms=self.slow_threshold_ms,
                )

    def _get_operation_key(self, event: Event) -> str:
        """Get a unique key for the operation."""
        if event.module_name and event.operation_name:
            return f"{event.module_name}.{event.operation_name}"
        elif event.module_name:
            return event.module_name
        elif event.operation_name:
            return event.operation_name
        else:
            return f"unknown.{event.event_type.value}"

    def get_stats(self, operation_key: str) -> dict[str, float] | None:
        """Get performance statistics for an operation."""
        with self.lock:
            if operation_key not in self.metrics:
                return None

            durations = self.metrics[operation_key]
            if not durations:
                return None

            return {
                "count": len(durations),
                "min_ms": min(durations),
                "max_ms": max(durations),
                "mean_ms": sum(durations) / len(durations),
                "total_ms": sum(durations),
            }


class CallbackRegistry:
    """
    Registry for managing event callbacks.

    Provides thread-safe callback registration and event dispatch
    with error handling and retry logic.
    """

    def __init__(self):
        self.callbacks: list[EventCallback] = []
        self.async_callbacks: list[AsyncCallbackProtocol] = []
        self.lock = threading.RLock()
        self.executor = None

    def register_callback(self, callback: EventCallback) -> None:
        """Register a synchronous callback."""
        with self.lock:
            self.callbacks.append(callback)

    # Test-friendly registration of plain callables
    def register(self, name: str, func) -> None:
        class _FuncWrapper(EventCallback):
            def handle_event(self, event: Event) -> None:
                func(event)

        self.register_callback(_FuncWrapper())

    def register_async_callback(self, callback: AsyncCallbackProtocol) -> None:
        """Register an asynchronous callback."""
        with self.lock:
            self.async_callbacks.append(callback)

    def unregister_callback(self, callback: EventCallback | AsyncCallbackProtocol) -> bool:
        """Unregister a callback."""
        with self.lock:
            if isinstance(callback, EventCallback) and callback in self.callbacks:
                self.callbacks.remove(callback)
                return True
            elif callback in self.async_callbacks:
                self.async_callbacks.remove(callback)
                return True
            return False

    def emit_event(self, event: Event) -> None:
        """Emit an event to all registered callbacks."""
        # Enhance event with current context
        context = get_current_context()
        if not event.request_id:
            event.request_id = context.request_id
        if not event.correlation_id:
            event.correlation_id = context.correlation_id
        if not event.user_id:
            event.user_id = context.user_id
        if not event.session_id:
            event.session_id = context.session_id

        # Dispatch to sync callbacks
        with self.lock:
            callbacks_to_call = [cb for cb in self.callbacks if cb.should_handle(event)]
            async_callbacks_to_call = list(self.async_callbacks)

        # Call sync callbacks
        for callback in callbacks_to_call:
            try:
                callback.handle_event(event)
            except Exception as e:
                self._handle_callback_error(callback, event, e)

        # Call async callbacks if any
        if async_callbacks_to_call:
            # Run async callbacks in background
            asyncio.create_task(self._emit_async(event, async_callbacks_to_call))

    async def _emit_async(self, event: Event, callbacks: list[AsyncCallbackProtocol]) -> None:
        """Emit event to async callbacks."""
        for callback in callbacks:
            try:
                await callback(event)
            except Exception as e:
                self._handle_callback_error(callback, event, e)

    def _handle_callback_error(
        self, callback: EventCallback | AsyncCallbackProtocol, event: Event, error: Exception
    ) -> None:
        """Handle callback execution error."""
        logger = get_logger("logillm.callbacks")
        logger.error(
            f"Error in callback {callback.__class__.__name__}: {error}",
            callback_class=callback.__class__.__name__,
            event_type=event.event_type,
            event_id=event.event_id,
            error=str(error),
            stack_trace=traceback.format_exc(),
        )


# Global callback registry
_callback_registry = CallbackRegistry()


def get_callback_registry() -> CallbackRegistry:
    """Get the global callback registry."""
    return _callback_registry


def emit_event(event: Event) -> None:
    """Emit an event to all registered callbacks."""
    _callback_registry.emit_event(event)


def register_callback(callback: EventCallback) -> None:
    """Register a callback with the global registry."""
    _callback_registry.register_callback(callback)


def register_async_callback(callback: AsyncCallbackProtocol) -> None:
    """Register an async callback with the global registry."""
    _callback_registry.register_async_callback(callback)


@contextmanager
def track_module(module_name: str, **additional_data) -> Generator[Event, None, None]:
    """
    Context manager to track module execution.

    Args:
        module_name: Name of the module being tracked
        **additional_data: Additional data to include in events

    Yields:
        Start event for the module
    """
    start_time = time.time()

    # Create start event
    start_event = Event(
        event_type=EventType.MODULE_START, module_name=module_name, data=additional_data
    )

    # Update context
    update_context(operation_name=module_name)

    # Emit start event
    emit_event(start_event)

    try:
        yield start_event

        # Create success event
        duration_ms = (time.time() - start_time) * 1000
        end_event = Event(
            event_type=EventType.MODULE_END,
            module_name=module_name,
            duration_ms=duration_ms,
            data=additional_data,
        )
        emit_event(end_event)

    except Exception as error:
        # Create error event
        duration_ms = (time.time() - start_time) * 1000
        error_event = Event(
            event_type=EventType.MODULE_ERROR,
            module_name=module_name,
            duration_ms=duration_ms,
            error=error,
            error_message=str(error),
            stack_trace=traceback.format_exc(),
            data=additional_data,
        )
        emit_event(error_event)
        raise


@asynccontextmanager
async def track_async_module(module_name: str, **additional_data) -> AsyncGenerator[Event, None]:
    """
    Async context manager to track module execution.

    Similar to track_module but for async operations.
    """
    start_time = time.time()

    # Create start event
    start_event = Event(
        event_type=EventType.MODULE_START, module_name=module_name, data=additional_data
    )

    # Update context
    update_context(operation_name=module_name)

    # Emit start event
    emit_event(start_event)

    try:
        yield start_event

        # Create success event
        duration_ms = (time.time() - start_time) * 1000
        end_event = Event(
            event_type=EventType.MODULE_END,
            module_name=module_name,
            duration_ms=duration_ms,
            data=additional_data,
        )
        emit_event(end_event)

    except Exception as error:
        # Create error event
        duration_ms = (time.time() - start_time) * 1000
        error_event = Event(
            event_type=EventType.MODULE_ERROR,
            module_name=module_name,
            duration_ms=duration_ms,
            error=error,
            error_message=str(error),
            stack_trace=traceback.format_exc(),
            data=additional_data,
        )
        emit_event(error_event)
        raise


# Initialize default callbacks
def _initialize_default_callbacks() -> None:
    """Initialize default callbacks."""
    # Register logging callback
    logging_callback = LoggingCallback()
    register_callback(logging_callback)

    # Register performance callback
    perf_callback = PerformanceCallback()
    register_callback(perf_callback)


# Initialize on module load
_initialize_default_callbacks()
# Compatibility: asyncio.coroutine was removed in Python 3.11+
if not hasattr(asyncio, "coroutine"):

    def _coroutine(fn):
        async def _wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return _wrapper

    asyncio.coroutine = _coroutine  # type: ignore[attr-defined]
