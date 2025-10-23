"""
Base logger classes and structured logging utilities for LogiLLM v3.

This module provides the foundation for structured logging including:
- Base logger classes with structured data support
- Thread-safe logging operations
- Integration with configuration system
- Context-aware logging
- Performance-optimized logging
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..config import LoggingConfig, LogLevel


# Lightweight indirection to avoid circular import while keeping a patchable name
def enhance_log_record(record):  # type: ignore[override]
    from .context import enhance_log_record as _enhance

    return _enhance(record)


@dataclass
class LogRecord:
    """Enhanced log record with structured data and context."""

    timestamp: float = field(default_factory=time.time)
    level: str = "INFO"
    message: str = ""
    logger_name: str = "logillm"
    module: str = ""
    function: str = ""
    line_number: int | None = None

    # Context information
    request_id: str | None = None
    correlation_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None

    # Structured data
    data: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    # Performance metrics
    duration_ms: float | None = None
    memory_mb: float | None = None
    cpu_percent: float | None = None

    # Error information
    exception: Exception | None = None
    stack_trace: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert log record to dictionary for serialization."""
        result = {
            "timestamp": self.timestamp,
            "level": self.level,
            "message": self.message,
            "logger_name": self.logger_name,
            "module": self.module,
            "function": self.function,
        }

        if self.line_number:
            result["line_number"] = self.line_number

        # Add context if available
        if self.request_id:
            result["request_id"] = self.request_id
        if self.correlation_id:
            result["correlation_id"] = self.correlation_id
        if self.user_id:
            result["user_id"] = self.user_id
        if self.session_id:
            result["session_id"] = self.session_id

        # Add structured data and tags (always include keys)
        result["data"] = self.data or {}
        result["tags"] = list(self.tags or [])

        # Add performance metrics
        if self.duration_ms is not None:
            result["duration_ms"] = self.duration_ms
        if self.memory_mb is not None:
            result["memory_mb"] = self.memory_mb
        if self.cpu_percent is not None:
            result["cpu_percent"] = self.cpu_percent

        # Add error information
        if self.exception:
            result["exception"] = str(self.exception)
            result["exception_type"] = type(self.exception).__name__
        if self.stack_trace:
            result["stack_trace"] = self.stack_trace

        return result


class LoggerProtocol(ABC):
    """Protocol for structured loggers."""

    @abstractmethod
    def log(self, record: LogRecord) -> None:
        """Log a structured record."""
        pass

    @abstractmethod
    def is_enabled_for(self, level: str | LogLevel) -> bool:
        """Check if logging is enabled for a given level."""
        pass


class BaseStructuredLogger(LoggerProtocol):
    """
    Base class for structured loggers with context support.

    This logger provides:
    - Structured logging with LogRecord objects
    - Thread-safe operations
    - Context propagation
    - Performance tracking
    - Integration with standard logging
    """

    def __init__(
        self,
        name: str,
        config: LoggingConfig | None = None,
        standard_logger: logging.Logger | None = None,
    ):
        self.name = name
        self.config = config or LoggingConfig()
        self._standard_logger = standard_logger or logging.getLogger(name)
        self._lock = threading.RLock()

        # Configure standard logger if not already configured
        if not self._standard_logger.handlers:
            self._setup_standard_logger()

    def _setup_standard_logger(self) -> None:
        """Set up the standard Python logger."""
        self._standard_logger.setLevel(self._get_logging_level(self.config.level))

        # Add a basic handler if none exists
        if not self._standard_logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            self._standard_logger.addHandler(handler)

    def _get_logging_level(self, level: LogLevel) -> int:
        """Convert LogLevel enum to standard logging level."""
        level_map = {
            LogLevel.DEBUG: logging.DEBUG,
            LogLevel.INFO: logging.INFO,
            LogLevel.WARNING: logging.WARNING,
            LogLevel.ERROR: logging.ERROR,
            LogLevel.CRITICAL: logging.CRITICAL,
        }
        return level_map.get(level, logging.INFO)

    def is_enabled_for(self, level: str | LogLevel) -> bool:
        """Check if logging is enabled for a given level."""
        if isinstance(level, str):
            level = LogLevel(level.upper())

        current_level = self.config.level
        level_values = {
            LogLevel.DEBUG: 10,
            LogLevel.INFO: 20,
            LogLevel.WARNING: 30,
            LogLevel.ERROR: 40,
            LogLevel.CRITICAL: 50,
        }

        return level_values[level] >= level_values[current_level]

    def log(self, record: LogRecord) -> None:
        """Log a structured record."""
        if not self.is_enabled_for(record.level):
            return

        with self._lock:
            self._process_record(record)

    def _process_record(self, record: LogRecord) -> None:
        """Process and emit a log record."""
        # Update record with logger information
        record.logger_name = self.name

        # Enhance record with current context
        record = enhance_log_record(record)

        # Emit to standard logger for backward compatibility
        std_level = self._get_logging_level(LogLevel(record.level))
        # Exclude reserved LogRecord fields from extra to avoid conflicts
        extra_dict = record.to_dict()
        reserved_fields = {
            "message",
            "msg",
            "args",
            "created",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "thread",
            "threadName",
            "exc_info",
            "exc_text",
            "stack_info",
        }
        safe_extra = {k: v for k, v in extra_dict.items() if k not in reserved_fields}
        self._standard_logger.log(std_level, record.message, extra=safe_extra)

    def debug(self, message: str, **kwargs) -> None:
        """Log a debug message."""
        self._log_with_level("DEBUG", message, **kwargs)

    def info(self, message: str, **kwargs) -> None:
        """Log an info message."""
        self._log_with_level("INFO", message, **kwargs)

    def warning(self, message: str, **kwargs) -> None:
        """Log a warning message."""
        self._log_with_level("WARNING", message, **kwargs)

    def error(self, message: str, **kwargs) -> None:
        """Log an error message."""
        self._log_with_level("ERROR", message, **kwargs)

    def critical(self, message: str, **kwargs) -> None:
        """Log a critical message."""
        self._log_with_level("CRITICAL", message, **kwargs)

    def _log_with_level(self, level: str, message: str, **kwargs) -> None:
        """Helper to create and log a record with specified level."""
        # Separate known LogRecord fields from extra data
        known_fields = set(LogRecord.__dataclass_fields__.keys())
        base_kwargs = {k: v for k, v in kwargs.items() if k in known_fields}
        extras = {k: v for k, v in kwargs.items() if k not in known_fields}

        # Merge extras into data and also set as attributes for convenience
        data = base_kwargs.get("data", {}) or {}
        if extras:
            data.update(extras)
        base_kwargs["data"] = data

        record = LogRecord(level=level, message=message, **base_kwargs)
        for k, v in extras.items():
            try:
                setattr(record, k, v)
            except Exception:
                pass
        self.log(record)

    @property
    def logger(self):
        """Expose underlying standard logger for integration tests."""
        return self._standard_logger


class ThreadSafeLogger(BaseStructuredLogger):
    """Thread-safe structured logger with enhanced concurrency support."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._thread_local = threading.local()

    def set_context(self, **context) -> None:
        """Set thread-local context for all subsequent log calls."""
        if not hasattr(self._thread_local, "context"):
            self._thread_local.context = {}
        self._thread_local.context.update(context)

    def clear_context(self) -> None:
        """Clear thread-local context."""
        self._thread_local.context = {}

    def get_context(self) -> dict[str, Any]:
        """Get current thread-local context."""
        return getattr(self._thread_local, "context", {})

    def _process_record(self, record: LogRecord) -> None:
        """Process record with thread-local context."""
        # Merge thread-local context
        context = self.get_context()
        if context:
            if "request_id" in context and not record.request_id:
                record.request_id = context["request_id"]
            if "correlation_id" in context and not record.correlation_id:
                record.correlation_id = context["correlation_id"]
            if "user_id" in context and not record.user_id:
                record.user_id = context["user_id"]
            if "session_id" in context and not record.session_id:
                record.session_id = context["session_id"]

        super()._process_record(record)


# Global logger registry
_logger_registry: dict[str, BaseStructuredLogger] = {}
_registry_lock = threading.RLock()
_default_logging_config: LoggingConfig | None = None


def get_logger(
    name: str, config: LoggingConfig | None = None, thread_safe: bool = True
) -> BaseStructuredLogger:
    """
    Get or create a structured logger.

    Args:
        name: Logger name
        config: Logging configuration (uses default if None)
        thread_safe: Whether to create a thread-safe logger

    Returns:
        Configured structured logger
    """
    with _registry_lock:
        if name not in _logger_registry:
            logger_class = ThreadSafeLogger if thread_safe else BaseStructuredLogger
            cfg = config or _default_logging_config or LoggingConfig()
            _logger_registry[name] = logger_class(name, cfg)
        return _logger_registry[name]


def set_default_logging_config(config: LoggingConfig) -> None:
    """Set default logging config used for new loggers."""
    global _default_logging_config
    _default_logging_config = config


def create_request_id() -> str:
    """Generate a unique request ID."""
    return str(uuid4())


def create_correlation_id() -> str:
    """Generate a unique correlation ID."""
    return str(uuid4())
