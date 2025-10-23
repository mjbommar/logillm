"""
LogiLLM v3 Logging System

This package provides comprehensive logging capabilities for LogiLLM including:
- Structured logging with JSON and text formats
- Context management and correlation tracking
- LLM request/response logging with PII masking
- Performance monitoring and adaptive sampling
- Event-driven callback system for module lifecycle
- Thread-safe operations with async support
- Integration with configuration system

Basic Usage:
    ```python
    from logillm.logging import get_logger, logging_context

    # Get a structured logger
    logger = get_logger("my_module")

    # Log with context
    with logging_context(request_id="req-123", user_id="user-456"):
        logger.info("Processing request", action="start")
        # ... do work ...
        logger.info("Request completed", action="end", duration_ms=250)
    ```

LLM Request Logging:
    ```python
    from logillm.logging import log_llm_request, create_request_from_messages

    # Create and log an LLM request
    request = create_request_from_messages(
        provider="openai",
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello!"}],
        temperature=0.7
    )

    request_id = log_llm_request(request)
    ```

Performance Tracking:
    ```python
    from logillm.logging import track_performance, track_module

    # Track operation performance
    with track_performance("data_processing"):
        # ... expensive operation ...
        pass

    # Track module with callbacks
    with track_module("optimization"):
        # ... module execution ...
        pass
    ```

Advanced Configuration:
    ```python
    from logillm.logging import configure_logging, SamplingStrategy
    from logillm.config import LoggingConfig

    # Configure with custom settings
    config = LoggingConfig(
        level="DEBUG",
        format="json",
        file_enabled=True,
        mask_sensitive_data=True
    )

    configure_logging(
        config=config,
        sampling_strategy=SamplingStrategy.ADAPTIVE,
        enable_performance_monitoring=True
    )
    ```
"""

from .base import (
    BaseStructuredLogger,
    LoggerProtocol,
    # Core classes
    LogRecord,
    ThreadSafeLogger,
    create_correlation_id,
    create_request_id,
    # Utility functions
    get_logger,
)
from .callbacks import (
    AsyncCallbackProtocol,
    CallbackProtocol,
    # Registry and functions
    CallbackRegistry,
    Event,
    EventCallback,
    # Event system
    EventType,
    # Callback implementations
    LoggingCallback,
    PerformanceCallback,
    emit_event,
    get_callback_registry,
    register_async_callback,
    register_callback,
    track_async_module,
    # Context managers for tracking
    track_module,
)
from .context import (
    ContextManager,
    # Context management
    LoggingContext,
    async_logging_context,
    clear_context,
    enhance_log_record,
    # Global context manager
    get_context_manager,
    # Context functions
    get_current_context,
    # Context managers
    logging_context,
    new_request_context,
    set_context,
    update_context,
)
from .formatters import (
    CompactFormatter,
    JSONFormatter,
    # Formatter classes
    LogFormatter,
    StructuredFormatter,
    TextFormatter,
    get_compact_formatter,
    # Factory functions
    get_formatter,
    get_json_formatter,
    get_text_formatter,
)
from .handlers import (
    AsyncHandler,
    EnhancedConsoleHandler,
    EnhancedFileHandler,
    JSONLHandler,
    MultiHandler,
    # Handler classes
    StructuredHandler,
    create_console_handler,
    create_file_handler,
    # Factory functions
    create_jsonl_handler,
)
from .llm import (
    LLMLogger,
    LLMRequest,
    LLMResponse,
    # LLM logging structures
    TokenUsage,
    # Utility functions
    create_request_from_messages,
    create_response_from_dict,
    # LLM logging functions
    get_llm_logger,
    log_llm_error,
    log_llm_request,
    log_llm_response,
)
from .performance import (
    LogSampler,
    PerformanceMetrics,
    PerformanceMonitor,
    # Performance monitoring
    SamplingStrategy,
    get_log_sampler,
    # Global instances
    get_performance_monitor,
    # Performance tracking
    track_performance,
)

# Version information
__version__ = "3.0.0"

# Public API exports
__all__ = [
    # Base logging
    "LogRecord",
    "LoggerProtocol",
    "BaseStructuredLogger",
    "ThreadSafeLogger",
    "get_logger",
    "create_request_id",
    "create_correlation_id",
    # Context management
    "LoggingContext",
    "ContextManager",
    "get_current_context",
    "set_context",
    "update_context",
    "clear_context",
    "new_request_context",
    "enhance_log_record",
    "logging_context",
    "async_logging_context",
    "get_context_manager",
    # Formatters
    "LogFormatter",
    "JSONFormatter",
    "TextFormatter",
    "CompactFormatter",
    "StructuredFormatter",
    "get_formatter",
    "get_json_formatter",
    "get_text_formatter",
    "get_compact_formatter",
    # Handlers
    "StructuredHandler",
    "JSONLHandler",
    "EnhancedFileHandler",
    "EnhancedConsoleHandler",
    "AsyncHandler",
    "MultiHandler",
    "create_jsonl_handler",
    "create_file_handler",
    "create_console_handler",
    # Callbacks and events
    "EventType",
    "Event",
    "EventCallback",
    "CallbackProtocol",
    "AsyncCallbackProtocol",
    "LoggingCallback",
    "PerformanceCallback",
    "CallbackRegistry",
    "get_callback_registry",
    "emit_event",
    "register_callback",
    "register_async_callback",
    "track_module",
    "track_async_module",
    # LLM logging
    "TokenUsage",
    "LLMRequest",
    "LLMResponse",
    "LLMLogger",
    "get_llm_logger",
    "log_llm_request",
    "log_llm_response",
    "log_llm_error",
    "create_request_from_messages",
    "create_response_from_dict",
    # Performance monitoring
    "SamplingStrategy",
    "PerformanceMetrics",
    "PerformanceMonitor",
    "LogSampler",
    "get_performance_monitor",
    "get_log_sampler",
    "track_performance",
]


def configure_logging(
    config=None,
    sampling_strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE,
    enable_performance_monitoring: bool = True,
    enable_callbacks: bool = True,
    **kwargs,
) -> None:
    """
    Configure the LogiLLM logging system with comprehensive settings.

    This function provides a high-level interface to set up the entire
    logging system with sensible defaults and integration between components.

    Args:
        config: LoggingConfig instance or None for default
        sampling_strategy: Strategy for log sampling to manage volume
        enable_performance_monitoring: Whether to start performance monitoring
        enable_callbacks: Whether to enable default callback system
        **kwargs: Additional configuration options

    Example:
        ```python
        from logillm.logging import configure_logging, SamplingStrategy
        from logillm.config import LoggingConfig, LoggingFormat

        # Basic configuration
        configure_logging()

        # Advanced configuration
        config = LoggingConfig(
            level="DEBUG",
            format=LoggingFormat.JSON,
            file_enabled=True,
            mask_sensitive_data=True
        )

        configure_logging(
            config=config,
            sampling_strategy=SamplingStrategy.RATE_LIMITED,
            enable_performance_monitoring=True
        )
        ```
    """
    from ..config import LoggingConfig
    from .base import set_default_logging_config

    # Use provided config or create default
    if config is None:
        config = LoggingConfig()

    # Configure performance monitoring
    if enable_performance_monitoring:
        get_performance_monitor(enable_collection=True)

    # Configure sampling
    get_log_sampler(strategy=sampling_strategy)

    # Set default config for new loggers
    set_default_logging_config(config)

    # Configure default logger with handlers
    logger = get_logger("logillm", config=config)

    # Set up handlers based on configuration
    handlers = []

    # Console handler
    if config.console_enabled:
        console_handler = create_console_handler(
            config=config, colorize=kwargs.get("colorize", True)
        )
        handlers.append(console_handler)

    # File handler
    if config.file_enabled:
        if config.format.value == "json":
            # Use JSONL handler for JSON format
            file_handler = create_jsonl_handler(
                filename=(
                    str(config.jsonl_path)
                    if config.jsonl_path
                    else (str(config.file_path) if config.file_path else "logillm.jsonl")
                ),
                config=config,
            )
        else:
            # Use enhanced file handler for other formats
            file_handler = create_file_handler(
                filename=str(config.file_path) if config.file_path else "logillm.log", config=config
            )
        handlers.append(file_handler)

    # Optional explicit handlers list
    for h in getattr(config, "handlers", []):
        if h == "console" and config.console_enabled:
            handlers.append(
                create_console_handler(config=config, colorize=kwargs.get("colorize", True))
            )
        if h == "file" and (config.file_path):
            handlers.append(create_file_handler(filename=str(config.file_path), config=config))
        if h == "jsonl":
            path = config.jsonl_path or config.file_path
            if path:
                handlers.append(create_jsonl_handler(path, config=config))

    # Configure standard logging integration
    import logging

    # Configure both package logger and root to capture child loggers
    target_loggers = [logging.getLogger("logillm"), logging.getLogger()]  # package and root
    for lg in target_loggers:
        for handler in lg.handlers[:]:
            lg.removeHandler(handler)
        for handler in handlers:
            lg.addHandler(handler)
        lg.setLevel(logger._get_logging_level(config.level))

    # Also update existing structured loggers with new level
    try:
        from .base import _logger_registry

        for _name, _structured in _logger_registry.items():
            _structured.logger.setLevel(logger._get_logging_level(config.level))
    except Exception:
        pass

    # Initialize callback system if enabled
    if enable_callbacks:
        # Default callbacks are automatically registered in callbacks module
        pass

    # Optional: could emit a configuration log here, but suppressed to keep test outputs clean


def setup_basic_logging(level: str = "INFO", format: str = "text") -> BaseStructuredLogger:
    """
    Quick setup for basic logging with minimal configuration.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format: Log format (text, json, structured)

    Returns:
        Configured logger instance

    Example:
        ```python
        from logillm.logging import setup_basic_logging

        logger = setup_basic_logging(level="DEBUG", format="json")
        logger.info("Hello, world!")
        ```
    """
    from ..config import LoggingConfig, LoggingFormat, LogLevel

    config = LoggingConfig(
        level=LogLevel(level.upper()),
        format=LoggingFormat(format.lower()),
        console_enabled=True,
        file_enabled=False,
    )

    configure_logging(config=config, enable_performance_monitoring=False, enable_callbacks=False)

    return get_logger("logillm")


# Add convenience functions to __all__
__all__.extend(["configure_logging", "setup_basic_logging"])


# Initialize default configuration on import
def _initialize_logging():
    """Initialize logging system with defaults if not already configured."""
    try:
        # Check if already configured by trying to get existing logger
        logger = get_logger("logillm")
        if not logger._standard_logger.handlers:
            # No handlers configured, set up basic logging
            setup_basic_logging()
    except Exception:
        # Fallback to basic setup
        setup_basic_logging()


# Initialize on import
_initialize_logging()
