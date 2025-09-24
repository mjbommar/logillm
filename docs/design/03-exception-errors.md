# Exception Hierarchy and Error Handling: Requirements and Design

## Document Version
- **Version**: 1.0.0
- **Date**: 2025-09-23
- **Status**: Draft

## Executive Summary

This document defines the requirements and design for LogiLLM v5's exception hierarchy and error handling system, synthesized from comprehensive research across DSPy and LogiLLM v1-v4. The proposed design combines rich context preservation, progressive validation strategies, intelligent retry mechanisms, and seamless Pydantic AI integration to create a production-ready error handling system that treats errors as data while maintaining system resilience.

## 1. Requirements

### 1.1 Functional Requirements

#### Core Exception Capabilities
- **FR-1.1**: Comprehensive exception hierarchy with clear inheritance and categorization
- **FR-1.2**: Rich context preservation including adapter names, signatures, raw responses, and execution state
- **FR-1.3**: Progressive validation with multiple fallback strategies and automatic error recovery
- **FR-1.4**: Pydantic AI compatibility with ModelRetry exception and tool control flow
- **FR-1.5**: Provider-agnostic error translation maintaining vendor-specific information
- **FR-1.6**: Event-driven error reporting with integration to logging and observability systems

#### Retry and Recovery Mechanisms
- **FR-2.1**: Intelligent retry classification based on error types and provider characteristics
- **FR-2.2**: Configurable retry policies (immediate, linear, exponential) with jitter and backoff
- **FR-2.3**: Provider-specific retry configurations respecting vendor rate limits and constraints
- **FR-2.4**: Circuit breaker patterns for system protection under failure conditions
- **FR-2.5**: Fallback chain execution with graceful degradation strategies
- **FR-2.6**: Context window management with bounded retries and intelligent truncation

#### Error as Data Pattern
- **FR-3.1**: Error integration into execution trajectory for debugging and optimization
- **FR-3.2**: Serializable exceptions for logging, persistence, and analysis
- **FR-3.3**: Tool execution resilience with failures integrated into execution flow
- **FR-3.4**: Prediction object pattern allowing error handling without exceptions
- **FR-3.5**: Custom traceback formatting with configurable depth limits
- **FR-3.6**: Error suggestion generation for common failure scenarios

#### Production Safety
- **FR-4.1**: Zero deprecation warning compliance with modern Python patterns
- **FR-4.2**: Thread-safe error handling with atomic operations
- **FR-4.3**: Secure error handling with PII masking and secret protection
- **FR-4.4**: Budget and rate limit enforcement with proactive protection
- **FR-4.5**: Environment-specific validation rules and constraints
- **FR-4.6**: Correlation ID propagation for distributed tracing

### 1.2 Non-Functional Requirements

#### Performance
- **NFR-1.1**: Error handling overhead must be less than 1% of operation time
- **NFR-1.2**: Exception creation and context gathering must be under 1ms
- **NFR-1.3**: Retry logic must not block other operations
- **NFR-1.4**: Error logging must be asynchronous and non-blocking

#### Reliability
- **NFR-2.1**: Error handling failures must not crash the application
- **NFR-2.2**: Retry mechanisms must prevent cascading failures
- **NFR-2.3**: Error recovery must be atomic (all-or-nothing)
- **NFR-2.4**: Exception state must be consistent across async boundaries

#### Usability
- **NFR-3.1**: Clear, actionable error messages with specific guidance
- **NFR-3.2**: Rich debugging information without exposing sensitive data
- **NFR-3.3**: IDE-friendly with full type hints and autocomplete
- **NFR-3.4**: Fluent API for adding context and suggestions

#### Security
- **NFR-4.1**: Automatic PII masking in error messages and logs
- **NFR-4.2**: Secret protection in exception serialization
- **NFR-4.3**: Audit trail for security-critical errors
- **NFR-4.4**: Environment-specific error exposure controls

### 1.3 Constraints

- Must integrate with Pydantic AI ModelRetry exception pattern
- Must support Python 3.10+ with modern exception handling (ExceptionGroup)
- Must integrate with configuration system from docs/design/01-configuration.md
- Must integrate with logging system from docs/design/02-logging.md
- Must maintain zero deprecation warnings
- Must support async operations throughout

## 2. Design

### 2.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                 Application Layer                        │
│        (User code with error handling)                   │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│              Exception Hierarchy                          │
│   - LogiLLMError (base with rich context)                 │
│   - UserError vs RuntimeError distinction                 │
│   - Provider, Adapter, Module, Tool exceptions            │
│   - Pydantic AI compatibility layer                       │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│           Error Context and Enrichment                    │
│   - Rich context preservation                             │
│   - Suggestion generation                                 │
│   - PII masking and secret protection                     │
│   - Correlation ID propagation                            │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│            Retry and Recovery Engine                      │
│   - Intelligent retry classification                      │
│   - Provider-specific policies                            │
│   - Circuit breaker patterns                              │
│   - Fallback chain execution                              │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│           Event Integration Layer                         │
│   - Error event emission                                  │
│   - Logging system integration                            │
│   - Observability hooks                                   │
│   - Configuration-driven policies                         │
└────────────────────────────────────────────────────────────┘
```

### 2.2 Core Exception Hierarchy

#### 2.2.1 Base Exception Foundation

```python
from __future__ import annotations

import sys
from typing import Any, Optional, ClassVar
from datetime import datetime, timezone
from contextvars import ContextVar
from enum import Enum

if sys.version_info >= (3, 11):
    from builtins import ExceptionGroup
else:
    from exceptiongroup import ExceptionGroup

# Context variables for async support
correlation_id_var: ContextVar[str | None] = ContextVar('correlation_id', default=None)
request_id_var: ContextVar[str | None] = ContextVar('request_id', default=None)

class ErrorSeverity(str, Enum):
    """Error severity levels"""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

class ErrorCategory(str, Enum):
    """Error categorization for handling"""
    USER_ERROR = "user_error"          # Development-time errors
    PROVIDER_ERROR = "provider_error"  # LLM provider issues
    ADAPTER_ERROR = "adapter_error"    # Format/parsing issues
    MODULE_ERROR = "module_error"      # Execution logic errors
    TOOL_ERROR = "tool_error"          # Tool execution issues
    SYSTEM_ERROR = "system_error"      # Infrastructure errors
    OPTIMIZATION_ERROR = "optimization_error"  # Optimization failures

class LogiLLMError(Exception):
    """Base exception for all LogiLLM errors with enhanced context.

    Provides rich error information including context data, suggestions for
    resolution, correlation tracking, and whether the error is potentially
    recoverable.

    Args:
        message: Human-readable error message.
        context: Additional context about the error.
        suggestions: List of suggested fixes or next steps.
        recoverable: Whether the error might be recoverable with retry.
        severity: Error severity level.
        category: Error category for handling.

    Examples:
        >>> raise LogiLLMError(
        ...     "Connection failed",
        ...     context={"host": "api.openai.com", "timeout": 30},
        ...     suggestions=["Check network connection", "Increase timeout"],
        ...     recoverable=True,
        ...     severity=ErrorSeverity.ERROR,
        ...     category=ErrorCategory.PROVIDER_ERROR
        ... )
    """

    # Class-level configuration
    _auto_mask_secrets: ClassVar[bool] = True
    _max_context_size: ClassVar[int] = 10000
    _secret_patterns: ClassVar[list[str]] = [
        r'(api[_-]?key|token|secret|password)["\s]*[:=]["\s]*([a-zA-Z0-9_-]+)',
        r'bearer\s+([a-zA-Z0-9_-]+)',
        r'sk-[a-zA-Z0-9]{48,}',  # OpenAI pattern
    ]

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        suggestions: list[str] | None = None,
        recoverable: bool = True,
        severity: ErrorSeverity = ErrorSeverity.ERROR,
        category: ErrorCategory = ErrorCategory.SYSTEM_ERROR,
        correlation_id: str | None = None,
        parent_error: Exception | None = None,
    ) -> None:
        """Initialize exception with enhanced error information."""
        super().__init__(message)
        self.message = message
        self.context = self._clean_context(context or {})
        self.suggestions = suggestions or []
        self.recoverable = recoverable
        self.severity = severity
        self.category = category
        self.timestamp = datetime.now(timezone.utc)
        self.correlation_id = correlation_id or correlation_id_var.get()
        self.request_id = request_id_var.get()
        self.parent_error = parent_error

        # Track error chain depth
        self.error_depth = 1
        if parent_error and hasattr(parent_error, 'error_depth'):
            self.error_depth = parent_error.error_depth + 1

    def _clean_context(self, context: dict[str, Any]) -> dict[str, Any]:
        """Clean context to remove secrets and limit size."""
        if not self._auto_mask_secrets:
            return context

        cleaned = {}
        for key, value in context.items():
            if isinstance(value, str):
                cleaned[key] = self._mask_secrets(value)
            elif isinstance(value, dict):
                cleaned[key] = self._clean_context(value)
            elif isinstance(value, list):
                cleaned[key] = [
                    self._mask_secrets(item) if isinstance(item, str) else item
                    for item in value
                ]
            else:
                cleaned[key] = value

        # Limit context size
        context_str = str(cleaned)
        if len(context_str) > self._max_context_size:
            cleaned['_truncated'] = True
            cleaned['_original_size'] = len(context_str)

        return cleaned

    def _mask_secrets(self, text: str) -> str:
        """Mask secrets in text using regex patterns."""
        import re
        for pattern in self._secret_patterns:
            text = re.sub(pattern, r'\1=***MASKED***', text, flags=re.IGNORECASE)
        return text

    def __str__(self) -> str:
        """Enhanced string representation with context and suggestions."""
        parts = [self.message]

        if self.context:
            context_items = []
            for k, v in self.context.items():
                if k.startswith('_'):
                    continue
                context_items.append(f"{k}={v!r}")
            if context_items:
                parts.append(f"Context: {', '.join(context_items)}")

        if self.suggestions:
            parts.append(f"Suggestions: {'; '.join(self.suggestions)}")

        if not self.recoverable:
            parts.append("(Non-recoverable)")

        if self.correlation_id:
            parts.append(f"ID: {self.correlation_id}")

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
            "severity": self.severity.value,
            "category": self.category.value,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "request_id": self.request_id,
            "error_depth": self.error_depth,
            "parent_error": self.parent_error.__class__.__name__ if self.parent_error else None,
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
        self.context.update(self._clean_context(kwargs))
        return self

    def with_suggestions(self, *suggestions: str) -> LogiLLMError:
        """Add suggestions to the exception.

        Args:
            *suggestions: Suggestion strings.

        Returns:
            Self for chaining.
        """
        self.suggestions.extend(suggestions)
        return self

    def chain_from(self, parent: Exception) -> LogiLLMError:
        """Chain this exception from a parent exception.

        Args:
            parent: Parent exception to chain from.

        Returns:
            Self for chaining.
        """
        self.parent_error = parent
        if hasattr(parent, 'error_depth'):
            self.error_depth = parent.error_depth + 1
        if hasattr(parent, 'correlation_id') and parent.correlation_id:
            self.correlation_id = parent.correlation_id
        return self
```

#### 2.2.2 Specialized Exception Classes

```python
class UserError(LogiLLMError):
    """Error caused by incorrect usage (development-time errors).

    These are errors that should be fixed by the developer, not handled
    at runtime. Examples include configuration errors, invalid signatures,
    or incorrect API usage.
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
            severity=ErrorSeverity.ERROR,
            category=ErrorCategory.USER_ERROR,
        )

class LogiLLMRuntimeError(LogiLLMError):
    """Base for errors occurring during execution (runtime errors).

    These are errors that occur during actual LLM operations and may be
    recoverable through retry or fallback strategies.
    """

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        suggestions: list[str] | None = None,
        recoverable: bool = True,
        severity: ErrorSeverity = ErrorSeverity.ERROR,
        category: ErrorCategory = ErrorCategory.SYSTEM_ERROR,
    ) -> None:
        super().__init__(
            message,
            context=context,
            suggestions=suggestions,
            recoverable=recoverable,
            severity=severity,
            category=category,
        )

# Provider Layer Exceptions
class ProviderError(LogiLLMRuntimeError):
    """Base exception for LLM provider errors."""

    def __init__(self, message: str, provider: str, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.PROVIDER_ERROR,
            **kwargs
        )
        self.provider = provider

class ModelHTTPError(ProviderError):
    """HTTP errors from model providers."""

    def __init__(
        self,
        status_code: int,
        provider: str,
        model: str,
        response_body: str | None = None,
        **kwargs
    ):
        message = f"HTTP {status_code} error from {provider} model {model}"
        super().__init__(
            message,
            provider=provider,
            context={
                "status_code": status_code,
                "model": model,
                "response_body": response_body,
            },
            **kwargs
        )
        self.status_code = status_code
        self.model = model

class RateLimitError(ProviderError):
    """Rate limit exceeded for provider."""

    def __init__(
        self,
        provider: str,
        retry_after: float | None = None,
        **kwargs
    ):
        message = f"Rate limit exceeded for {provider}"
        suggestions = ["Wait before retrying", "Reduce request frequency"]
        if retry_after:
            suggestions.append(f"Retry after {retry_after} seconds")

        super().__init__(
            message,
            provider=provider,
            context={"retry_after": retry_after},
            suggestions=suggestions,
            **kwargs
        )
        self.retry_after = retry_after

class QuotaExceededError(ProviderError):
    """Quota or usage limit exceeded."""

    def __init__(self, provider: str, quota_type: str = "tokens", **kwargs):
        super().__init__(
            f"{quota_type.title()} quota exceeded for {provider}",
            provider=provider,
            context={"quota_type": quota_type},
            suggestions=["Check usage limits", "Upgrade plan", "Reduce usage"],
            recoverable=False,
            **kwargs
        )

# Adapter Layer Exceptions
class AdapterError(LogiLLMRuntimeError):
    """Base exception for adapter errors."""

    def __init__(
        self,
        message: str,
        adapter_name: str,
        signature: str | None = None,
        raw_response: str | None = None,
        **kwargs
    ):
        super().__init__(
            message,
            category=ErrorCategory.ADAPTER_ERROR,
            context={
                "adapter_name": adapter_name,
                "signature": signature,
                "raw_response": raw_response,
            },
            **kwargs
        )
        self.adapter_name = adapter_name
        self.signature = signature
        self.raw_response = raw_response

class AdapterParseError(AdapterError):
    """Failed to parse response with adapter."""

    def __init__(
        self,
        adapter_name: str,
        expected_format: str,
        raw_response: str,
        parse_error: Exception | None = None,
        **kwargs
    ):
        message = f"Failed to parse response with {adapter_name} adapter"
        suggestions = [
            f"Check response format matches {expected_format}",
            "Try alternative adapter",
            "Validate signature definition"
        ]

        super().__init__(
            message,
            adapter_name=adapter_name,
            raw_response=raw_response,
            context={
                "expected_format": expected_format,
                "parse_error": str(parse_error) if parse_error else None,
            },
            suggestions=suggestions,
            **kwargs
        )

class SerializationError(LogiLLMRuntimeError):
    """Error during data serialization/deserialization."""

    def __init__(self, message: str, data_type: str, **kwargs):
        super().__init__(
            message,
            context={"data_type": data_type},
            suggestions=["Check data format", "Validate schema"],
            **kwargs
        )

# Tool Control Exceptions (Pydantic AI Compatible)
class ModelRetry(Exception):
    """Request model to retry tool execution.

    Compatible with Pydantic AI ModelRetry exception.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:
        """Enable Pydantic serialization for logging/optimization."""
        try:
            from pydantic_core import core_schema
        except ImportError:
            return {}

        schema = core_schema.typed_dict_schema({
            'message': core_schema.typed_dict_field(core_schema.str_schema()),
            'kind': core_schema.typed_dict_field(core_schema.literal_schema(['model-retry'])),
        })
        return core_schema.no_info_after_validator_function(
            lambda dct: ModelRetry(dct['message']),
            schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda x: {'message': x.message, 'kind': 'model-retry'},
                return_schema=schema,
            ),
        )

class CallDeferred(Exception):
    """Defer tool call execution for later processing."""
    pass

class ApprovalRequired(Exception):
    """Require human approval for tool execution."""

    def __init__(self, tool_name: str, reason: str | None = None) -> None:
        self.tool_name = tool_name
        self.reason = reason
        message = f"Approval required for tool: {tool_name}"
        if reason:
            message += f" ({reason})"
        super().__init__(message)

# System Level Exceptions
class ConfigurationError(UserError):
    """Configuration validation or loading error."""

    def __init__(self, message: str, config_path: str | None = None, **kwargs):
        super().__init__(
            message,
            context={"config_path": config_path},
            suggestions=["Check configuration file", "Validate settings"],
            **kwargs
        )

class OptimizationError(LogiLLMRuntimeError):
    """Error during optimization process."""

    def __init__(
        self,
        message: str,
        optimizer_type: str | None = None,
        trial_id: str | None = None,
        **kwargs
    ):
        super().__init__(
            message,
            category=ErrorCategory.OPTIMIZATION_ERROR,
            context={
                "optimizer_type": optimizer_type,
                "trial_id": trial_id,
            },
            **kwargs
        )

class OperationTimeout(LogiLLMRuntimeError):
    """Operation timed out."""

    def __init__(self, operation: str, timeout: float, **kwargs):
        super().__init__(
            f"Operation '{operation}' timed out after {timeout}s",
            context={"operation": operation, "timeout": timeout},
            suggestions=["Increase timeout", "Check system resources"],
            **kwargs
        )

# Advanced Exception Grouping
class FallbackExceptionGroup(ExceptionGroup):
    """Group of exceptions from fallback attempts."""

    def __init__(self, message: str, exceptions: list[Exception]):
        super().__init__(message, exceptions)
        self.primary_error = exceptions[0] if exceptions else None
        self.fallback_errors = exceptions[1:] if len(exceptions) > 1 else []

    def get_best_error(self) -> Exception:
        """Get the most relevant error for reporting."""
        # Prioritize non-recoverable errors
        for exc in self.exceptions:
            if hasattr(exc, 'recoverable') and not exc.recoverable:
                return exc

        # Then non-timeout errors
        for exc in self.exceptions:
            if not isinstance(exc, OperationTimeout):
                return exc

        # Fall back to first error
        return self.primary_error or Exception("Unknown error")
```

### 2.3 Retry and Recovery Engine

#### 2.3.1 Retry Strategy Framework

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Type
import asyncio
import random
import time

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
    backoff_strategy: str = "exponential"  # "immediate", "linear", "exponential"

class RetryStrategy(ABC):
    """Base class for retry strategies."""

    @abstractmethod
    def should_retry(self, error: Exception, attempt: int) -> bool:
        """Determine if operation should be retried."""
        pass

    @abstractmethod
    def get_delay(self, attempt: int, config: RetryConfig) -> float:
        """Calculate delay before next attempt."""
        pass

class ExponentialBackoffStrategy(RetryStrategy):
    """Exponential backoff with jitter."""

    def should_retry(self, error: Exception, attempt: int) -> bool:
        """Check if error is retryable."""
        if attempt >= 3:  # Default max attempts
            return False

        # Don't retry user errors
        if isinstance(error, UserError):
            return False

        # Don't retry quota errors
        if isinstance(error, QuotaExceededError):
            return False

        # Retry rate limits and timeouts
        if isinstance(error, (RateLimitError, OperationTimeout)):
            return True

        # Retry HTTP 5xx errors
        if isinstance(error, ModelHTTPError):
            return 500 <= error.status_code < 600

        # Default to retrying runtime errors
        return isinstance(error, LogiLLMRuntimeError)

    def get_delay(self, attempt: int, config: RetryConfig) -> float:
        """Calculate exponential backoff delay."""
        base_delay = config.initial_delay * (config.exponential_base ** (attempt - 1))
        delay = min(base_delay, config.max_delay)

        if config.jitter:
            # Add ±25% jitter
            jitter = delay * 0.25 * (2 * random.random() - 1)
            delay += jitter

        return max(0, delay)

class ProviderSpecificRetryStrategy(RetryStrategy):
    """Provider-specific retry strategies."""

    PROVIDER_CONFIGS = {
        "openai": RetryConfig(
            max_attempts=3,
            initial_delay=1.0,
            max_delay=16.0,
            exponential_base=2.0,
        ),
        "anthropic": RetryConfig(
            max_attempts=5,
            initial_delay=0.5,
            max_delay=30.0,
            exponential_base=1.5,
        ),
        "google": RetryConfig(
            max_attempts=3,
            initial_delay=2.0,
            max_delay=60.0,
            exponential_base=3.0,
        ),
    }

    def __init__(self, provider: str):
        self.provider = provider
        self.config = self.PROVIDER_CONFIGS.get(provider, RetryConfig())

    def should_retry(self, error: Exception, attempt: int) -> bool:
        if attempt >= self.config.max_attempts:
            return False

        # Provider-specific logic
        if self.provider == "openai" and isinstance(error, ModelHTTPError):
            # OpenAI specific status codes
            return error.status_code in [429, 500, 502, 503, 504]

        # Fall back to default logic
        return ExponentialBackoffStrategy().should_retry(error, attempt)

    def get_delay(self, attempt: int, config: RetryConfig | None = None) -> float:
        effective_config = config or self.config
        return ExponentialBackoffStrategy().get_delay(attempt, effective_config)

class RetryEngine:
    """Centralized retry coordination."""

    def __init__(self):
        self.strategies: dict[str, RetryStrategy] = {
            "default": ExponentialBackoffStrategy(),
            "aggressive": ProviderSpecificRetryStrategy("openai"),
            "conservative": ProviderSpecificRetryStrategy("anthropic"),
        }

    async def execute_with_retry(
        self,
        operation: Callable,
        strategy_name: str = "default",
        config: RetryConfig | None = None,
        on_retry: Callable[[Exception, int], None] | None = None,
    ) -> Any:
        """Execute operation with retry logic."""
        strategy = self.strategies[strategy_name]
        effective_config = config or RetryConfig()

        last_error = None
        for attempt in range(1, effective_config.max_attempts + 1):
            try:
                if asyncio.iscoroutinefunction(operation):
                    return await operation()
                else:
                    return operation()
            except Exception as error:
                last_error = error

                if not strategy.should_retry(error, attempt):
                    break

                if attempt < effective_config.max_attempts:
                    delay = strategy.get_delay(attempt, effective_config)

                    if on_retry:
                        on_retry(error, attempt)

                    await asyncio.sleep(delay)

        # All retries exhausted
        raise last_error
```

#### 2.3.2 Circuit Breaker Pattern

```python
from enum import Enum
from threading import Lock
from time import time

class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, blocking requests
    HALF_OPEN = "half_open"  # Testing if service recovered

@dataclass
class CircuitBreakerConfig:
    """Circuit breaker configuration."""
    failure_threshold: int = 5
    timeout: float = 60.0
    expected_exception: Type[Exception] = Exception

class CircuitBreaker:
    """Circuit breaker for preventing cascading failures."""

    def __init__(self, config: CircuitBreakerConfig):
        self.config = config
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.lock = Lock()

    def call(self, operation: Callable) -> Any:
        """Execute operation through circuit breaker."""
        with self.lock:
            if self.state == CircuitState.OPEN:
                if time() - self.last_failure_time >= self.config.timeout:
                    self.state = CircuitState.HALF_OPEN
                else:
                    raise OperationTimeout(
                        "Circuit breaker open",
                        self.config.timeout,
                        context={"failure_count": self.failure_count}
                    )

            try:
                result = operation()
                self._on_success()
                return result
            except self.config.expected_exception as error:
                self._on_failure()
                raise

    def _on_success(self):
        """Handle successful operation."""
        self.failure_count = 0
        self.state = CircuitState.CLOSED

    def _on_failure(self):
        """Handle failed operation."""
        self.failure_count += 1
        self.last_failure_time = time()

        if self.failure_count >= self.config.failure_threshold:
            self.state = CircuitState.OPEN
```

### 2.4 Error Context and Enrichment

#### 2.4.1 Context Manager for Error Tracking

```python
from contextvars import ContextVar
from contextlib import contextmanager
from typing import Iterator

# Context variables for error tracking
error_context_var: ContextVar[dict[str, Any]] = ContextVar('error_context', default={})

@contextmanager
def error_context(**context: Any) -> Iterator[dict[str, Any]]:
    """Context manager for adding error context."""
    current_context = error_context_var.get({})
    new_context = {**current_context, **context}
    token = error_context_var.set(new_context)
    try:
        yield new_context
    finally:
        error_context_var.reset(token)

def get_error_context() -> dict[str, Any]:
    """Get current error context."""
    return error_context_var.get({})

def enrich_exception(exc: Exception) -> Exception:
    """Enrich exception with current context."""
    if isinstance(exc, LogiLLMError):
        current_context = get_error_context()
        exc.with_context(**current_context)
    return exc

# Usage example:
# with error_context(operation="predict", model="gpt-4"):
#     try:
#         result = await agent.run("Hello")
#     except Exception as e:
#         raise enrich_exception(e)
```

#### 2.4.2 Automatic Suggestion Generation

```python
class ErrorSuggestionEngine:
    """Generate helpful suggestions for common errors."""

    SUGGESTION_PATTERNS = {
        ModelHTTPError: {
            401: ["Check API key", "Verify authentication"],
            403: ["Check permissions", "Verify account status"],
            429: ["Reduce request rate", "Implement backoff"],
            500: ["Retry request", "Check provider status"],
        },
        AdapterParseError: [
            "Validate response format",
            "Try alternative adapter",
            "Check signature definition",
            "Review prompt instructions",
        ],
        ConfigurationError: [
            "Check configuration file syntax",
            "Validate required fields",
            "Review environment variables",
        ],
        RateLimitError: [
            "Implement exponential backoff",
            "Reduce concurrent requests",
            "Check rate limit quotas",
        ],
    }

    @classmethod
    def generate_suggestions(cls, error: Exception) -> list[str]:
        """Generate suggestions for an error."""
        error_type = type(error)

        # Check for specific patterns
        if error_type in cls.SUGGESTION_PATTERNS:
            patterns = cls.SUGGESTION_PATTERNS[error_type]

            if isinstance(patterns, dict) and hasattr(error, 'status_code'):
                return patterns.get(error.status_code, [])
            elif isinstance(patterns, list):
                return patterns

        # Default suggestions based on error category
        if hasattr(error, 'category'):
            return cls._get_category_suggestions(error.category)

        return ["Check logs for more details", "Contact support if issue persists"]

    @classmethod
    def _get_category_suggestions(cls, category: ErrorCategory) -> list[str]:
        """Get suggestions based on error category."""
        category_suggestions = {
            ErrorCategory.PROVIDER_ERROR: [
                "Check provider status",
                "Verify API credentials",
                "Review rate limits",
            ],
            ErrorCategory.ADAPTER_ERROR: [
                "Validate response format",
                "Check signature definition",
                "Try different adapter",
            ],
            ErrorCategory.USER_ERROR: [
                "Review documentation",
                "Check configuration",
                "Validate input parameters",
            ],
        }
        return category_suggestions.get(category, [])
```

### 2.5 Integration with Configuration and Logging

#### 2.5.1 Configuration Integration

```python
from logillm import config

class ErrorHandlingConfig:
    """Error handling configuration."""

    def __init__(self):
        self.config = config.app.error_handling

    @property
    def mask_secrets(self) -> bool:
        return self.config.mask_secrets

    @property
    def max_context_size(self) -> int:
        return self.config.max_context_size

    @property
    def default_retry_config(self) -> RetryConfig:
        return RetryConfig(
            max_attempts=self.config.retry.max_attempts,
            initial_delay=self.config.retry.initial_delay,
            max_delay=self.config.retry.max_delay,
        )

    @property
    def circuit_breaker_enabled(self) -> bool:
        return self.config.circuit_breaker.enabled

# Update LogiLLMError to use configuration
class LogiLLMError(Exception):
    # ... previous implementation ...

    def __init__(self, *args, **kwargs):
        self._config = ErrorHandlingConfig()
        self._auto_mask_secrets = self._config.mask_secrets
        self._max_context_size = self._config.max_context_size
        super().__init__(*args, **kwargs)
```

#### 2.5.2 Logging Integration

```python
from logillm.logging import Event, EventType
from datetime import datetime, timezone
from contextvars import ContextVar

# Import context variables from logging
correlation_id_var: ContextVar[str | None] = ContextVar('correlation_id', default=None)
request_id_var: ContextVar[str | None] = ContextVar('request_id', default=None)

class ErrorEvent(Event):
    """Error event for logging system."""

    def __init__(self, error: LogiLLMError):
        # Get current context IDs
        context_id = correlation_id_var.get() or error.correlation_id
        parent_context_id = request_id_var.get() or error.request_id

        super().__init__(
            type=EventType.ERROR,
            timestamp=error.timestamp or datetime.now(timezone.utc),
            context_id=context_id,
            parent_context_id=parent_context_id,
            source="error_handler",
            data=error.to_dict(),
            metadata={
                "severity": error.severity.value,
                "category": error.category.value,
                "recoverable": error.recoverable,
            }
        )

def log_error(error: Exception, context: dict[str, Any] | None = None):
    """Log error with structured data."""
    from logillm.logging import get_logger

    logger = get_logger("errors")

    if isinstance(error, LogiLLMError):
        event = ErrorEvent(error)
        logger.emit_event(event)
    else:
        # Convert generic exception to LogiLLMError
        logillm_error = LogiLLMError(
            str(error),
            context=context,
            parent_error=error,
        )
        event = ErrorEvent(logillm_error)
        logger.emit_event(event)
```

### 2.6 Production Safety Features

#### 2.6.1 PII Masking and Secret Protection

```python
import re
from typing import Any

class PIIMasker:
    """Mask personally identifiable information."""

    PII_PATTERNS = {
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
        'api_key': r'(api[_-]?key|token|secret)["\s]*[:=]["\s]*([a-zA-Z0-9_-]+)',
    }

    @classmethod
    def mask_data(cls, data: Any) -> Any:
        """Recursively mask PII in data."""
        if isinstance(data, str):
            return cls._mask_string(data)
        elif isinstance(data, dict):
            return {k: cls.mask_data(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [cls.mask_data(item) for item in data]
        else:
            return data

    @classmethod
    def _mask_string(cls, text: str) -> str:
        """Mask PII patterns in text."""
        for pattern_name, pattern in cls.PII_PATTERNS.items():
            text = re.sub(pattern, f'***{pattern_name.upper()}***', text, flags=re.IGNORECASE)
        return text
```

#### 2.6.2 Environment-Specific Error Handling

```python
class EnvironmentErrorHandler:
    """Environment-specific error handling."""

    def __init__(self, environment: str):
        self.environment = environment

    def should_expose_details(self, error: LogiLLMError) -> bool:
        """Determine if error details should be exposed."""
        if self.environment == "production":
            # Only expose user errors in production
            return isinstance(error, UserError)
        return True

    def sanitize_error(self, error: LogiLLMError) -> LogiLLMError:
        """Sanitize error for environment."""
        if not self.should_expose_details(error):
            # Create sanitized version for production
            return LogiLLMError(
                "An internal error occurred",
                context={"error_id": error.correlation_id},
                suggestions=["Contact support with error ID"],
                recoverable=error.recoverable,
                severity=error.severity,
                correlation_id=error.correlation_id,
            )
        return error
```

## 3. Implementation Plan

### Phase 1: Core Foundation (Week 1-2)
- [ ] Implement base LogiLLMError with context and masking
- [ ] Create exception hierarchy (UserError, RuntimeError, etc.)
- [ ] Add Pydantic AI compatible tool exceptions (ModelRetry, etc.)
- [ ] Implement basic serialization and logging integration

### Phase 2: Retry and Recovery (Week 3-4)
- [ ] Implement retry strategy framework
- [ ] Add provider-specific retry configurations
- [ ] Create circuit breaker pattern
- [ ] Implement fallback exception grouping

### Phase 3: Context and Enrichment (Week 5)
- [ ] Add error context management with contextvars
- [ ] Implement automatic suggestion generation
- [ ] Create PII masking and secret protection
- [ ] Add correlation ID propagation

### Phase 4: Integration and Testing (Week 6-7)
- [ ] Integrate with configuration system
- [ ] Integrate with logging system
- [ ] Add environment-specific error handling
- [ ] Comprehensive unit and integration tests

### Phase 5: Production Hardening (Week 8)
- [ ] Performance optimization and benchmarking
- [ ] Security audit and validation
- [ ] Documentation and examples
 - [ ] Documentation and examples

## 4. Testing Strategy

### 4.1 Unit Tests
- Exception creation and context handling
- Retry strategy logic and timing
- Circuit breaker state transitions
- PII masking effectiveness
- Provider-specific error handling

### 4.2 Integration Tests
- End-to-end error handling flow
- Configuration and logging integration
- Async operation error handling
- Cross-provider error consistency
- Use default integration models when inducing provider errors: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### 4.3 Error Injection Tests
- Systematic error injection testing
- Retry behavior validation
- Circuit breaker triggering
- Fallback chain execution

### 4.4 Performance Tests
- Error handling overhead measurement
- Context gathering performance
- Serialization performance
- Memory usage under error conditions

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## 6. Conclusion

The proposed exception and error handling design synthesizes the best patterns from DSPy and LogiLLM v1-v4, providing a comprehensive solution for production LLM applications. Key improvements include:

1. **Rich Context Preservation**: Structured error data with automatic masking
2. **Intelligent Retry Logic**: Provider-aware retry strategies with circuit breakers
3. **Pydantic AI Integration**: Seamless compatibility with ModelRetry patterns
4. **Error as Data**: Structured exceptions for debugging and optimization
5. **Production Safety**: PII masking, secret protection, and environment controls
6. **Modern Python**: ExceptionGroup support and async-first design

This design provides the error handling foundation needed for resilient LLM deployments while maintaining simplicity and developer experience.

## 7. References

- DSPy Exception and Error Handling (reference/dspy)
- LogiLLM v1-v4 Exception Evolution (old/v1-v4)
- Pydantic AI Exception Patterns (reference/pydantic-ai)
- Configuration System Design (docs/design/01-configuration.md)
- Logging System Design (docs/design/02-logging.md)

## 8. Appendix

### A. Exception Hierarchy Reference

```
LogiLLMError (base)
├── UserError (development-time errors)
│   ├── ConfigurationError
│   └── SignatureError
├── LogiLLMRuntimeError (execution errors)
│   ├── ProviderError
│   │   ├── ModelHTTPError
│   │   ├── RateLimitError
│   │   └── QuotaExceededError
│   ├── AdapterError
│   │   ├── AdapterParseError
│   │   └── SerializationError
│   ├── ModuleError
│   └── OptimizationError
├── ModelRetry (Pydantic AI compatible)
├── CallDeferred
└── ApprovalRequired
```

### B. Error Context Example

```json
{
  "type": "AdapterParseError",
  "message": "Failed to parse response with JSONAdapter",
  "context": {
    "adapter_name": "JSONAdapter",
    "signature": "text -> sentiment: str",
    "raw_response": "The sentiment is positive.",
    "expected_format": "JSON",
    "parse_error": "Expecting property name enclosed in double quotes"
  },
  "suggestions": [
    "Check response format matches JSON",
    "Try alternative adapter",
    "Validate signature definition"
  ],
  "recoverable": true,
  "severity": "error",
  "category": "adapter_error",
  "timestamp": "2025-09-23T10:15:30Z",
  "correlation_id": "abc123",
  "request_id": "req456",
  "error_depth": 1
}
```

### C. Retry Configuration Example

```yaml
# Error handling configuration
error_handling:
  mask_secrets: true
  max_context_size: 10000

  retry:
    max_attempts: 3
    initial_delay: 1.0
    max_delay: 60.0
    exponential_base: 2.0
    jitter: true

  circuit_breaker:
    enabled: true
    failure_threshold: 5
    timeout: 60.0

  providers:
    openai:
      max_attempts: 3
      initial_delay: 1.0
      retryable_status_codes: [429, 500, 502, 503, 504]

    anthropic:
      max_attempts: 5
      initial_delay: 0.5
      retryable_status_codes: [429, 500, 503]
```

## 9. Performance SLAs

### Component-Specific Performance Requirements

The exception handling system must maintain high performance despite rich context:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| Exception creation | < 1ms (p50), < 5ms (p95) | < 20ms | Including context capture |
| Context enrichment | < 0.5ms (p50), < 2ms (p95) | < 10ms | PII masking, suggestions |
| Retry decision | < 0.1ms (p50), < 0.5ms (p95) | < 2ms | Strategy selection |
| Circuit breaker check | < 0.01ms (p50), < 0.1ms (p95) | < 1ms | State check |
| **Throughput** |
| Exceptions per second | > 10,000 | > 1,000 | With full context |
| Retry operations/sec | > 5,000 | > 1,000 | Including backoff |
| **Resource Usage** |
| Memory per exception | < 10KB | < 100KB | Context size limit |
| Total memory | < 100MB | < 500MB | Including retry state |
| CPU overhead | < 1% | < 5% | During error handling |
| **Reliability** |
| Context preservation | 100% | 99.9% | No context loss |
| Recovery success rate | > 90% | > 70% | For retryable errors |

### Performance Optimizations

1. **Context Pooling**: Reuse context objects to reduce allocation overhead
2. **Lazy Evaluation**: Defer expensive context gathering until needed
3. **Circuit Breaker**: Fast-fail to avoid unnecessary retries
4. **Bounded Context**: Limit context size to prevent memory issues
5. **Async Retry**: Non-blocking retry operations

## 10. Error Recovery Procedures

### Systematic Error Recovery

```python
# logillm/exceptions/recovery.py
from enum import Enum
from typing import Protocol, Callable, Any
import asyncio

class RecoveryStrategy(Enum):
    """Recovery strategies for different failure types"""
    RETRY = "retry"              # Simple retry
    EXPONENTIAL_BACKOFF = "backoff"  # Exponential backoff
    CIRCUIT_BREAKER = "circuit"  # Circuit breaker pattern
    FALLBACK = "fallback"        # Use fallback value/service
    COMPENSATE = "compensate"    # Compensating transaction
    IGNORE = "ignore"            # Ignore and continue
    FAIL_FAST = "fail_fast"      # Immediate failure

class RecoveryProcedure:
    """Defines recovery procedure for a failure type"""

    def __init__(
        self,
        error_type: type[Exception],
        strategy: RecoveryStrategy,
        max_attempts: int = 3,
        fallback_value: Any = None
    ):
        self.error_type = error_type
        self.strategy = strategy
        self.max_attempts = max_attempts
        self.fallback_value = fallback_value
        self.attempt_count = 0

    async def execute(self, operation: Callable, *args, **kwargs) -> Any:
        """Execute operation with recovery"""
        self.attempt_count = 0
        last_error = None

        while self.attempt_count < self.max_attempts:
            try:
                self.attempt_count += 1
                return await operation(*args, **kwargs)

            except self.error_type as e:
                last_error = e

                if self.strategy == RecoveryStrategy.FAIL_FAST:
                    raise

                elif self.strategy == RecoveryStrategy.RETRY:
                    continue

                elif self.strategy == RecoveryStrategy.EXPONENTIAL_BACKOFF:
                    await asyncio.sleep(2 ** self.attempt_count)

                elif self.strategy == RecoveryStrategy.FALLBACK:
                    return self.fallback_value

                elif self.strategy == RecoveryStrategy.IGNORE:
                    return None

        raise MaxRetriesExceeded(f"Failed after {self.attempt_count} attempts") from last_error

class SystemRecovery:
    """System-wide recovery coordination"""

    PROCEDURES = {
        # Provider errors
        ProviderRateLimitError: RecoveryProcedure(
            ProviderRateLimitError,
            RecoveryStrategy.EXPONENTIAL_BACKOFF,
            max_attempts=5
        ),
        ProviderTimeoutError: RecoveryProcedure(
            ProviderTimeoutError,
            RecoveryStrategy.RETRY,
            max_attempts=3
        ),

        # Adapter errors
        AdapterParseError: RecoveryProcedure(
            AdapterParseError,
            RecoveryStrategy.FALLBACK,
            fallback_value={}
        ),

        # System errors
        ResourceExhausted: RecoveryProcedure(
            ResourceExhausted,
            RecoveryStrategy.CIRCUIT_BREAKER,
            max_attempts=1
        ),
    }

    @classmethod
    async def recover(cls, operation: Callable, error_type: type[Exception], *args, **kwargs):
        """Execute operation with automatic recovery"""
        procedure = cls.PROCEDURES.get(error_type)
        if procedure:
            return await procedure.execute(operation, *args, **kwargs)
        else:
            # No recovery procedure, execute normally
            return await operation(*args, **kwargs)
```
