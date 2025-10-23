"""
LogiLLM v3 Core Modules - Retry

Handles failures gracefully with intelligent backoff strategies and error analysis.
Provides exponential backoff, jitter, and configurable retry policies for resilient
operation in unreliable environments.
"""

from __future__ import annotations

import asyncio
import inspect
import random
import time
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from ...exceptions import LogiLLMRuntimeError, UserError
from ...logging import get_logger
from .base import ConfigurableModule
from .types import BackoffStrategy, ModuleCapability, Retryable

logger = get_logger(__name__)


class RetryAttempt(BaseModel):
    """Information about a retry attempt."""

    attempt_number: int = Field(description="Attempt number (1-based)")
    error: str = Field(description="Error that occurred")
    error_type: str = Field(description="Type of error")
    wait_time: float = Field(description="Wait time before retry in seconds")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Timestamp of the attempt"
    )
    recoverable: bool = Field(
        default=True, description="Whether this error is considered recoverable"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)


class RetryConfig(BaseModel):
    """Configuration for the Retry module."""

    max_attempts: int = Field(
        default=3, ge=1, le=20, description="Maximum number of retry attempts"
    )
    base_delay: float = Field(default=1.0, ge=0.1, description="Base delay in seconds")
    max_delay: float = Field(default=60.0, ge=1.0, description="Maximum delay in seconds")
    backoff_factor: float = Field(default=2.0, ge=1.0, description="Exponential backoff multiplier")
    backoff_strategy: BackoffStrategy = Field(
        default=BackoffStrategy.EXPONENTIAL, description="Backoff strategy"
    )
    jitter: bool = Field(default=True, description="Add random jitter to delays")
    jitter_range: float = Field(
        default=0.1, ge=0.0, le=0.5, description="Jitter range (0.1 = 10% jitter)"
    )

    # Exception handling
    retryable_exceptions: list[str] = Field(
        default_factory=lambda: [
            "ConnectionError",
            "TimeoutError",
            "TemporaryError",
            "RateLimitError",
            "ServiceUnavailableError",
        ],
        description="Exception types to retry",
    )
    non_retryable_exceptions: list[str] = Field(
        default_factory=lambda: [
            "AuthenticationError",
            "PermissionError",
            "ValidationError",
            "InvalidArgumentError",
        ],
        description="Exception types to never retry",
    )

    # Circuit breaker settings
    enable_circuit_breaker: bool = Field(
        default=False, description="Enable circuit breaker pattern"
    )
    circuit_failure_threshold: int = Field(default=5, description="Failures before opening circuit")
    circuit_recovery_timeout: float = Field(
        default=60.0, description="Time to wait before trying to close circuit"
    )

    model_config = ConfigDict(use_enum_values=True, arbitrary_types_allowed=True)


class CircuitBreakerState:
    """State for circuit breaker pattern."""

    def __init__(self):
        self.failure_count = 0
        self.last_failure_time: datetime | None = None
        self.is_open = False

    def should_allow_request(self, config: RetryConfig) -> bool:
        """Check if circuit breaker should allow the request."""
        if not self.is_open:
            return True

        # Check if we should try to close the circuit
        if (
            self.last_failure_time
            and (datetime.now(timezone.utc) - self.last_failure_time).total_seconds()
            >= config.circuit_recovery_timeout
        ):
            self.is_open = False
            return True

        return False

    def record_success(self) -> None:
        """Record a successful operation."""
        self.failure_count = 0
        self.is_open = False

    def record_failure(self, config: RetryConfig) -> None:
        """Record a failed operation."""
        self.failure_count += 1
        self.last_failure_time = datetime.now(timezone.utc)

        if self.failure_count >= config.circuit_failure_threshold:
            self.is_open = True


class Retry(ConfigurableModule):
    """
    Handles failures with intelligent retry strategies.

    Provides exponential backoff, jitter, and configurable retry policies
    for resilient operation in unreliable environments. Supports both
    synchronous and asynchronous operations.
    """

    ConfigClass = RetryConfig

    def __init__(self, config: dict[str, Any] | RetryConfig | None = None):
        """
        Initialize the Retry module.

        Args:
            config: Configuration for the module
        """
        super().__init__(config)
        self.attempts: list[RetryAttempt] = []
        self.circuit_breakers: dict[str, CircuitBreakerState] = {}

        # Convert string exception names to actual exception types for faster lookup
        self._retryable_exceptions: set[type[Exception]] = self._resolve_exception_types(
            self.get_config().retryable_exceptions
        )
        self._non_retryable_exceptions: set[type[Exception]] = self._resolve_exception_types(
            self.get_config().non_retryable_exceptions
        )

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        return [
            ModuleCapability.ERROR_HANDLING,
        ]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Execute the retry logic with provided arguments.

        Args:
            **kwargs: Should include 'func' and optionally 'args', 'kwargs', 'operation_id'

        Returns:
            Result of successful function execution
        """
        func = kwargs.get("func")
        args = kwargs.get("args", ())
        func_kwargs = kwargs.get("func_kwargs", {})
        operation_id = kwargs.get("operation_id", f"operation_{int(time.time())}")

        if not func:
            raise UserError(
                "Function 'func' is required for retry execution",
                context={"argument": "func"},
                suggestions=["Pass a callable in 'func'", "Check the kwargs provided"],
            )

        if inspect.iscoroutinefunction(func):
            return await self.execute_with_retry_async(
                func, *args, operation_id=operation_id, **func_kwargs
            )
        else:
            return await self.execute_with_retry_sync(
                func, *args, operation_id=operation_id, **func_kwargs
            )

    async def execute_with_retry(
        self, func: Callable, *args, operation_id: str | None = None, **kwargs
    ) -> Any:
        """
        Execute a function with retry logic (auto-detects sync/async).

        Args:
            func: Function to execute
            *args: Positional arguments for the function
            operation_id: Optional operation ID for circuit breaker
            **kwargs: Keyword arguments for the function

        Returns:
            Result of successful function execution

        Raises:
            Exception: Last exception if all retries failed
        """
        if inspect.iscoroutinefunction(func):
            return await self.execute_with_retry_async(
                func, *args, operation_id=operation_id, **kwargs
            )
        else:
            return await self.execute_with_retry_sync(
                func, *args, operation_id=operation_id, **kwargs
            )

    async def execute_with_retry_async(
        self, func: Callable, *args, operation_id: str | None = None, **kwargs
    ) -> Any:
        """
        Execute an async function with retry logic.

        Args:
            func: Async function to execute
            *args: Positional arguments for the function
            operation_id: Optional operation ID for circuit breaker
            **kwargs: Keyword arguments for the function

        Returns:
            Result of successful function execution

        Raises:
            Exception: Last exception if all retries failed
        """
        config = self.get_config()
        operation_id = operation_id or f"async_op_{int(time.time())}"

        # Check circuit breaker
        if config.enable_circuit_breaker:
            circuit = self._get_circuit_breaker(operation_id)
            if not circuit.should_allow_request(config):
                raise LogiLLMRuntimeError(
                    "Circuit breaker is open",
                    context={"operation_id": operation_id},
                    suggestions=[
                        "Wait for recovery timeout",
                        "Reduce request rate",
                        "Investigate upstream errors",
                    ],
                    recoverable=True,
                )

        last_exception: Exception | None = None

        for attempt in range(1, config.max_attempts + 1):
            try:
                # Execute the function
                result = await func(*args, **kwargs)

                # Record success for circuit breaker
                if config.enable_circuit_breaker:
                    circuit = self._get_circuit_breaker(operation_id)
                    circuit.record_success()

                return result

            except Exception as e:
                last_exception = e

                # Record the attempt
                attempt_info = RetryAttempt(
                    attempt_number=attempt,
                    error=str(e),
                    error_type=type(e).__name__,
                    wait_time=0.0,
                    recoverable=self.should_retry(e),
                )

                # Check if we should retry
                if not self.should_retry(e) or attempt == config.max_attempts:
                    # Record failure for circuit breaker
                    if config.enable_circuit_breaker:
                        circuit = self._get_circuit_breaker(operation_id)
                        circuit.record_failure(config)

                    attempt_info.wait_time = 0.0
                    self.attempts.append(attempt_info)
                    break

                # Calculate delay and wait
                delay = self.calculate_delay(attempt)
                attempt_info.wait_time = delay
                self.attempts.append(attempt_info)

                if delay > 0:
                    await asyncio.sleep(delay)

        # All retries failed
        if last_exception:
            raise last_exception
        else:
            raise RuntimeError("Function execution failed without exception")

    async def execute_with_retry_sync(
        self, func: Callable, *args, operation_id: str | None = None, **kwargs
    ) -> Any:
        """
        Execute a sync function with retry logic.

        Args:
            func: Sync function to execute
            *args: Positional arguments for the function
            operation_id: Optional operation ID for circuit breaker
            **kwargs: Keyword arguments for the function

        Returns:
            Result of successful function execution

        Raises:
            Exception: Last exception if all retries failed
        """
        config = self.get_config()
        operation_id = operation_id or f"sync_op_{int(time.time())}"

        # Check circuit breaker
        if config.enable_circuit_breaker:
            circuit = self._get_circuit_breaker(operation_id)
            if not circuit.should_allow_request(config):
                raise RuntimeError(f"Circuit breaker is open for operation {operation_id}")

        last_exception: Exception | None = None

        for attempt in range(1, config.max_attempts + 1):
            try:
                # Execute the function in executor to avoid blocking
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: func(*args, **kwargs))

                # Record success for circuit breaker
                if config.enable_circuit_breaker:
                    circuit = self._get_circuit_breaker(operation_id)
                    circuit.record_success()

                return result

            except Exception as e:
                last_exception = e

                # Record the attempt
                attempt_info = RetryAttempt(
                    attempt_number=attempt,
                    error=str(e),
                    error_type=type(e).__name__,
                    wait_time=0.0,
                    recoverable=self.should_retry(e),
                )

                # Check if we should retry
                if not self.should_retry(e) or attempt == config.max_attempts:
                    # Record failure for circuit breaker
                    if config.enable_circuit_breaker:
                        circuit = self._get_circuit_breaker(operation_id)
                        circuit.record_failure(config)

                    attempt_info.wait_time = 0.0
                    self.attempts.append(attempt_info)
                    break

                # Calculate delay and wait
                delay = self.calculate_delay(attempt)
                attempt_info.wait_time = delay
                self.attempts.append(attempt_info)

                if delay > 0:
                    await asyncio.sleep(delay)

        # All retries failed
        if last_exception:
            raise last_exception
        else:
            raise RuntimeError("Function execution failed without exception")

    async def execute_retryable_operation(self, operation: Retryable) -> Any:
        """
        Execute an object that implements the Retryable protocol.

        Args:
            operation: Object implementing Retryable protocol

        Returns:
            Result of successful operation execution
        """
        config = self.get_config()
        f"retryable_{int(time.time())}"

        last_exception: Exception | None = None

        for attempt in range(1, config.max_attempts + 1):
            try:
                result = await operation.execute()
                return result

            except Exception as e:
                last_exception = e

                # Check with the operation if this error is retryable
                if not operation.is_retryable_error(e) or attempt == config.max_attempts:
                    # Record the attempt
                    self.attempts.append(
                        RetryAttempt(
                            attempt_number=attempt,
                            error=str(e),
                            error_type=type(e).__name__,
                            wait_time=0.0,
                            recoverable=operation.is_retryable_error(e),
                        )
                    )
                    break

                # Calculate delay and wait
                delay = self.calculate_delay(attempt)
                self.attempts.append(
                    RetryAttempt(
                        attempt_number=attempt,
                        error=str(e),
                        error_type=type(e).__name__,
                        wait_time=delay,
                        recoverable=True,
                    )
                )

                if delay > 0:
                    await asyncio.sleep(delay)

        if last_exception:
            raise last_exception
        else:
            raise RuntimeError("Operation execution failed without exception")

    def should_retry(self, exception: Exception) -> bool:
        """
        Determine if an exception should trigger a retry.

        Args:
            exception: Exception that occurred

        Returns:
            True if should retry, False otherwise
        """
        exception_type = type(exception)

        # Check non-retryable exceptions first (these override retryable ones)
        if any(issubclass(exception_type, exc) for exc in self._non_retryable_exceptions):
            return False

        # Check retryable exceptions
        if any(issubclass(exception_type, exc) for exc in self._retryable_exceptions):
            return True

        # Check by name if type resolution failed
        exception_name = exception_type.__name__
        if exception_name in self.get_config().non_retryable_exceptions:
            return False
        if exception_name in self.get_config().retryable_exceptions:
            return True

        # Default: retry common network/temporary errors, don't retry others
        return isinstance(
            exception,
            (
                ConnectionError,
                TimeoutError,
                OSError,  # Includes network errors
            ),
        )

    def calculate_delay(self, attempt_number: int) -> float:
        """
        Calculate delay for a given attempt number.

        Args:
            attempt_number: Current attempt number (1-based)

        Returns:
            Delay in seconds
        """
        config = self.get_config()

        if config.backoff_strategy == BackoffStrategy.FIXED:
            delay = config.base_delay
        elif config.backoff_strategy == BackoffStrategy.LINEAR:
            delay = config.base_delay * attempt_number
        else:  # EXPONENTIAL
            delay = config.base_delay * (config.backoff_factor ** (attempt_number - 1))

        # Apply max delay limit
        delay = min(delay, config.max_delay)

        # Apply jitter if enabled
        if config.jitter and delay > 0:
            jitter_amount = delay * config.jitter_range * (2 * random.random() - 1)
            delay = max(0.1, delay + jitter_amount)

        return delay

    def _resolve_exception_types(self, exception_names: list[str]) -> set[type[Exception]]:
        """
        Resolve exception names to actual exception types.

        Args:
            exception_names: List of exception class names

        Returns:
            Set of resolved exception types
        """
        exception_types = set()

        # Built-in exceptions
        builtin_exceptions = {
            "ConnectionError": ConnectionError,
            "TimeoutError": TimeoutError,
            "OSError": OSError,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "RuntimeError": RuntimeError,
            "PermissionError": PermissionError,
            "FileNotFoundError": FileNotFoundError,
        }

        for name in exception_names:
            if name in builtin_exceptions:
                exception_types.add(builtin_exceptions[name])
            else:
                # Try to resolve from globals/modules
                try:
                    # This is a simplified resolution - in practice, you might want
                    # more sophisticated module resolution
                    if hasattr(__builtins__, name):
                        exc_type = getattr(__builtins__, name)
                        if isinstance(exc_type, type) and issubclass(exc_type, Exception):
                            exception_types.add(exc_type)
                except (AttributeError, TypeError):
                    # Skip exceptions we can't resolve
                    pass

        return exception_types

    def _get_circuit_breaker(self, operation_id: str) -> CircuitBreakerState:
        """Get or create a circuit breaker for an operation."""
        if operation_id not in self.circuit_breakers:
            self.circuit_breakers[operation_id] = CircuitBreakerState()
        return self.circuit_breakers[operation_id]

    def get_retry_statistics(self) -> dict[str, Any]:
        """
        Get statistics about retry attempts.

        Returns:
            Dictionary with retry statistics
        """
        if not self.attempts:
            return {
                "total_attempts": 0,
                "successful_operations": 0,
                "failed_operations": 0,
                "average_attempts_per_operation": 0,
                "most_common_errors": [],
                "total_wait_time": 0,
            }

        # Group attempts by operation (assuming sequential operations)
        operations = []
        current_operation = []

        for attempt in self.attempts:
            current_operation.append(attempt)
            if attempt.attempt_number == 1 and len(current_operation) > 1:
                # Start of new operation
                operations.append(current_operation[:-1])
                current_operation = [attempt]

        if current_operation:
            operations.append(current_operation)

        # Calculate statistics
        successful_ops = len([op for op in operations if op[-1].recoverable])
        failed_ops = len([op for op in operations if not op[-1].recoverable])

        # Count error types
        error_counts = {}
        for attempt in self.attempts:
            error_type = attempt.error_type
            error_counts[error_type] = error_counts.get(error_type, 0) + 1

        most_common_errors = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "total_attempts": len(self.attempts),
            "total_operations": len(operations),
            "successful_operations": successful_ops,
            "failed_operations": failed_ops,
            "average_attempts_per_operation": len(self.attempts) / max(1, len(operations)),
            "most_common_errors": [
                {"error_type": error, "count": count} for error, count in most_common_errors
            ],
            "total_wait_time": sum(attempt.wait_time for attempt in self.attempts),
        }

    def get_circuit_breaker_status(self) -> dict[str, dict[str, Any]]:
        """
        Get status of all circuit breakers.

        Returns:
            Dictionary mapping operation IDs to their circuit breaker status
        """
        status = {}
        for operation_id, circuit in self.circuit_breakers.items():
            status[operation_id] = {
                "is_open": circuit.is_open,
                "failure_count": circuit.failure_count,
                "last_failure_time": circuit.last_failure_time.isoformat()
                if circuit.last_failure_time
                else None,
            }
        return status

    def reset_circuit_breaker(self, operation_id: str) -> bool:
        """
        Reset a circuit breaker to closed state.

        Args:
            operation_id: Operation ID to reset

        Returns:
            True if circuit breaker was found and reset, False otherwise
        """
        if operation_id in self.circuit_breakers:
            circuit = self.circuit_breakers[operation_id]
            circuit.failure_count = 0
            circuit.is_open = False
            circuit.last_failure_time = None
            return True
        return False

    def clear_attempts_history(self) -> None:
        """Clear the history of retry attempts."""
        self.attempts.clear()

    def get_attempts_history(self) -> list[RetryAttempt]:
        """
        Get the history of retry attempts.

        Returns:
            List of retry attempts
        """
        return self.attempts.copy()


# Predefined retry policies
class RetryPolicy:
    """Predefined retry policies for common scenarios."""

    @classmethod
    def conservative(cls) -> RetryConfig:
        """Conservative retry policy for critical operations."""
        return RetryConfig(max_attempts=2, base_delay=2.0, backoff_factor=1.5, jitter=False)

    @classmethod
    def aggressive(cls) -> RetryConfig:
        """Aggressive retry policy for fault-tolerant operations."""
        return RetryConfig(
            max_attempts=5, base_delay=0.5, backoff_factor=2.0, jitter=True, jitter_range=0.2
        )

    @classmethod
    def network_resilient(cls) -> RetryConfig:
        """Retry policy optimized for network operations."""
        return RetryConfig(
            max_attempts=4,
            base_delay=1.0,
            max_delay=30.0,
            backoff_factor=2.0,
            jitter=True,
            enable_circuit_breaker=True,
            circuit_failure_threshold=3,
            retryable_exceptions=[
                "ConnectionError",
                "TimeoutError",
                "OSError",
                "HTTPError",
                "RateLimitError",
            ],
        )

    @classmethod
    def database_resilient(cls) -> RetryConfig:
        """Retry policy optimized for database operations."""
        return RetryConfig(
            max_attempts=3,
            base_delay=0.5,
            max_delay=10.0,
            backoff_factor=2.0,
            jitter=True,
            retryable_exceptions=[
                "ConnectionError",
                "TimeoutError",
                "OperationalError",
                "DatabaseError",
            ],
            non_retryable_exceptions=["IntegrityError", "DataError", "ProgrammingError"],
        )


__all__ = [
    "Retry",
    "RetryConfig",
    "RetryAttempt",
    "RetryPolicy",
    "CircuitBreakerState",
]
