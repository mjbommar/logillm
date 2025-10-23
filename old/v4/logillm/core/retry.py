"""
Tenacity-based retry logic for LogiLLM providers.

This module provides comprehensive retry functionality with exponential backoff,
jitter, and provider-specific error handling. It integrates with pydantic-ai's
retry infrastructure and LogiLLM's exception hierarchy.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, Field
from pydantic_ai.exceptions import ModelRetry
from tenacity import (
    AsyncRetrying,
    Retrying,
    after_log,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_combine,
    wait_exponential,
    wait_random_exponential,
)
from tenacity import (
    RetryError as TenacityRetryError,
)

from ..exceptions.provider import (
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    UsageLimitExceeded,
)
from ..logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    # Basic retry settings
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
    jitter_max: float = 1.0

    # Provider-specific settings
    rate_limit_multiplier: float = 2.0
    server_error_multiplier: float = 1.5

    # HTTP status codes to retry
    retryable_status_codes: list[int] = field(default_factory=lambda: [429, 500, 502, 503, 504])

    # Error types to retry
    retryable_exceptions: list[type[Exception]] = field(
        default_factory=lambda: [
            RateLimitError,
            ModelHTTPError,
            ProviderError,
        ]
    )

    # Timeout handling
    timeout_retry: bool = True
    timeout_multiplier: float = 1.5


class RetryHandler:
    """
    Handles retry logic with exponential backoff for LLM providers.

    Integrates with tenacity for robust retry functionality and supports
    both sync and async operations.
    """

    def __init__(self, config: RetryConfig, provider_name: str = "unknown"):
        """
        Initialize retry handler.

        Args:
            config: Retry configuration
            provider_name: Name of the provider for logging
        """
        self.config = config
        self.provider_name = provider_name
        self._logger = get_logger(f"{__name__}.{provider_name}")

    def create_retry_decorator(self, operation_name: str = "operation") -> Retrying:
        """
        Create a tenacity Retrying decorator with configured retry logic.

        Args:
            operation_name: Name of the operation for logging

        Returns:
            Configured Retrying instance
        """
        # Build retry condition
        retry_condition = self._build_retry_condition()

        # Build wait strategy
        wait_strategy = self._build_wait_strategy()

        # Build stop condition
        stop_condition = stop_after_attempt(self.config.max_retries + 1)  # +1 for initial attempt

        import logging

        return Retrying(
            retry=retry_condition,
            wait=wait_strategy,
            stop=stop_condition,
            before_sleep=before_sleep_log(self._logger.logger, log_level=logging.WARNING),
            after=after_log(self._logger.logger, log_level=logging.DEBUG),
            reraise=True,
        )

    def create_async_retry_decorator(self, operation_name: str = "operation") -> AsyncRetrying:
        """
        Create an async tenacity retry decorator.

        Args:
            operation_name: Name of the operation for logging

        Returns:
            Configured AsyncRetrying instance
        """
        # Build retry condition
        retry_condition = self._build_retry_condition()

        # Build wait strategy
        wait_strategy = self._build_wait_strategy()

        # Build stop condition
        stop_condition = stop_after_attempt(self.config.max_retries + 1)

        import logging

        return AsyncRetrying(
            retry=retry_condition,
            wait=wait_strategy,
            stop=stop_condition,
            before_sleep=before_sleep_log(self._logger.logger, log_level=logging.WARNING),
            after=after_log(self._logger.logger, log_level=logging.DEBUG),
            reraise=True,
        )

    def _build_retry_condition(self):
        """Build the retry condition based on configuration."""
        conditions = []

        # Add exception-based retries (skip Nones)
        for exception_type in self.config.retryable_exceptions:
            if exception_type:
                conditions.append(retry_if_exception_type(exception_type))

        # Add custom retry logic for rate limits and specific errors
        def should_retry_custom(exception: BaseException) -> bool:
            """Custom retry logic for specific scenarios."""
            if isinstance(exception, ModelHTTPError):
                return exception.status_code in self.config.retryable_status_codes

            if isinstance(exception, RateLimitError):
                return True  # Always retry rate limits

            if isinstance(exception, ProviderError):
                # Check if error message indicates transient issue
                error_msg = str(exception).lower()
                transient_indicators = [
                    "timeout",
                    "connection",
                    "network",
                    "temporary",
                    "overloaded",
                    "capacity",
                    "throttled",
                ]
                return any(indicator in error_msg for indicator in transient_indicators)

            if isinstance(exception, (QuotaExceededError, UsageLimitExceeded)):
                return False  # Don't retry quota/usage errors

            # Check for specific error patterns
            if hasattr(exception, "__cause__") and exception.__cause__:
                cause_msg = str(exception.__cause__).lower()
                if any(pattern in cause_msg for pattern in ["connection", "timeout", "network"]):
                    return True

            return False

        # Combine all conditions
        from tenacity import retry_any, retry_if_exception

        # Base condition: our custom logic
        base_condition = retry_if_exception(should_retry_custom)

        # Filter out any Nones from configured exceptions
        valid_conditions = [c for c in conditions if c is not None]

        if valid_conditions:
            # Combine using tenacity's retry_any to OR the conditions
            return retry_any(base_condition, *valid_conditions)
        else:
            return base_condition

    def _build_wait_strategy(self):
        """Build the wait strategy with exponential backoff and jitter."""
        base_wait = wait_exponential(
            multiplier=self.config.base_delay,
            max=self.config.max_delay,
            exp_base=self.config.exponential_base,
        )

        if self.config.jitter:
            jitter_wait = wait_random_exponential(
                multiplier=self.config.base_delay, max=self.config.jitter_max
            )
            return wait_combine(base_wait, jitter_wait)

        return base_wait

    def extract_retry_after(self, exception: Exception) -> float | None:
        """
        Extract retry-after value from exception.

        Args:
            exception: Exception that may contain retry-after information

        Returns:
            Number of seconds to wait, or None if not specified
        """
        if isinstance(exception, RateLimitError) and exception.retry_after:
            return float(exception.retry_after)

        if isinstance(exception, ModelHTTPError):
            # Try to extract from response body
            if exception.response_body:
                # Look for retry-after patterns
                retry_patterns = [
                    r'retry[_-]after["\s:]*(\d+)',
                    r"wait[_\s]*(\d+)[_\s]*seconds?",
                    r"rate[_\s]*limit[_\s]*reset[_\s]*in[_\s]*(\d+)",
                ]

                for pattern in retry_patterns:
                    match = re.search(pattern, exception.response_body, re.IGNORECASE)
                    if match:
                        return float(match.group(1))

        # Check exception message for retry hints
        error_msg = str(exception).lower()
        retry_patterns = [
            r"retry after (\d+) seconds?",
            r"wait (\d+) seconds?",
            r"try again in (\d+) seconds?",
        ]

        for pattern in retry_patterns:
            match = re.search(pattern, error_msg)
            if match:
                return float(match.group(1))

        return None

    def create_wait_retry_after(self, exception: Exception) -> float | None:
        """
        Create wait time based on retry-after header or similar information.

        This method is designed to work with pydantic-ai's wait_retry_after mechanism.

        Args:
            exception: Exception containing retry information

        Returns:
            Wait time in seconds, or None to use default retry logic
        """
        retry_after = self.extract_retry_after(exception)

        if retry_after is not None:
            # Apply multiplier for rate limits to be more conservative
            if isinstance(exception, RateLimitError):
                wait_time = retry_after * self.config.rate_limit_multiplier
            elif isinstance(exception, ModelHTTPError) and exception.status_code == 429:
                wait_time = retry_after * self.config.rate_limit_multiplier
            else:
                wait_time = retry_after * self.config.server_error_multiplier

            # Cap at max delay
            wait_time = min(wait_time, self.config.max_delay)

            self._logger.info(
                "Using retry-after delay",
                original_delay=retry_after,
                adjusted_delay=wait_time,
                exception_type=type(exception).__name__,
            )

            return wait_time

        return None

    def wrap_operation(self, operation: Callable, operation_name: str = "operation") -> Callable:
        """
        Wrap an operation with retry logic.

        Args:
            operation: Function to wrap
            operation_name: Name for logging

        Returns:
            Wrapped function with retry logic
        """
        if asyncio.iscoroutinefunction(operation):
            return self._wrap_async_operation(operation, operation_name)
        else:
            return self._wrap_sync_operation(operation, operation_name)

    def _wrap_sync_operation(self, operation: Callable, operation_name: str) -> Callable:
        """Wrap synchronous operation."""
        retry_decorator = self.create_retry_decorator(operation_name)

        def wrapped_operation(*args, **kwargs):
            try:
                return retry_decorator(operation)(*args, **kwargs)
            except TenacityRetryError as e:
                # Log final failure
                self._logger.error(
                    "Operation failed after all retries",
                    operation=operation_name,
                    attempts=e.last_attempt.attempt_number,
                    final_error=str(e.last_attempt.exception()),
                )
                # Re-raise original exception if available, else Tenacity error
                original = e.last_attempt.exception()
                if isinstance(original, BaseException):
                    raise original
                raise e

        return wrapped_operation

    def _wrap_async_operation(self, operation: Callable, operation_name: str) -> Callable:
        """Wrap asynchronous operation."""
        # Create retry configuration
        retry_condition = self._build_retry_condition()
        wait_strategy = self._build_wait_strategy()
        stop_condition = stop_after_attempt(self.config.max_retries + 1)

        async def wrapped_operation(*args, **kwargs):
            try:
                import logging

                async for attempt in AsyncRetrying(
                    retry=retry_condition,
                    wait=wait_strategy,
                    stop=stop_condition,
                    before_sleep=before_sleep_log(self._logger.logger, log_level=logging.WARNING),
                    reraise=True,
                ):
                    with attempt:
                        result = await operation(*args, **kwargs)
                        return result

            except TenacityRetryError as e:
                # Log final failure
                self._logger.error(
                    "Async operation failed after all retries",
                    operation=operation_name,
                    attempts=e.last_attempt.attempt_number,
                    final_error=str(e.last_attempt.exception()),
                )
                # Re-raise original exception if available, else Tenacity error
                original = e.last_attempt.exception()
                if isinstance(original, BaseException):
                    raise original
                raise e
            except Exception as e:
                # If it's not a TenacityRetryError, just re-raise
                raise e

        return wrapped_operation

    @staticmethod
    def convert_to_model_retry(exception: Exception, wait_time: float | None = None) -> ModelRetry:
        """
        Convert LogiLLM exceptions to pydantic-ai ModelRetry.

        This allows integration with pydantic-ai's retry system.

        Args:
            exception: Original exception
            wait_time: Optional wait time in seconds

        Returns:
            ModelRetry exception for pydantic-ai
        """
        message = f"Retry requested: {str(exception)}"

        if wait_time is not None:
            # Some versions of pydantic-ai ModelRetry do not accept delay kwarg; return simple retry
            return ModelRetry(message)
        else:
            return ModelRetry(message)


class ProviderRetryConfig(BaseModel):
    """Provider-specific retry configuration."""

    openai: RetryConfig = Field(
        default_factory=lambda: RetryConfig(
            max_retries=3,
            base_delay=1.0,
            max_delay=60.0,
            exponential_base=2.0,
            jitter=True,
            retryable_status_codes=[429, 500, 502, 503, 504],
        )
    )

    anthropic: RetryConfig = Field(
        default_factory=lambda: RetryConfig(
            max_retries=3,
            base_delay=2.0,  # Anthropic is more conservative
            max_delay=120.0,
            exponential_base=2.0,
            jitter=True,
            rate_limit_multiplier=3.0,  # More conservative for Anthropic rate limits
            retryable_status_codes=[429, 500, 502, 503, 529],  # 529 for overload
        )
    )

    google: RetryConfig = Field(
        default_factory=lambda: RetryConfig(
            max_retries=4,  # Google has more quota issues
            base_delay=1.5,
            max_delay=90.0,
            exponential_base=2.0,
            jitter=True,
            retryable_status_codes=[429, 500, 502, 503, 504],
        )
    )

    mock: RetryConfig = Field(
        default_factory=lambda: RetryConfig(
            max_retries=1,  # Mock provider shouldn't need many retries
            base_delay=0.1,
            max_delay=1.0,
            exponential_base=2.0,
            jitter=False,
        )
    )

    custom: RetryConfig = Field(
        default_factory=lambda: RetryConfig(
            max_retries=3,
            base_delay=1.0,
            max_delay=60.0,
            exponential_base=2.0,
            jitter=True,
        )
    )

    def get_config(self, provider_type: str) -> RetryConfig:
        """Get retry config for a specific provider type."""
        provider_type = provider_type.lower()

        if hasattr(self, provider_type):
            return getattr(self, provider_type)
        else:
            # Fallback to custom config
            return self.custom


def create_retry_handler(provider_type: str, config: RetryConfig | None = None) -> RetryHandler:
    """
    Create a retry handler for a specific provider.

    Args:
        provider_type: Type of provider (openai, anthropic, google, etc.)
        config: Optional custom retry configuration

    Returns:
        Configured RetryHandler instance
    """
    if config is None:
        provider_configs = ProviderRetryConfig()
        config = provider_configs.get_config(provider_type)

    return RetryHandler(config=config, provider_name=provider_type)


__all__ = [
    "RetryConfig",
    "RetryHandler",
    "ProviderRetryConfig",
    "create_retry_handler",
]
