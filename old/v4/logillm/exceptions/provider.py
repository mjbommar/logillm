"""Provider-related exceptions for LogiLLM v3.

This module defines exceptions for LLM provider interactions,
including HTTP errors, rate limiting, and quota issues.
"""

from __future__ import annotations

from typing import Any

from .base import LogiLLMRuntimeError, format_context


class ProviderError(LogiLLMRuntimeError):
    """Provider communication and configuration errors.

    Base class for all errors related to LLM provider interactions.

    Args:
        message: Error message.
        provider: Provider name (e.g., "openai", "anthropic").
        model: Model identifier.
        context: Additional error context.
        suggestions: Recovery suggestions.
        recoverable: Whether retry might succeed.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        context: dict[str, Any] | None = None,
        suggestions: list[str] | None = None,
        recoverable: bool = True,
    ) -> None:
        """Initialize provider error with provider details."""
        context = context or {}
        if provider:
            context["provider"] = provider
        if model:
            context["model"] = model

        super().__init__(
            message,
            context=context,
            suggestions=suggestions,
            recoverable=recoverable,
        )
        self.provider = provider
        self.model = model


class ModelHTTPError(ProviderError):
    """HTTP errors from model providers (4xx/5xx status codes)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        provider: str | None = None,
        model: str | None = None,
        response_body: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Initialize HTTP error with status details."""
        context = format_context(
            status_code=status_code,
            response_body=response_body,
            request_id=request_id,
        )

        # Determine if recoverable based on status code
        recoverable = status_code >= 500 or status_code == 429

        suggestions = []
        if status_code == 429:
            suggestions.append("Implement exponential backoff")
            suggestions.append("Check rate limits")
        elif status_code >= 500:
            suggestions.append("Retry with backoff")
            suggestions.append("Use fallback provider")
        elif status_code == 401:
            suggestions.append("Check API credentials")

        super().__init__(
            message,
            provider=provider,
            model=model,
            context=context,
            suggestions=suggestions,
            recoverable=recoverable,
        )
        self.status_code = status_code
        self.response_body = response_body
        self.request_id = request_id


class RateLimitError(ProviderError):
    """Rate limiting from providers (429 status)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialize rate limit error."""
        context = format_context(retry_after=retry_after)

        suggestions = ["Wait before retrying"]
        if retry_after:
            suggestions.append(f"Retry after {retry_after} seconds")
        suggestions.append("Implement request queuing")

        super().__init__(
            message,
            provider=provider,
            model=model,
            context=context,
            suggestions=suggestions,
            recoverable=True,
        )
        self.retry_after = retry_after


class QuotaExceededError(ProviderError):
    """Provider account quota exceeded (billing/subscription limits).

    For per-request limits (tokens, etc.), use UsageLimitExceeded.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        quota_type: str | None = None,
    ) -> None:
        """Initialize quota error."""
        context = format_context(quota_type=quota_type)

        super().__init__(
            message,
            provider=provider,
            model=model,
            context=context,
            suggestions=["Check billing status", "Upgrade plan", "Use different provider"],
            recoverable=False,
        )


class UsageLimitExceeded(ProviderError):
    """Per-request or per-model usage limits exceeded.

    For account/billing limits, use QuotaExceededError.
    """

    def __init__(
        self,
        message: str,
        *,
        limit_type: str | None = None,
        limit_value: Any = None,
        current_value: Any = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialize usage limit error."""
        context = format_context(
            limit_type=limit_type,
            limit_value=limit_value,
            current_value=current_value,
        )

        super().__init__(
            message,
            provider=provider,
            model=model,
            context=context,
            suggestions=["Reduce request size", "Use smaller model", "Batch requests"],
            recoverable=False,
        )
