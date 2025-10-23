"""Utility functions for exception handling in LogiLLM v3.

This module provides utilities for creating exceptions from HTTP status codes
and managing exception mappings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import LogiLLMError

from .provider import ModelHTTPError, RateLimitError

# HTTP status to exception mapping - now mostly uses ModelHTTPError
# which preserves full context. Only 429 gets special treatment.
HTTP_STATUS_EXCEPTIONS: dict[int, type[LogiLLMError]] = {
    429: RateLimitError,  # Special case for rate limiting
}


def create_exception_from_status(
    status_code: int,
    message: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    response_body: str | None = None,
    request_id: str | None = None,
) -> LogiLLMError:
    """Create appropriate exception based on HTTP status code.

    Args:
        status_code: HTTP status code.
        message: Error message.
        provider: Provider name.
        model: Model identifier.
        response_body: Response body from provider.
        request_id: Request ID for debugging.

    Returns:
        Appropriate exception instance.

    Examples:
        >>> exc = create_exception_from_status(
        ...     429,
        ...     "Rate limit exceeded",
        ...     provider="openai",
        ...     model="gpt-4"
        ... )
        >>> isinstance(exc, RateLimitError)
        True
    """
    # Special handling for rate limiting
    if status_code == 429:
        # Try to extract retry-after from response if available
        retry_after = None
        if response_body:
            # Simple extraction - could be enhanced
            import re

            match = re.search(r'retry[_-]?after["\s:]+(\d+)', response_body, re.IGNORECASE)
            if match:
                retry_after = float(match.group(1))

        return RateLimitError(
            message,
            provider=provider,
            model=model,
            retry_after=retry_after,
        )

    # All other HTTP errors use ModelHTTPError to preserve full context
    return ModelHTTPError(
        message,
        status_code=status_code,
        provider=provider,
        model=model,
        response_body=response_body,
        request_id=request_id,
    )
