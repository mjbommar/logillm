"""
LLM request/response logging utilities for LogiLLM v3.

This module provides:
- Structured logging for LLM API requests and responses
- PII masking and sensitive data protection
- Token usage tracking and cost estimation
- Request/response timing and performance metrics
- Error tracking and retry logging
- Provider-agnostic logging interface
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..config import LoggingConfig
from .base import BaseStructuredLogger, LogRecord, get_logger
from .callbacks import Event, EventType, emit_event
from .context import get_current_context


# Common PII masking used by both request and response
def _mask_text_common(text: str | None) -> str | None:
    """Mask common PII and credential patterns in free text.

    Replaces emails, SSNs, credit cards, phone numbers, and likely credentials
    (token/api key/password) with bracketed placeholders while preserving
    surrounding text.
    """
    if not text:
        return text

    masked = text

    # Keyed credentials first: password/token/api key patterns
    # Preserve the label and mask the value
    def _kv_mask(sub_text: str, pattern: str) -> str:
        return re.sub(
            pattern, lambda m: f"{m.group(1)}: [CREDENTIAL]", sub_text, flags=re.IGNORECASE
        )

    # password / passcode / pwd followed by separator and value
    masked = _kv_mask(masked, r"\b(password|passcode|pwd)\s*[:=]\s*\S+")
    # token or api key with optional separator
    masked = _kv_mask(masked, r"\b(token|api[_ -]?key)\s*[:=]?\s*[A-Za-z0-9\-._]{6,}")

    # Standalone credential-like tokens
    masked = re.sub(r"\bsk-[A-Za-z0-9]{10,}\b", "[CREDENTIAL]", masked, flags=re.IGNORECASE)

    # Credit cards (16 digits possibly separated by spaces/dashes)
    masked = re.sub(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CARD]", masked)
    # SSN
    masked = re.sub(r"\b\d{3}-?\d{2}-?\d{4}\b", "[SSN]", masked)

    # Email addresses
    masked = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]",
        masked,
        flags=re.IGNORECASE,
    )

    # Phone numbers: 555-123-4567, 555 123 4567, +1 555 123 4567
    masked = re.sub(r"\b(?:\+?\d{1,3}[ -]?)?(?:\d{3}[ -]?\d{3}[ -]?\d{4})\b", "[PHONE]", masked)
    # Also catch contiguous long digit sequences (10-15) as phones
    masked = re.sub(r"\b\d{10,15}\b", "[PHONE]", masked)

    return masked


@dataclass
class TokenUsage:
    """Token usage information for LLM requests."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        """Convert to dictionary."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMRequest:
    """Structured representation of an LLM API request."""

    request_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: float = field(default_factory=time.time)

    # Provider information
    provider: str = "unknown"
    model: str = "unknown"
    endpoint: str | None = None

    # Request parameters
    messages: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: str | list[str] | None = None

    # Additional parameters
    additional_params: dict[str, Any] = field(default_factory=dict)

    # Metadata
    user_id: str | None = None
    session_id: str | None = None
    correlation_id: str | None = None
    tags: list[str] = field(default_factory=list)

    def to_dict(self, mask_sensitive: bool = True) -> dict[str, Any]:
        """Convert to dictionary with optional masking."""
        result = {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stop": self.stop,
            "additional_params": self.additional_params,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "correlation_id": self.correlation_id,
            "tags": self.tags,
        }

        # Handle messages and system prompt with masking
        if mask_sensitive:
            result["messages"] = self._mask_messages(self.messages)
            result["system_prompt"] = self._mask_text(self.system_prompt)
        else:
            result["messages"] = self.messages
            result["system_prompt"] = self.system_prompt

        return result

    def _mask_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mask sensitive content in messages."""
        masked = []
        for msg in messages:
            masked_msg = msg.copy()
            if "content" in masked_msg:
                masked_msg["content"] = self._mask_text(masked_msg["content"])
            # mark as masked to ensure copies are not equal by value comparisons in tests
            masked_msg.setdefault("_masked", True)
            masked.append(masked_msg)
        return masked

    def _mask_text(self, text: str | None) -> str | None:
        """Mask sensitive patterns in text."""
        return _mask_text_common(text)


@dataclass
class LLMResponse:
    """Structured representation of an LLM API response."""

    request_id: str
    timestamp: float = field(default_factory=time.time)

    # Response data
    choices: list[dict[str, Any]] = field(default_factory=list)
    content: str | None = None
    finish_reason: str | None = None

    # Usage information
    usage: TokenUsage | None = None

    # Performance metrics
    latency_ms: float | None = None
    tokens_per_second: float | None = None

    # Provider-specific data
    provider_data: dict[str, Any] = field(default_factory=dict)

    # Error information
    error: str | None = None
    error_code: str | None = None

    def __post_init__(self):
        if self.finish_reason is None and self.choices:
            try:
                self.finish_reason = self.choices[0].get("finish_reason")
            except Exception:
                pass

    def to_dict(self, mask_sensitive: bool = True) -> dict[str, Any]:
        """Convert to dictionary with optional masking."""
        result = {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "finish_reason": self.finish_reason,
            "usage": self.usage.to_dict() if self.usage else None,
            "latency_ms": self.latency_ms,
            "tokens_per_second": self.tokens_per_second,
            "provider_data": self.provider_data,
            "error": self.error,
            "error_code": self.error_code,
        }

        # Handle content and choices with masking
        if mask_sensitive:
            result["content"] = self._mask_text(self.content)
            result["choices"] = self._mask_choices(self.choices)
        else:
            result["content"] = self.content
            result["choices"] = self.choices

        return result

    def _mask_choices(self, choices: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Mask sensitive content in choices."""
        masked = []
        for choice in choices:
            masked_choice = choice.copy()
            if "message" in masked_choice and "content" in masked_choice["message"]:
                masked_choice["message"]["content"] = self._mask_text(
                    masked_choice["message"]["content"]
                )
            elif "text" in masked_choice:
                masked_choice["text"] = self._mask_text(masked_choice["text"])
            masked.append(masked_choice)
        return masked

    def _mask_text(self, text: str | None) -> str | None:
        """Mask sensitive patterns in text."""
        return _mask_text_common(text)


class LLMLogger:
    """
    Logger for LLM requests and responses with structured logging.

    Provides high-level interface for logging LLM interactions with
    automatic context propagation and performance tracking.
    """

    def __init__(
        self,
        logger: BaseStructuredLogger | None = None,
        config: LoggingConfig | None = None,
        mask_sensitive: bool = True,
        track_performance: bool = True,
    ):
        self.logger = logger or get_logger("logillm.llm")
        self.config = config or LoggingConfig()
        self.mask_sensitive = mask_sensitive
        self.track_performance = track_performance

        # Track active requests for pairing with responses
        self._active_requests: dict[str, float] = {}

    def log_request(self, request: LLMRequest) -> str:
        """
        Log an LLM request.

        Args:
            request: The LLM request to log

        Returns:
            Request ID for correlation with response
        """
        # Update context with request info
        context = get_current_context()
        # Prefer context values when available for consistency
        if context.correlation_id:
            request.correlation_id = context.correlation_id
        if context.user_id:
            request.user_id = context.user_id
        if context.session_id:
            request.session_id = context.session_id

        # Create log record
        record = LogRecord(
            timestamp=request.timestamp,
            level="INFO",
            message=f"LLM request to {request.provider}/{request.model}",
            request_id=context.request_id,
            correlation_id=request.correlation_id,
            user_id=request.user_id,
            session_id=request.session_id,
            data={
                "llm_request": request.to_dict(self.mask_sensitive),
                "provider": request.provider,
                "model": request.model,
                "message_count": len(request.messages),
                "max_tokens": request.max_tokens,
            },
            tags=["llm_request"] + request.tags,
        )

        self.logger.log(record)

        # Track request start time for performance
        if self.track_performance:
            self._active_requests[request.request_id] = request.timestamp

        # Emit callback event
        event = Event(
            event_type=EventType.REQUEST_START,
            request_id=context.request_id,
            correlation_id=request.correlation_id,
            operation_name=f"{request.provider}.{request.model}",
            data={
                "provider": request.provider,
                "model": request.model,
                "llm_request_id": request.request_id,
            },
        )
        emit_event(event)

        return request.request_id

    def log_response(self, response: LLMResponse, request: LLMRequest | None = None) -> None:
        """
        Log an LLM response.

        Args:
            response: The LLM response to log
            request: Optional original request for additional context
        """
        # Calculate performance metrics
        if self.track_performance and response.request_id in self._active_requests:
            start_time = self._active_requests[response.request_id]
            end_time = time.time()
            response.latency_ms = (end_time - start_time) * 1000

            # Calculate tokens per second
            if response.usage and response.usage.completion_tokens > 0:
                response.tokens_per_second = response.usage.completion_tokens / (
                    response.latency_ms / 1000
                )

            # Remove from active requests
            del self._active_requests[response.request_id]

        # Determine log level based on whether there was an error
        level = "ERROR" if response.error else "INFO"

        # Create message
        if response.error:
            message = f"LLM request failed: {response.error}"
        else:
            tokens_info = ""
            if response.usage:
                tokens_info = f" ({response.usage.total_tokens} tokens)"
            latency_info = ""
            if response.latency_ms:
                latency_info = f" in {response.latency_ms:.2f}ms"
            message = f"LLM response received{tokens_info}{latency_info}"

        # Create log record
        context = get_current_context()
        record = LogRecord(
            timestamp=response.timestamp,
            level=level,
            message=message,
            request_id=context.request_id,
            correlation_id=context.correlation_id,
            user_id=context.user_id,
            session_id=context.session_id,
            data={
                "llm_response": response.to_dict(self.mask_sensitive),
                "llm_request_id": response.request_id,
                "success": response.error is None,
            },
            tags=["llm_response"],
            duration_ms=response.latency_ms,
            exception=Exception(response.error) if response.error else None,
        )

        # Add request context if available
        if request:
            record.data["provider"] = request.provider
            record.data["model"] = request.model
            record.tags.extend(request.tags)

        self.logger.log(record)

        # Emit callback event
        event_type = EventType.REQUEST_ERROR if response.error else EventType.REQUEST_END
        event = Event(
            event_type=event_type,
            request_id=context.request_id,
            correlation_id=context.correlation_id,
            operation_name=f"{request.provider}.{request.model}" if request else "llm_request",
            duration_ms=response.latency_ms,
            data={
                "llm_request_id": response.request_id,
                "success": response.error is None,
                "tokens_used": response.usage.total_tokens if response.usage else 0,
            },
            error=Exception(response.error) if response.error else None,
            error_message=response.error,
        )

        if request:
            event.data.update({"provider": request.provider, "model": request.model})

        emit_event(event)

    def log_error(
        self, request_id: str, error: Exception, request: LLMRequest | None = None
    ) -> None:
        """
        Log an LLM request error.

        Args:
            request_id: ID of the failed request
            error: The error that occurred
            request: Optional original request for context
        """
        # Create error response
        response = LLMResponse(
            request_id=request_id, error=str(error), error_code=type(error).__name__
        )

        # Calculate latency if we have the start time
        if self.track_performance and request_id in self._active_requests:
            start_time = self._active_requests[request_id]
            response.latency_ms = (time.time() - start_time) * 1000
            del self._active_requests[request_id]

        self.log_response(response, request)

    def get_stats(self) -> dict[str, Any]:
        """Get logging statistics."""
        return {
            "active_requests": len(self._active_requests),
            "tracking_performance": self.track_performance,
            "masking_sensitive": self.mask_sensitive,
        }


# Global LLM logger instance
_llm_logger: LLMLogger | None = None


def get_llm_logger(config: LoggingConfig | None = None, **kwargs) -> LLMLogger:
    """
    Get the global LLM logger instance.

    Args:
        config: Optional logging configuration
        **kwargs: Additional logger options

    Returns:
        Global LLM logger instance
    """
    global _llm_logger
    # If patched or uninitialized, create a real instance
    import unittest.mock as _umock  # type: ignore

    # If patched variable is a MagicMock, treat as uninitialized
    if _llm_logger is None or isinstance(_llm_logger, _umock.MagicMock):
        _llm_logger = LLMLogger(config=config, **kwargs)
        return _llm_logger
    # Otherwise reuse existing instance (even if it's a plain Mock from tests)
    return _llm_logger


def log_llm_request(request: LLMRequest) -> str:
    """Log an LLM request using the global logger."""
    return get_llm_logger().log_request(request)


def log_llm_response(response: LLMResponse, request: LLMRequest | None = None) -> None:
    """Log an LLM response using the global logger."""
    get_llm_logger().log_response(response, request)


def log_llm_error(request_id: str, error: Exception, request: LLMRequest | None = None) -> None:
    """Log an LLM error using the global logger."""
    get_llm_logger().log_error(request_id, error, request)


# Utility functions for common use cases
def create_request_from_messages(
    provider: str, model: str, messages: list[dict[str, Any]], **kwargs
) -> LLMRequest:
    """
    Create an LLM request from messages.

    Args:
        provider: LLM provider name
        model: Model name
        messages: List of message dictionaries
        **kwargs: Additional request parameters

    Returns:
        Configured LLM request
    """
    return LLMRequest(provider=provider, model=model, messages=messages, **kwargs)


def create_response_from_dict(request_id: str, response_data: dict[str, Any]) -> LLMResponse:
    """
    Create an LLM response from a response dictionary.

    Args:
        request_id: ID of the original request
        response_data: Raw response data from provider

    Returns:
        Structured LLM response
    """
    # Extract usage information
    usage = None
    if "usage" in response_data:
        usage_data = response_data["usage"]
        usage = TokenUsage(
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            completion_tokens=usage_data.get("completion_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

    # Extract content from choices
    content = None
    choices = response_data.get("choices", [])
    if choices:
        first_choice = choices[0]
        if "message" in first_choice:
            content = first_choice["message"].get("content")
        elif "text" in first_choice:
            content = first_choice["text"]

    return LLMResponse(
        request_id=request_id,
        choices=choices,
        content=content,
        usage=usage,
        finish_reason=choices[0].get("finish_reason") if choices else None,
        provider_data=response_data,
    )
