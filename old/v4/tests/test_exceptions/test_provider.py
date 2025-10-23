"""Tests for provider exception classes."""

import pytest

from logillm.exceptions import (
    LogiLLMRuntimeError,
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    UsageLimitExceeded,
)


class TestProviderError:
    """Test ProviderError class."""

    @pytest.mark.unit
    def test_basic_creation(self):
        """Test basic provider error creation."""
        exc = ProviderError("API failed")
        assert str(exc) == "API failed"
        assert exc.provider is None
        assert exc.model is None

    @pytest.mark.unit
    def test_with_provider_details(self):
        """Test provider error with provider details."""
        exc = ProviderError(
            "API failed",
            provider="openai",
            model="gpt-4",
        )
        assert exc.provider == "openai"
        assert exc.model == "gpt-4"
        assert "provider='openai'" in str(exc)
        assert "model='gpt-4'" in str(exc)

    @pytest.mark.unit
    def test_inheritance(self):
        """Test ProviderError inherits correctly."""
        exc = ProviderError("Test")
        assert isinstance(exc, LogiLLMRuntimeError)


class TestModelHTTPError:
    """Test ModelHTTPError class."""

    @pytest.mark.unit
    def test_basic_creation(self):
        """Test basic HTTP error creation."""
        exc = ModelHTTPError(
            "Bad request",
            status_code=400,
        )
        assert exc.status_code == 400
        assert exc.response_body is None
        assert exc.request_id is None

    @pytest.mark.unit
    def test_with_full_details(self):
        """Test HTTP error with full details."""
        exc = ModelHTTPError(
            "Server error",
            status_code=500,
            provider="openai",
            model="gpt-4",
            response_body="Internal server error",
            request_id="req-123",
        )
        assert exc.status_code == 500
        assert exc.response_body == "Internal server error"
        assert exc.request_id == "req-123"
        assert exc.recoverable is True  # 500 errors are recoverable

    @pytest.mark.unit
    def test_recoverability(self):
        """Test recoverability based on status code."""
        # 5xx errors are recoverable
        exc = ModelHTTPError("Error", status_code=500)
        assert exc.recoverable is True

        # 429 (rate limit) is recoverable
        exc = ModelHTTPError("Error", status_code=429)
        assert exc.recoverable is True

        # 4xx errors (except 429) are not recoverable
        exc = ModelHTTPError("Error", status_code=400)
        assert exc.recoverable is False

        exc = ModelHTTPError("Error", status_code=401)
        assert exc.recoverable is False

    @pytest.mark.unit
    def test_suggestions_by_status(self):
        """Test suggestions based on status code."""
        exc = ModelHTTPError("Error", status_code=429)
        assert any("exponential backoff" in s for s in exc.suggestions)

        exc = ModelHTTPError("Error", status_code=500)
        assert any("Retry" in s for s in exc.suggestions)

        exc = ModelHTTPError("Error", status_code=401)
        assert any("credentials" in s for s in exc.suggestions)


class TestRateLimitError:
    """Test RateLimitError class."""

    @pytest.mark.unit
    def test_basic_creation(self):
        """Test basic rate limit error."""
        exc = RateLimitError("Too many requests")
        assert exc.retry_after is None
        assert exc.recoverable is True

    @pytest.mark.unit
    def test_with_retry_after(self):
        """Test rate limit with retry-after."""
        exc = RateLimitError(
            "Rate limited",
            retry_after=60.0,
            provider="openai",
        )
        assert exc.retry_after == 60.0
        assert any("60" in s for s in exc.suggestions)


class TestQuotaExceededError:
    """Test QuotaExceededError class."""

    @pytest.mark.unit
    def test_basic_creation(self):
        """Test quota exceeded error."""
        exc = QuotaExceededError(
            "Monthly limit reached",
            provider="openai",
            quota_type="monthly_api_calls",
        )
        assert exc.recoverable is False  # Quota errors are not recoverable
        assert "quota_type" in exc.context
        assert any("billing" in s.lower() for s in exc.suggestions)


class TestUsageLimitExceeded:
    """Test UsageLimitExceeded class."""

    @pytest.mark.unit
    def test_with_limits(self):
        """Test usage limit with specific limits."""
        exc = UsageLimitExceeded(
            "Token limit exceeded",
            limit_type="tokens",
            limit_value=4096,
            current_value=5000,
        )
        assert exc.context["limit_type"] == "tokens"
        assert exc.context["limit_value"] == 4096
        assert exc.context["current_value"] == 5000
        assert exc.recoverable is False
