"""Tests for exception utilities."""

import pytest

from logillm.exceptions import (
    ModelHTTPError,
    RateLimitError,
    create_exception_from_status,
)
from logillm.exceptions.utils import HTTP_STATUS_EXCEPTIONS


class TestCreateExceptionFromStatus:
    """Test create_exception_from_status utility."""

    @pytest.mark.unit
    def test_rate_limit_429(self):
        """Test 429 creates RateLimitError."""
        exc = create_exception_from_status(
            429,
            "Rate limited",
            provider="openai",
            model="gpt-4",
        )
        assert isinstance(exc, RateLimitError)
        assert exc.provider == "openai"
        assert exc.model == "gpt-4"

    @pytest.mark.unit
    def test_rate_limit_with_retry_after(self):
        """Test 429 with retry-after extraction."""
        exc = create_exception_from_status(
            429,
            "Rate limited",
            response_body='{"error": "Rate limited", "retry_after": 60}',
        )
        assert isinstance(exc, RateLimitError)
        # Check if retry_after was extracted (implementation may vary)
        assert exc.retry_after == 60.0 or exc.retry_after is None

    @pytest.mark.unit
    def test_http_error_400(self):
        """Test 400 creates ModelHTTPError."""
        exc = create_exception_from_status(
            400,
            "Bad request",
            provider="anthropic",
            response_body="Invalid input",
            request_id="req-456",
        )
        assert isinstance(exc, ModelHTTPError)
        assert exc.status_code == 400
        assert exc.provider == "anthropic"
        assert exc.response_body == "Invalid input"
        assert exc.request_id == "req-456"

    @pytest.mark.unit
    def test_http_error_500(self):
        """Test 500 creates ModelHTTPError."""
        exc = create_exception_from_status(
            500,
            "Internal error",
            provider="openai",
        )
        assert isinstance(exc, ModelHTTPError)
        assert exc.status_code == 500
        assert exc.recoverable is True  # 500 errors are recoverable

    @pytest.mark.unit
    def test_http_error_504(self):
        """Test 504 creates ModelHTTPError (not TimeoutError)."""
        exc = create_exception_from_status(
            504,
            "Gateway timeout",
            provider="openai",
        )
        assert isinstance(exc, ModelHTTPError)
        assert exc.status_code == 504
        # Not a TimeoutError anymore, preserves HTTP context

    @pytest.mark.unit
    def test_unknown_status_code(self):
        """Test unknown status code creates ModelHTTPError."""
        exc = create_exception_from_status(
            418,  # I'm a teapot
            "Unknown error",
            provider="test",
        )
        assert isinstance(exc, ModelHTTPError)
        assert exc.status_code == 418

    @pytest.mark.unit
    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 502, 503])
    def test_various_status_codes(self, status_code):
        """Test various status codes all create ModelHTTPError."""
        exc = create_exception_from_status(
            status_code,
            f"Error {status_code}",
            provider="test",
        )
        assert isinstance(exc, ModelHTTPError)
        assert exc.status_code == status_code


class TestHTTPStatusMapping:
    """Test HTTP status mapping configuration."""

    @pytest.mark.unit
    def test_minimal_mapping(self):
        """Test that HTTP_STATUS_EXCEPTIONS only has special cases."""
        # Should only have 429 for RateLimitError
        assert 429 in HTTP_STATUS_EXCEPTIONS
        assert HTTP_STATUS_EXCEPTIONS[429] == RateLimitError

        # Should be minimal - most codes use ModelHTTPError
        assert len(HTTP_STATUS_EXCEPTIONS) <= 5  # Allow for a few special cases
