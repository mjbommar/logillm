"""Tests for base exception classes."""

import pytest

from logillm.exceptions.base import LogiLLMError, LogiLLMRuntimeError, UserError


class TestLogiLLMError:
    """Test base LogiLLMError class."""

    @pytest.mark.unit
    def test_basic_creation(self):
        """Test basic exception creation."""
        exc = LogiLLMError("Test error")
        assert str(exc) == "Test error"
        assert exc.message == "Test error"
        assert exc.recoverable is True
        assert exc.context == {}
        assert exc.suggestions == []

    @pytest.mark.unit
    def test_with_context(self):
        """Test exception with context."""
        exc = LogiLLMError(
            "Test error",
            context={"key": "value", "count": 42},
            suggestions=["Try this", "Or that"],
            recoverable=False,
        )
        assert "Context: key='value', count=42" in str(exc)
        assert "Suggestions: Try this; Or that" in str(exc)
        assert "(Non-recoverable)" in str(exc)

    @pytest.mark.unit
    def test_to_dict(self):
        """Test serialization to dictionary."""
        exc = LogiLLMError(
            "Test error",
            context={"key": "value"},
            suggestions=["Fix it"],
        )
        data = exc.to_dict()
        assert data["type"] == "LogiLLMError"
        assert data["message"] == "Test error"
        assert data["context"] == {"key": "value"}
        assert data["suggestions"] == ["Fix it"]
        assert data["recoverable"] is True

    @pytest.mark.unit
    def test_with_context_method(self):
        """Test with_context fluent method."""
        exc = LogiLLMError("Test")
        exc.with_context(attempt=1, endpoint="api.test.com")
        assert exc.context == {"attempt": 1, "endpoint": "api.test.com"}

        # Test chaining
        exc2 = LogiLLMError("Test").with_context(a=1).with_context(b=2)
        assert exc2.context == {"a": 1, "b": 2}


class TestUserError:
    """Test UserError class."""

    @pytest.mark.unit
    def test_always_non_recoverable(self):
        """Test UserError is always non-recoverable."""
        exc = UserError("User mistake")
        assert exc.recoverable is False
        assert "(Non-recoverable)" in str(exc)

    @pytest.mark.unit
    def test_inheritance(self):
        """Test UserError inherits from LogiLLMError."""
        exc = UserError("Test")
        assert isinstance(exc, LogiLLMError)
        assert isinstance(exc, UserError)


class TestLogiLLMRuntimeError:
    """Test LogiLLMRuntimeError class."""

    @pytest.mark.unit
    def test_inheritance(self):
        """Test LogiLLMRuntimeError inherits from LogiLLMError."""
        exc = LogiLLMRuntimeError("Runtime issue")
        assert isinstance(exc, LogiLLMError)
        assert isinstance(exc, LogiLLMRuntimeError)
        assert exc.recoverable is True  # Default is recoverable

    @pytest.mark.unit
    def test_with_context(self):
        """Test runtime error with context."""
        exc = LogiLLMRuntimeError(
            "Operation failed",
            context={"operation": "fetch", "retry": 3},
        )
        assert "Context: operation='fetch', retry=3" in str(exc)
