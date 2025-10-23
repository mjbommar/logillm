"""Shared test fixtures and configuration for LogiLLM tests."""

from __future__ import annotations

import logging
import os
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

# --- Global State Reset Fixture (CRITICAL FOR TEST ISOLATION) ---


@pytest.fixture(autouse=True)
def reset_global_state():
    """
    Reset all global state between tests to ensure test isolation.
    This is critical because both configuration and logging use singletons.
    """
    # Store original state
    original_env = os.environ.copy()
    original_handlers = logging.root.handlers.copy()
    original_level = logging.root.level

    yield

    # Reset configuration manager singleton
    try:
        import logillm.config.manager as config_manager

        config_manager._global_config_manager = None
    except (ImportError, AttributeError):
        pass

    # Reset logger registry
    try:
        import logillm.logging.base as logging_base

        with logging_base._registry_lock:
            logging_base._logger_registry.clear()
    except (ImportError, AttributeError):
        pass

    # Reset callback registry
    try:
        import logillm.logging.callbacks as callbacks

        callbacks._callback_registry = callbacks.CallbackRegistry()
    except (ImportError, AttributeError):
        pass

    # Reset context manager if it has global state
    try:
        import logillm.logging.context as context

        if hasattr(context, "_context_manager"):
            context._context_manager = context.ContextManager()
    except (ImportError, AttributeError):
        pass

    # Reset performance monitor if it has global state
    try:
        import logillm.logging.performance as performance

        if hasattr(performance, "_global_monitor"):
            performance._global_monitor = None
    except (ImportError, AttributeError):
        pass

    # Reset Python's logging configuration
    logging.root.handlers = original_handlers
    logging.root.setLevel(original_level)

    # Clear any test loggers created during tests
    for name in list(logging.Logger.manager.loggerDict.keys()):
        if name.startswith("test") or name.startswith("logillm"):
            logging.Logger.manager.loggerDict.pop(name, None)

    # Reset environment variables
    os.environ.clear()
    os.environ.update(original_env)


# --- Exception Testing Fixtures ---


@pytest.fixture
def base_exception_context() -> dict[str, Any]:
    """Standard context for exception testing."""
    return {
        "operation": "test_operation",
        "timestamp": "2024-01-01T00:00:00",
        "request_id": "test-123",
    }


@pytest.fixture
def provider_details() -> dict[str, str]:
    """Standard provider details for testing."""
    return {
        "provider": "test-provider",
        "model": "test-model-v1",
    }


@pytest.fixture
def mock_http_response() -> Mock:
    """Mock HTTP response for provider error testing."""
    response = Mock()
    response.status_code = 500
    response.text = "Internal Server Error"
    response.headers = {"x-request-id": "req-123"}
    return response


# --- Provider Testing Fixtures ---


@pytest.fixture
def mock_provider() -> Mock:
    """Mock LLM provider for testing."""
    provider = MagicMock()
    provider.name = "mock-provider"
    provider.complete.return_value = "test response"
    provider.complete_async.return_value = "test async response"
    provider.stream.return_value = iter(["chunk1", "chunk2", "chunk3"])
    return provider


# --- Configuration Testing Fixtures ---


@pytest.fixture
def test_config() -> dict[str, Any]:
    """Standard test configuration."""
    return {
        "model": "test-model",
        "temperature": 0.7,
        "max_tokens": 100,
        "timeout": 30.0,
        "retry_count": 3,
    }


@pytest.fixture
def invalid_config() -> dict[str, Any]:
    """Invalid configuration for error testing."""
    return {
        "model": "",  # Invalid empty model
        "temperature": 3.0,  # Invalid temperature > 2
        "max_tokens": -1,  # Invalid negative tokens
        "timeout": "not_a_number",  # Invalid type
    }


# --- Async Testing Fixtures ---


@pytest.fixture
def event_loop():
    """Create an event loop for async tests."""
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# --- Logging Testing Fixtures ---


@pytest.fixture
def capture_logs():
    """Capture log messages for testing."""
    import logging
    from io import StringIO

    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.DEBUG)

    logger = logging.getLogger("logillm")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    yield stream

    logger.removeHandler(handler)


# --- Test Data Fixtures ---


@pytest.fixture
def sample_text() -> str:
    """Sample text for testing."""
    return "The quick brown fox jumps over the lazy dog."


@pytest.fixture
def sample_json() -> dict[str, Any]:
    """Sample JSON data for testing."""
    return {
        "name": "Test Item",
        "value": 42,
        "nested": {
            "key": "value",
            "list": [1, 2, 3],
        },
    }


# --- Marker Configuration ---


def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line("markers", "unit: Unit tests (fast, isolated)")
    config.addinivalue_line(
        "markers", "integration: Integration tests (may use external resources)"
    )
    config.addinivalue_line("markers", "slow: Slow tests (>1s execution time)")
    config.addinivalue_line("markers", "asyncio: Async tests")
    # Provider availability markers (optional, avoid PyTest warnings)
    config.addinivalue_line("markers", "requires_openai: Test requires OPENAI_API_KEY to run")
    config.addinivalue_line("markers", "requires_anthropic: Test requires ANTHROPIC_API_KEY to run")
    config.addinivalue_line(
        "markers", "requires_google: Test requires GEMINI_API_KEY/GOOGLE_API_KEY to run"
    )


# Always load .env credentials before any tests use os.getenv
@pytest.fixture(autouse=True, scope="session")
def load_env_credentials_once():
    try:
        from logillm.providers.credentials import load_dotenv_if_missing

        load_dotenv_if_missing()
    except Exception:
        # Never fail test session on dotenv issues
        pass
    yield
