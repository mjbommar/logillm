"""
Shared fixtures for LogiLLM v3 logging tests.

This module provides common test fixtures, utilities, and mock objects
for testing the logging system components.
"""

import asyncio
import json
import threading
import time
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import pytest

from logillm.config import LoggingConfig, LoggingFormat, LogLevel
from logillm.logging.base import BaseStructuredLogger, LogRecord
from logillm.logging.callbacks import CallbackRegistry, Event, EventType
from logillm.logging.context import ContextManager, LoggingContext
from logillm.logging.llm import LLMRequest, LLMResponse, TokenUsage
from logillm.logging.performance import PerformanceMetrics, PerformanceMonitor


# Test data fixtures
@pytest.fixture
def sample_log_record():
    """Create a sample log record for testing."""
    return LogRecord(
        timestamp=1234567890.123,
        level="INFO",
        message="Test log message",
        logger_name="test.logger",
        module="test_module",
        function="test_function",
        line_number=42,
        request_id="req-123",
        correlation_id="corr-456",
        user_id="user-789",
        session_id="session-abc",
        data={"key": "value", "count": 10},
        tags=["test", "unit"],
        duration_ms=250.5,
        memory_mb=128.0,
        cpu_percent=15.5,
    )


@pytest.fixture
def sample_log_record_with_error():
    """Create a sample log record with error information."""
    error = ValueError("Test error message")
    return LogRecord(
        timestamp=1234567890.123,
        level="ERROR",
        message="An error occurred",
        logger_name="test.logger",
        exception=error,
        stack_trace="Traceback (most recent call last):\n  ValueError: Test error message",
    )


@pytest.fixture
def sample_logging_context():
    """Create a sample logging context for testing."""
    return LoggingContext(
        request_id="req-test-123",
        correlation_id="corr-test-456",
        user_id="user-test-789",
        session_id="session-test-abc",
        operation_name="test_operation",
        parent_operation="parent_operation",
        custom_data={"environment": "test", "version": "1.0.0"},
    )


@pytest.fixture
def sample_event():
    """Create a sample event for testing."""
    return Event(
        event_type=EventType.MODULE_START,
        timestamp=1234567890.123,
        event_id="event-123",
        module_name="test_module",
        operation_name="test_operation",
        request_id="req-123",
        correlation_id="corr-456",
        data={"param": "value"},
        tags=["test"],
        duration_ms=100.0,
    )


@pytest.fixture
def sample_llm_request():
    """Create a sample LLM request for testing."""
    return LLMRequest(
        request_id="llm-req-123",
        timestamp=1234567890.123,
        provider="openai",
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello, world!"},
        ],
        temperature=0.7,
        max_tokens=1000,
        user_id="user-123",
        tags=["test", "conversation"],
    )


@pytest.fixture
def sample_llm_response():
    """Create a sample LLM response for testing."""
    return LLMResponse(
        request_id="llm-req-123",
        timestamp=1234567890.456,
        choices=[
            {
                "message": {"role": "assistant", "content": "Hello! How can I help you?"},
                "finish_reason": "stop",
            }
        ],
        content="Hello! How can I help you?",
        usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        latency_ms=250.0,
        tokens_per_second=40.0,
    )


@pytest.fixture
def sample_performance_metrics():
    """Create sample performance metrics for testing."""
    return PerformanceMetrics(
        timestamp=1234567890.123,
        cpu_percent=45.5,
        cpu_count=8,
        load_average=[1.2, 1.5, 1.8],
        memory_percent=65.0,
        memory_used_mb=4096.0,
        memory_available_mb=2048.0,
        memory_total_mb=8192.0,
        disk_read_mb=10.5,
        disk_write_mb=5.2,
        disk_usage_percent=75.0,
        process_cpu_percent=12.5,
        process_memory_mb=256.0,
        process_threads=15,
    )


# Configuration fixtures
@pytest.fixture
def basic_logging_config():
    """Create a basic logging configuration for testing."""
    return LoggingConfig(
        level=LogLevel.INFO,
        format=LoggingFormat.JSON,
        console_enabled=True,
        file_enabled=False,
        mask_sensitive_data=True,
    )


@pytest.fixture
def debug_logging_config():
    """Create a debug logging configuration for testing."""
    return LoggingConfig(
        level=LogLevel.DEBUG,
        format=LoggingFormat.TEXT,
        console_enabled=True,
        file_enabled=True,
        mask_sensitive_data=False,
    )


@pytest.fixture
def file_logging_config(tmp_path):
    """Create a file logging configuration with temporary directory."""
    return LoggingConfig(
        level=LogLevel.INFO,
        format=LoggingFormat.JSON,
        console_enabled=False,
        file_enabled=True,
        file_path=str(tmp_path / "test.log"),
        max_file_size_mb=10,
        backup_count=3,
    )


# Mock fixtures
@pytest.fixture
def mock_logger():
    """Create a mock logger for testing."""
    mock = Mock(spec=BaseStructuredLogger)
    mock.name = "mock.logger"
    mock.log = Mock()
    mock.debug = Mock()
    mock.info = Mock()
    mock.warning = Mock()
    mock.error = Mock()
    mock.critical = Mock()
    mock.is_enabled_for = Mock(return_value=True)
    return mock


@pytest.fixture
def mock_context_manager():
    """Create a mock context manager for testing."""
    mock = Mock(spec=ContextManager)
    mock.get_current_context = Mock(return_value=LoggingContext())
    mock.set_context = Mock()
    mock.clear_context = Mock()
    mock.update_context = Mock()
    return mock


@pytest.fixture
def mock_callback_registry():
    """Create a mock callback registry for testing."""
    mock = Mock(spec=CallbackRegistry)
    mock.register_callback = Mock()
    mock.register_async_callback = Mock()
    mock.emit_event = Mock()
    return mock


@pytest.fixture
def mock_performance_monitor():
    """Create a mock performance monitor for testing."""
    mock = Mock(spec=PerformanceMonitor)
    mock.collect_metrics = Mock(return_value=PerformanceMetrics())
    mock.get_current_metrics = Mock(return_value=PerformanceMetrics())
    mock.get_average_metrics = Mock(return_value=PerformanceMetrics())
    mock.is_system_under_load = Mock(return_value=False)
    return mock


# File system fixtures
@pytest.fixture
def temp_log_file(tmp_path):
    """Create a temporary log file for testing."""
    log_file = tmp_path / "test.log"
    return str(log_file)


@pytest.fixture
def temp_jsonl_file(tmp_path):
    """Create a temporary JSONL file for testing."""
    jsonl_file = tmp_path / "test.jsonl"
    return str(jsonl_file)


@pytest.fixture
def temp_dir(tmp_path):
    """Provide a temporary directory for testing."""
    return tmp_path


# Async fixtures
@pytest.fixture
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def async_callback_registry():
    """Create an async callback registry for testing."""
    registry = CallbackRegistry()
    yield registry
    # Cleanup any running async tasks
    if hasattr(registry, "_cleanup"):
        await registry._cleanup()


# Thread safety fixtures
@pytest.fixture
def thread_barrier():
    """Create a thread barrier for synchronizing threaded tests."""
    return threading.Barrier(2)


@pytest.fixture
def thread_event():
    """Create a thread event for coordination."""
    return threading.Event()


# Sensitive data fixtures
@pytest.fixture
def sensitive_data_record():
    """Create a log record with sensitive data for masking tests."""
    return LogRecord(
        level="INFO",
        message="User registration",
        data={
            "email": "user@example.com",
            "ssn": "123-45-6789",
            "credit_card": "4111 1111 1111 1111",
            "phone": "5551234567",
            "api_key": "sk-1234567890abcdef",
            "password": "secretpassword123",
            "normal_field": "safe_value",
        },
    )


@pytest.fixture
def pii_text():
    """Sample text with PII for masking tests."""
    return (
        "Contact John Doe at john.doe@example.com or call 555-123-4567. "
        "SSN: 123-45-6789, Credit Card: 4111-1111-1111-1111. "
        "API Key: sk-1234567890abcdef"
    )


# Integration test fixtures
@pytest.fixture
def isolated_logger_registry():
    """Create an isolated logger registry for testing."""
    with patch("logillm.logging.base._logger_registry", {}):
        yield


@pytest.fixture
def isolated_context_manager():
    """Create an isolated context manager for testing."""
    with patch("logillm.logging.context._context_manager", ContextManager()):
        yield


@pytest.fixture
def isolated_callback_registry():
    """Create an isolated callback registry for testing."""
    with patch("logillm.logging.callbacks._callback_registry", CallbackRegistry()):
        yield


# Performance test fixtures
@pytest.fixture
def performance_test_data():
    """Generate data for performance testing."""
    return {
        "large_message": "x" * 10000,
        "large_data": {f"key_{i}": f"value_{i}" * 100 for i in range(100)},
        "many_records": [
            LogRecord(level="INFO", message=f"Message {i}", data={"index": i}) for i in range(1000)
        ],
    }


# Utility functions for tests
def create_test_log_records(count: int = 10, level: str = "INFO") -> List[LogRecord]:
    """Create a list of test log records."""
    records = []
    for i in range(count):
        record = LogRecord(
            timestamp=time.time() + i,
            level=level,
            message=f"Test message {i}",
            logger_name="test.logger",
            data={"index": i, "batch": "test"},
            tags=["test", f"item_{i}"],
        )
        records.append(record)
    return records


def assert_log_record_equal(actual: LogRecord, expected: LogRecord, ignore_timestamp: bool = True):
    """Assert that two log records are equal with optional timestamp ignore."""
    if ignore_timestamp:
        actual_dict = actual.to_dict()
        expected_dict = expected.to_dict()
        actual_dict.pop("timestamp", None)
        expected_dict.pop("timestamp", None)
        assert actual_dict == expected_dict
    else:
        assert actual.to_dict() == expected.to_dict()


def read_jsonl_file(file_path: str) -> List[Dict[str, Any]]:
    """Read and parse a JSONL file."""
    records = []
    with open(file_path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def wait_for_condition(condition_fn, timeout: float = 5.0, interval: float = 0.1):
    """Wait for a condition to become true with timeout."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        if condition_fn():
            return True
        time.sleep(interval)
    return False


# Pytest markers
pytest.register_assert_rewrite("tests.test_logging.conftest")


# Custom markers for test organization
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "async_test: Async tests")
    config.addinivalue_line("markers", "thread_safety: Thread safety tests")
    config.addinivalue_line("markers", "performance: Performance tests")
    config.addinivalue_line("markers", "pii_masking: PII masking tests")
