"""
Unit tests for base logger classes and structured logging utilities.

Tests cover:
- LogRecord creation and serialization
- BaseStructuredLogger functionality
- ThreadSafeLogger thread safety
- Logger registry and factory functions
- Configuration integration
- Level checking and filtering
"""

import logging
import threading
import time
from unittest.mock import Mock, patch

import pytest

from logillm.config import LoggingConfig, LogLevel
from logillm.logging.base import (
    BaseStructuredLogger,
    LogRecord,
    ThreadSafeLogger,
    create_correlation_id,
    create_request_id,
    get_logger,
)


@pytest.mark.unit
class TestLogRecord:
    """Test LogRecord functionality."""

    def test_log_record_creation(self):
        """Test LogRecord can be created with default values."""
        record = LogRecord()

        assert record.level == "INFO"
        assert record.message == ""
        assert record.logger_name == "logillm"
        assert isinstance(record.timestamp, float)
        assert record.data == {}
        assert record.tags == []
        assert record.request_id is None

    def test_log_record_with_all_fields(self, sample_log_record):
        """Test LogRecord with all fields populated."""
        record = sample_log_record

        assert record.timestamp == 1234567890.123
        assert record.level == "INFO"
        assert record.message == "Test log message"
        assert record.logger_name == "test.logger"
        assert record.module == "test_module"
        assert record.function == "test_function"
        assert record.line_number == 42
        assert record.request_id == "req-123"
        assert record.correlation_id == "corr-456"
        assert record.user_id == "user-789"
        assert record.session_id == "session-abc"
        assert record.data == {"key": "value", "count": 10}
        assert record.tags == ["test", "unit"]
        assert record.duration_ms == 250.5
        assert record.memory_mb == 128.0
        assert record.cpu_percent == 15.5

    def test_log_record_to_dict(self, sample_log_record):
        """Test LogRecord to_dict conversion."""
        record = sample_log_record
        data = record.to_dict()

        assert data["timestamp"] == 1234567890.123
        assert data["level"] == "INFO"
        assert data["message"] == "Test log message"
        assert data["logger_name"] == "test.logger"
        assert data["module"] == "test_module"
        assert data["function"] == "test_function"
        assert data["line_number"] == 42
        assert data["request_id"] == "req-123"
        assert data["correlation_id"] == "corr-456"
        assert data["user_id"] == "user-789"
        assert data["session_id"] == "session-abc"
        assert data["data"] == {"key": "value", "count": 10}
        assert data["tags"] == ["test", "unit"]
        assert data["duration_ms"] == 250.5
        assert data["memory_mb"] == 128.0
        assert data["cpu_percent"] == 15.5

    def test_log_record_to_dict_minimal(self):
        """Test LogRecord to_dict with minimal fields."""
        record = LogRecord(level="DEBUG", message="Test")
        data = record.to_dict()

        assert data["level"] == "DEBUG"
        assert data["message"] == "Test"
        assert data["logger_name"] == "logillm"
        assert "request_id" not in data  # None values excluded
        assert "duration_ms" not in data  # None values excluded

    def test_log_record_with_exception(self, sample_log_record_with_error):
        """Test LogRecord with exception information."""
        record = sample_log_record_with_error
        data = record.to_dict()

        assert data["level"] == "ERROR"
        assert data["exception"] == "Test error message"
        assert data["exception_type"] == "ValueError"
        assert "Traceback" in data["stack_trace"]


@pytest.mark.unit
class TestBaseStructuredLogger:
    """Test BaseStructuredLogger functionality."""

    def test_logger_creation_default_config(self):
        """Test logger creation with default configuration."""
        logger = BaseStructuredLogger("test.logger")

        assert logger.name == "test.logger"
        assert isinstance(logger.config, LoggingConfig)
        assert isinstance(logger._standard_logger, logging.Logger)
        assert logger._standard_logger.name == "test.logger"

    def test_logger_creation_with_config(self, basic_logging_config):
        """Test logger creation with custom configuration."""
        logger = BaseStructuredLogger("test.logger", config=basic_logging_config)

        assert logger.name == "test.logger"
        assert logger.config == basic_logging_config
        assert logger.config.level == LogLevel.INFO
        assert logger.config.mask_sensitive_data is True

    def test_logger_creation_with_standard_logger(self):
        """Test logger creation with existing standard logger."""
        standard_logger = logging.getLogger("custom.logger")
        logger = BaseStructuredLogger("test.logger", standard_logger=standard_logger)

        assert logger.name == "test.logger"
        assert logger._standard_logger == standard_logger

    def test_get_logging_level_conversion(self):
        """Test LogLevel enum to standard logging level conversion."""
        logger = BaseStructuredLogger("test")

        assert logger._get_logging_level(LogLevel.DEBUG) == logging.DEBUG
        assert logger._get_logging_level(LogLevel.INFO) == logging.INFO
        assert logger._get_logging_level(LogLevel.WARNING) == logging.WARNING
        assert logger._get_logging_level(LogLevel.ERROR) == logging.ERROR
        assert logger._get_logging_level(LogLevel.CRITICAL) == logging.CRITICAL

    def test_is_enabled_for_string_level(self):
        """Test is_enabled_for with string level."""
        config = LoggingConfig(level=LogLevel.WARNING)
        logger = BaseStructuredLogger("test", config=config)

        assert logger.is_enabled_for("CRITICAL") is True
        assert logger.is_enabled_for("ERROR") is True
        assert logger.is_enabled_for("WARNING") is True
        assert logger.is_enabled_for("INFO") is False
        assert logger.is_enabled_for("DEBUG") is False

    def test_is_enabled_for_enum_level(self):
        """Test is_enabled_for with LogLevel enum."""
        config = LoggingConfig(level=LogLevel.INFO)
        logger = BaseStructuredLogger("test", config=config)

        assert logger.is_enabled_for(LogLevel.CRITICAL) is True
        assert logger.is_enabled_for(LogLevel.ERROR) is True
        assert logger.is_enabled_for(LogLevel.WARNING) is True
        assert logger.is_enabled_for(LogLevel.INFO) is True
        assert logger.is_enabled_for(LogLevel.DEBUG) is False

    def test_log_record_filtering(self):
        """Test that log records are filtered by level."""
        config = LoggingConfig(level=LogLevel.WARNING)
        logger = BaseStructuredLogger("test", config=config)

        # Mock the _process_record method to track calls
        logger._process_record = Mock()

        # These should not be processed
        logger.log(LogRecord(level="DEBUG", message="Debug message"))
        logger.log(LogRecord(level="INFO", message="Info message"))

        # These should be processed
        logger.log(LogRecord(level="WARNING", message="Warning message"))
        logger.log(LogRecord(level="ERROR", message="Error message"))

        assert logger._process_record.call_count == 2

    @patch("logillm.logging.base.enhance_log_record")
    def test_process_record_calls_enhance(self, mock_enhance):
        """Test that _process_record calls enhance_log_record."""
        logger = BaseStructuredLogger("test")
        record = LogRecord(level="INFO", message="Test")
        mock_enhance.return_value = record

        logger._process_record(record)

        mock_enhance.assert_called_once()

    def test_convenience_methods(self):
        """Test convenience logging methods."""
        logger = BaseStructuredLogger("test")
        logger._log_with_level = Mock()

        logger.debug("Debug message", extra="data")
        logger.info("Info message", extra="data")
        logger.warning("Warning message", extra="data")
        logger.error("Error message", extra="data")
        logger.critical("Critical message", extra="data")

        assert logger._log_with_level.call_count == 5

        # Check the calls
        calls = logger._log_with_level.call_args_list
        assert calls[0][0] == ("DEBUG", "Debug message")
        assert calls[1][0] == ("INFO", "Info message")
        assert calls[2][0] == ("WARNING", "Warning message")
        assert calls[3][0] == ("ERROR", "Error message")
        assert calls[4][0] == ("CRITICAL", "Critical message")

    def test_log_with_level_creates_record(self):
        """Test that _log_with_level creates and logs a record."""
        logger = BaseStructuredLogger("test")
        logger.log = Mock()

        logger._log_with_level("INFO", "Test message", extra_field="value")

        logger.log.assert_called_once()
        record = logger.log.call_args[0][0]
        assert isinstance(record, LogRecord)
        assert record.level == "INFO"
        assert record.message == "Test message"
        assert record.extra_field == "value"


@pytest.mark.unit
class TestThreadSafeLogger:
    """Test ThreadSafeLogger functionality."""

    def test_thread_safe_logger_creation(self):
        """Test ThreadSafeLogger inherits from BaseStructuredLogger."""
        logger = ThreadSafeLogger("test.logger")

        assert isinstance(logger, BaseStructuredLogger)
        assert hasattr(logger, "_thread_local")
        assert logger.name == "test.logger"

    def test_set_and_get_context(self):
        """Test setting and getting thread-local context."""
        logger = ThreadSafeLogger("test")

        # Initially no context
        context = logger.get_context()
        assert context == {}

        # Set context
        logger.set_context(request_id="req-123", user_id="user-456")
        context = logger.get_context()

        assert context["request_id"] == "req-123"
        assert context["user_id"] == "user-456"

    def test_clear_context(self):
        """Test clearing thread-local context."""
        logger = ThreadSafeLogger("test")

        # Set some context
        logger.set_context(request_id="req-123")
        assert logger.get_context() == {"request_id": "req-123"}

        # Clear context
        logger.clear_context()
        assert logger.get_context() == {}

    def test_process_record_merges_context(self):
        """Test that _process_record merges thread-local context."""
        logger = ThreadSafeLogger("test")

        # Set thread-local context
        logger.set_context(
            request_id="thread-req",
            correlation_id="thread-corr",
            user_id="thread-user",
            session_id="thread-session",
        )

        # Create record without context
        record = LogRecord(level="INFO", message="Test")

        # Mock the parent's _process_record to capture the record
        with patch.object(BaseStructuredLogger, "_process_record") as mock_process:
            logger._process_record(record)

            mock_process.assert_called_once()
            processed_record = mock_process.call_args[0][0]

            # Check that context was merged
            assert processed_record.request_id == "thread-req"
            assert processed_record.correlation_id == "thread-corr"
            assert processed_record.user_id == "thread-user"
            assert processed_record.session_id == "thread-session"

    def test_process_record_preserves_existing_context(self):
        """Test that existing record context is preserved over thread context."""
        logger = ThreadSafeLogger("test")

        # Set thread-local context
        logger.set_context(request_id="thread-req", user_id="thread-user")

        # Create record with existing context
        record = LogRecord(
            level="INFO",
            message="Test",
            request_id="record-req",  # This should be preserved
            user_id=None,  # This should use thread context
        )

        with patch.object(BaseStructuredLogger, "_process_record") as mock_process:
            logger._process_record(record)

            processed_record = mock_process.call_args[0][0]

            # Existing context preserved
            assert processed_record.request_id == "record-req"
            # Missing context filled from thread
            assert processed_record.user_id == "thread-user"


@pytest.mark.unit
@pytest.mark.thread_safety
class TestThreadSafety:
    """Test thread safety of logging components."""

    def test_thread_safe_logger_isolation(self):
        """Test that ThreadSafeLogger isolates context between threads."""
        logger = ThreadSafeLogger("test")
        results = {}

        def worker(thread_id: str):
            # Set thread-specific context
            logger.set_context(request_id=f"req-{thread_id}", user_id=f"user-{thread_id}")

            # Small delay to ensure threads are running concurrently
            time.sleep(0.1)

            # Get context and store result
            context = logger.get_context()
            results[thread_id] = context

        # Create and start threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=worker, args=[str(i)])
            threads.append(thread)
            thread.start()

        # Wait for all threads
        for thread in threads:
            thread.join()

        # Verify isolation
        assert len(results) == 3
        assert results["0"]["request_id"] == "req-0"
        assert results["1"]["request_id"] == "req-1"
        assert results["2"]["request_id"] == "req-2"
        assert results["0"]["user_id"] == "user-0"
        assert results["1"]["user_id"] == "user-1"
        assert results["2"]["user_id"] == "user-2"

    def test_logger_registry_thread_safety(self):
        """Test that logger registry is thread-safe."""
        logger_names = []

        def create_logger(name: str):
            logger = get_logger(name)
            logger_names.append(logger.name)

        # Create loggers from multiple threads
        threads = []
        for i in range(10):
            thread = threading.Thread(target=create_logger, args=[f"test-{i}"])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All loggers should be created
        assert len(logger_names) == 10
        assert all(name in logger_names for name in [f"test-{i}" for i in range(10)])

    def test_concurrent_logging(self):
        """Test concurrent logging operations."""
        logger = ThreadSafeLogger("test")
        log_calls = []

        # Mock log method to track calls
        original_log = logger.log

        def mock_log(record):
            log_calls.append((threading.current_thread().name, record.message))
            return original_log(record)

        logger.log = mock_log

        def log_messages(thread_id: str):
            for i in range(5):
                logger.info(f"Message {i} from thread {thread_id}")
                time.sleep(0.01)  # Small delay

        # Start multiple threads logging concurrently
        threads = []
        for i in range(3):
            thread = threading.Thread(target=log_messages, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Should have 15 log calls total (3 threads × 5 messages each)
        assert len(log_calls) == 15

        # Check messages from each thread
        thread_messages = {}
        for thread_name, message in log_calls:
            if thread_name not in thread_messages:
                thread_messages[thread_name] = []
            thread_messages[thread_name].append(message)

        assert len(thread_messages) == 3  # 3 different threads


@pytest.mark.unit
class TestLoggerRegistry:
    """Test logger registry and factory functions."""

    def test_get_logger_creates_new_logger(self, isolated_logger_registry):
        """Test that get_logger creates new logger."""
        logger = get_logger("new.logger")

        assert isinstance(logger, ThreadSafeLogger)  # Default is thread-safe
        assert logger.name == "new.logger"

    def test_get_logger_returns_existing_logger(self, isolated_logger_registry):
        """Test that get_logger returns existing logger for same name."""
        logger1 = get_logger("test.logger")
        logger2 = get_logger("test.logger")

        assert logger1 is logger2  # Same instance

    def test_get_logger_with_config(self, isolated_logger_registry, basic_logging_config):
        """Test get_logger with custom configuration."""
        logger = get_logger("test.logger", config=basic_logging_config)

        assert logger.config == basic_logging_config
        assert logger.config.level == LogLevel.INFO

    def test_get_logger_thread_safe_flag(self, isolated_logger_registry):
        """Test get_logger with thread_safe flag."""
        # Thread-safe logger (default)
        thread_safe_logger = get_logger("thread.safe", thread_safe=True)
        assert isinstance(thread_safe_logger, ThreadSafeLogger)

        # Non-thread-safe logger
        basic_logger = get_logger("basic.logger", thread_safe=False)
        assert isinstance(basic_logger, BaseStructuredLogger)
        assert not isinstance(basic_logger, ThreadSafeLogger)


@pytest.mark.unit
class TestUtilityFunctions:
    """Test utility functions."""

    def test_create_request_id(self):
        """Test create_request_id generates unique IDs."""
        id1 = create_request_id()
        id2 = create_request_id()

        assert isinstance(id1, str)
        assert isinstance(id2, str)
        assert id1 != id2
        assert len(id1) > 0
        assert len(id2) > 0

    def test_create_correlation_id(self):
        """Test create_correlation_id generates unique IDs."""
        id1 = create_correlation_id()
        id2 = create_correlation_id()

        assert isinstance(id1, str)
        assert isinstance(id2, str)
        assert id1 != id2
        assert len(id1) > 0
        assert len(id2) > 0

    def test_ids_are_uuid_format(self):
        """Test that generated IDs are valid UUID format."""
        import re

        uuid_pattern = re.compile(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
        )

        request_id = create_request_id()
        correlation_id = create_correlation_id()

        assert uuid_pattern.match(request_id)
        assert uuid_pattern.match(correlation_id)


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_log_record_with_none_values(self):
        """Test LogRecord handles None values correctly."""
        record = LogRecord(level="INFO", message="Test", request_id=None, data=None, tags=None)

        data = record.to_dict()
        assert "request_id" not in data
        assert data["data"] == {}  # Default factory
        assert data["tags"] == []  # Default factory

    def test_logger_with_invalid_level(self):
        """Test logger behavior with invalid level strings."""
        logger = BaseStructuredLogger("test")

        # Should handle gracefully by converting to uppercase
        assert logger.is_enabled_for("info") is True  # Converted to INFO
        assert logger.is_enabled_for("DEBUG") is False  # Standard DEBUG

    def test_empty_logger_name(self):
        """Test logger creation with empty name."""
        logger = BaseStructuredLogger("")

        assert logger.name == ""
        assert isinstance(logger._standard_logger, logging.Logger)

    def test_log_record_with_circular_references(self):
        """Test LogRecord handles circular references in data."""
        circular_data = {"self": None}
        circular_data["self"] = circular_data

        record = LogRecord(level="INFO", message="Test", data=circular_data)

        # Should not raise exception when converting to dict
        data = record.to_dict()
        assert "data" in data
        # The circular reference should be handled by the serialization process

    def test_thread_safe_logger_without_context(self):
        """Test ThreadSafeLogger when no thread-local context is set."""
        logger = ThreadSafeLogger("test")

        # Should return empty dict when no context set
        context = logger.get_context()
        assert context == {}

        # Should handle process_record without context
        record = LogRecord(level="INFO", message="Test")
        with patch.object(BaseStructuredLogger, "_process_record"):
            logger._process_record(record)  # Should not raise exception
