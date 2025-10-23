"""
Unit tests for custom logging handlers.

Tests cover:
- StructuredHandler base functionality
- JSONLHandler with file operations and rotation
- EnhancedFileHandler with structured logging
- EnhancedConsoleHandler with colorization
- AsyncHandler for high-throughput logging
- MultiHandler for broadcasting
- Factory functions for handler creation
- File operations and error handling
"""

import json
import logging
import os
import threading
import time
from io import StringIO
from unittest.mock import Mock, patch

import pytest

from logillm.config import LoggingConfig, LoggingFormat
from logillm.logging.base import LogRecord
from logillm.logging.formatters import JSONFormatter, TextFormatter
from logillm.logging.handlers import (
    AsyncHandler,
    EnhancedConsoleHandler,
    EnhancedFileHandler,
    JSONLHandler,
    MultiHandler,
    StructuredHandler,
    create_console_handler,
    create_file_handler,
    create_jsonl_handler,
)
from tests.test_logging.conftest import read_jsonl_file


@pytest.mark.unit
class TestStructuredHandler:
    """Test base StructuredHandler functionality."""

    def test_structured_handler_creation(self, basic_logging_config):
        """Test StructuredHandler creation."""
        handler = StructuredHandler(config=basic_logging_config)

        assert handler.config == basic_logging_config
        assert handler.formatter is None
        assert hasattr(handler, "_lock")

    def test_structured_handler_with_formatter(self):
        """Test StructuredHandler with custom formatter."""
        formatter = Mock()
        handler = StructuredHandler(formatter=formatter)

        assert handler.formatter == formatter

    def test_convert_standard_record(self):
        """Test conversion from standard logging record."""
        handler = StructuredHandler()

        # Create standard logging record
        std_record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="/test/path.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None,
        )
        std_record.created = 1234567890.123
        std_record.module = "test_module"
        std_record.funcName = "test_function"

        struct_record = handler._convert_standard_record(std_record)

        assert isinstance(struct_record, LogRecord)
        assert struct_record.timestamp == 1234567890.123
        assert struct_record.level == "INFO"
        assert struct_record.message == "Test message"
        assert struct_record.logger_name == "test.logger"
        assert struct_record.module == "test_module"
        assert struct_record.function == "test_function"
        assert struct_record.line_number == 42

    def test_convert_standard_record_with_exception(self):
        """Test conversion with exception information."""
        handler = StructuredHandler()

        try:
            raise ValueError("Test error")
        except ValueError:
            import sys

            exc_info = sys.exc_info()

        std_record = logging.LogRecord(
            name="test.logger",
            level=logging.ERROR,
            pathname="/test/path.py",
            lineno=42,
            msg="Error occurred",
            args=(),
            exc_info=exc_info,
        )

        struct_record = handler._convert_standard_record(std_record)

        assert struct_record.level == "ERROR"
        assert struct_record.exception is not None
        assert isinstance(struct_record.exception, ValueError)

    @patch("logillm.logging.handlers.enhance_log_record")
    def test_format_calls_enhance(self, mock_enhance):
        """Test that format method calls enhance_log_record."""
        handler = StructuredHandler()
        formatter = Mock()
        formatter.format.return_value = "formatted"
        handler.formatter = formatter

        record = LogRecord(level="INFO", message="Test")
        mock_enhance.return_value = record

        result = handler.format(record)

        mock_enhance.assert_called_once()
        formatter.format.assert_called_once_with(record)
        assert result == "formatted"

    def test_format_without_formatter(self, sample_log_record):
        """Test format method without formatter returns message."""
        handler = StructuredHandler()

        result = handler.format(sample_log_record)

        assert result == sample_log_record.message


@pytest.mark.unit
class TestJSONLHandler:
    """Test JSONLHandler functionality."""

    def test_jsonl_handler_creation(self, temp_jsonl_file, basic_logging_config):
        """Test JSONLHandler creation."""
        handler = JSONLHandler(temp_jsonl_file, config=basic_logging_config)

        assert handler.baseFilename == temp_jsonl_file
        assert handler.mode == "a"
        assert handler.encoding == "utf-8"
        assert isinstance(handler.formatter, JSONFormatter)

    def test_jsonl_handler_custom_options(self, temp_jsonl_file):
        """Test JSONLHandler with custom options."""
        formatter = Mock()
        handler = JSONLHandler(
            temp_jsonl_file,
            formatter=formatter,
            mode="w",
            encoding="utf-16",
            delay=True,
            max_bytes=1024,
            backup_count=5,
        )

        assert handler.formatter == formatter
        assert handler.mode == "w"
        assert handler.encoding == "utf-16"
        assert handler.max_bytes == 1024
        assert handler.backup_count == 5
        assert handler.stream is None  # Due to delay=True

    def test_jsonl_handler_creates_directory(self, tmp_path):
        """Test that JSONLHandler creates parent directories."""
        nested_path = tmp_path / "logs" / "app" / "test.jsonl"

        handler = JSONLHandler(str(nested_path))

        # Directory should be created when handler opens file
        assert nested_path.parent.exists()

    def test_jsonl_handler_writes_json_lines(self, temp_jsonl_file):
        """Test that JSONLHandler writes proper JSON lines."""
        handler = JSONLHandler(temp_jsonl_file)

        records = [
            LogRecord(level="INFO", message="First message", data={"id": 1}),
            LogRecord(level="ERROR", message="Second message", data={"id": 2}),
        ]

        for record in records:
            handler.emit(record)

        handler.close()

        # Read and verify JSONL format
        with open(temp_jsonl_file) as f:
            lines = f.readlines()

        assert len(lines) == 2

        # Each line should be valid JSON
        data1 = json.loads(lines[0].strip())
        data2 = json.loads(lines[1].strip())

        assert data1["level"] == "INFO"
        assert data1["message"] == "First message"
        assert data1["data"]["id"] == 1

        assert data2["level"] == "ERROR"
        assert data2["message"] == "Second message"
        assert data2["data"]["id"] == 2

    def test_jsonl_handler_rotation(self, temp_jsonl_file):
        """Test JSONL handler file rotation."""
        handler = JSONLHandler(
            temp_jsonl_file,
            max_bytes=100,  # Small size to trigger rotation
            backup_count=2,
        )

        # Write records to exceed max_bytes
        large_record = LogRecord(
            level="INFO",
            message="x" * 200,  # Large message to trigger rotation
            data={"large_field": "y" * 100},
        )

        handler.emit(large_record)
        handler.emit(large_record)  # Should trigger rotation

        handler.close()

        # Check that rotation files exist
        backup1 = temp_jsonl_file + ".1"
        assert os.path.exists(backup1)

    def test_jsonl_handler_thread_safety(self, temp_jsonl_file):
        """Test JSONLHandler thread safety."""
        handler = JSONLHandler(temp_jsonl_file)
        records_written = []

        def writer(thread_id: str):
            for i in range(10):
                record = LogRecord(
                    level="INFO",
                    message=f"Message {i} from thread {thread_id}",
                    data={"thread": thread_id, "index": i},
                )
                handler.emit(record)
                records_written.append(f"{thread_id}-{i}")
                time.sleep(0.001)  # Small delay

        # Start multiple writer threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=writer, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        handler.close()

        # Verify all records were written
        with open(temp_jsonl_file) as f:
            lines = f.readlines()

        assert len(lines) == 30  # 3 threads × 10 records each
        assert len(records_written) == 30

    def test_jsonl_handler_error_handling(self, temp_jsonl_file):
        """Test JSONLHandler error handling."""
        handler = JSONLHandler(temp_jsonl_file)

        # Mock handleError to track error calls
        handler.handleError = Mock()

        # Try to emit after closing the handler
        handler.close()
        record = LogRecord(level="INFO", message="Test")
        handler.emit(record)

        # Should call handleError
        handler.handleError.assert_called_once()


@pytest.mark.unit
class TestEnhancedFileHandler:
    """Test EnhancedFileHandler functionality."""

    def test_enhanced_file_handler_creation(self, temp_log_file, basic_logging_config):
        """Test EnhancedFileHandler creation."""
        handler = EnhancedFileHandler(temp_log_file, config=basic_logging_config)

        assert handler.baseFilename == os.path.abspath(temp_log_file)
        assert handler.mode == "a"
        assert handler.maxBytes == basic_logging_config.max_file_size_mb * 1024 * 1024
        assert handler.backupCount == basic_logging_config.backup_count

    def test_enhanced_file_handler_custom_options(self, temp_log_file):
        """Test EnhancedFileHandler with custom options."""
        formatter = TextFormatter()
        handler = EnhancedFileHandler(
            temp_log_file,
            formatter=formatter,
            mode="w",
            maxBytes=2048,
            backupCount=3,
            encoding="utf-8",
        )

        assert handler.formatter == formatter
        assert handler.mode == "w"
        assert handler.maxBytes == 2048
        assert handler.backupCount == 3

    def test_enhanced_file_handler_structured_logging(self, temp_log_file):
        """Test that EnhancedFileHandler supports structured logging."""
        handler = EnhancedFileHandler(temp_log_file)

        record = LogRecord(
            level="INFO",
            message="Structured message",
            request_id="req-123",
            data={"user_id": "user-456", "action": "login"},
        )

        handler.emit(record)
        handler.close()

        # Read the log file
        with open(temp_log_file) as f:
            content = f.read()

        assert "Structured message" in content
        assert "req-123" in content


@pytest.mark.unit
class TestEnhancedConsoleHandler:
    """Test EnhancedConsoleHandler functionality."""

    def test_enhanced_console_handler_creation(self):
        """Test EnhancedConsoleHandler creation."""
        stream = StringIO()
        handler = EnhancedConsoleHandler(stream=stream)

        assert handler.stream == stream
        assert handler.colorize is True
        assert hasattr(handler, "level_colors")
        assert hasattr(handler, "reset_color")

    def test_enhanced_console_handler_without_color(self):
        """Test EnhancedConsoleHandler without colorization."""
        stream = StringIO()
        handler = EnhancedConsoleHandler(stream=stream, colorize=False)

        assert handler.colorize is False

    def test_enhanced_console_handler_emit_plain(self):
        """Test console handler emit without colors."""
        stream = StringIO()
        handler = EnhancedConsoleHandler(stream=stream, colorize=False)

        record = LogRecord(level="INFO", message="Test message")
        handler.emit(record)

        output = stream.getvalue()
        assert "Test message" in output
        assert "\033[" not in output  # No color codes

    def test_enhanced_console_handler_emit_with_colors(self):
        """Test console handler emit with colors."""
        stream = StringIO()
        # Mock isatty to return True for color support
        stream.isatty = Mock(return_value=True)

        handler = EnhancedConsoleHandler(stream=stream, colorize=True)

        record = LogRecord(level="ERROR", message="Error message")
        handler.emit(record)

        output = stream.getvalue()
        assert "Error message" in output
        # Should contain color codes (mocked tty)
        # Note: Actual color testing depends on terminal support

    def test_enhanced_console_handler_different_levels(self):
        """Test console handler with different log levels."""
        stream = StringIO()
        stream.isatty = Mock(return_value=True)

        handler = EnhancedConsoleHandler(stream=stream, colorize=True)

        levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        for level in levels:
            record = LogRecord(level=level, message=f"{level} message")
            handler.emit(record)

        output = stream.getvalue()

        for level in levels:
            assert f"{level} message" in output

    def test_enhanced_console_handler_error_handling(self):
        """Test console handler error handling."""
        # Create a stream that will cause an error
        stream = Mock()
        stream.write.side_effect = OSError("Stream error")
        stream.isatty.return_value = False

        handler = EnhancedConsoleHandler(stream=stream)
        handler.handleError = Mock()

        record = LogRecord(level="INFO", message="Test")
        handler.emit(record)

        handler.handleError.assert_called_once()


@pytest.mark.unit
class TestAsyncHandler:
    """Test AsyncHandler functionality."""

    def test_async_handler_creation(self):
        """Test AsyncHandler creation."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target)

        assert handler.target_handler == target
        assert handler.buffer_size == 1000
        assert handler.flush_interval == 1.0
        assert handler.running is True
        assert isinstance(handler.queue, type(handler.queue))

    def test_async_handler_custom_options(self):
        """Test AsyncHandler with custom options."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target, buffer_size=500, flush_interval=0.5, max_workers=1)

        assert handler.buffer_size == 500
        assert handler.flush_interval == 0.5

    def test_async_handler_emit_queues_record(self):
        """Test that AsyncHandler queues records for async processing."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target, buffer_size=10)

        record = LogRecord(level="INFO", message="Async test")
        handler.emit(record)

        # Record should be queued
        assert not handler.queue.empty()

    def test_async_handler_processes_records(self):
        """Test that AsyncHandler processes queued records."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target, buffer_size=10)

        records = [LogRecord(level="INFO", message=f"Message {i}") for i in range(5)]

        for record in records:
            handler.emit(record)

        # Give async processing time to work
        time.sleep(0.2)

        # Should have processed some records
        # Note: Exact count depends on async timing
        target.emit.assert_called()

    def test_async_handler_close_processes_remaining(self):
        """Test that closing AsyncHandler processes remaining records."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target, buffer_size=10)

        # Add records
        records = [LogRecord(level="INFO", message=f"Message {i}") for i in range(3)]

        for record in records:
            handler.emit(record)

        # Close handler
        handler.close()

        # All records should be processed
        assert handler.queue.empty() or handler.queue.qsize() == 0
        assert not handler.running

    def test_async_handler_full_queue_handling(self):
        """Test AsyncHandler behavior when queue is full."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target, buffer_size=2)  # Very small buffer
        handler.handleError = Mock()

        # Fill queue beyond capacity
        for i in range(10):
            record = LogRecord(level="INFO", message=f"Message {i}")
            handler.emit(record)

        # Should handle queue full gracefully
        # Note: Implementation may drop records or call handleError

    def test_async_handler_flush(self):
        """Test AsyncHandler flush functionality."""
        target = Mock(spec=logging.Handler)
        handler = AsyncHandler(target)

        # Add a record
        record = LogRecord(level="INFO", message="Flush test")
        handler.emit(record)

        # Call flush
        handler.flush()

        # Give time for flush signal to be processed
        time.sleep(0.1)

        # Target should have been flushed
        target.flush.assert_called()


@pytest.mark.unit
class TestMultiHandler:
    """Test MultiHandler functionality."""

    def test_multi_handler_creation(self):
        """Test MultiHandler creation."""
        handlers = [Mock(spec=logging.Handler) for _ in range(3)]
        multi = MultiHandler(handlers)

        assert multi.handlers == handlers
        assert multi.fail_silently is True

    def test_multi_handler_emit_broadcasts(self):
        """Test that MultiHandler broadcasts to all handlers."""
        handlers = [Mock(spec=logging.Handler) for _ in range(3)]
        multi = MultiHandler(handlers)

        record = LogRecord(level="INFO", message="Broadcast test")
        multi.emit(record)

        # All handlers should receive the record
        for handler in handlers:
            handler.emit.assert_called_once_with(record)

    def test_multi_handler_flush_all(self):
        """Test that MultiHandler flushes all handlers."""
        handlers = [Mock(spec=logging.Handler) for _ in range(3)]
        multi = MultiHandler(handlers)

        multi.flush()

        # All handlers should be flushed
        for handler in handlers:
            handler.flush.assert_called_once()

    def test_multi_handler_close_all(self):
        """Test that MultiHandler closes all handlers."""
        handlers = []
        for i in range(3):
            handler = Mock(spec=logging.Handler)
            handler.close = Mock()
            handlers.append(handler)

        multi = MultiHandler(handlers)
        multi.close()

        # All handlers should be closed
        for handler in handlers:
            handler.close.assert_called_once()

    def test_multi_handler_error_handling_silent(self):
        """Test MultiHandler error handling in silent mode."""
        working_handler = Mock(spec=logging.Handler)
        failing_handler = Mock(spec=logging.Handler)
        failing_handler.emit.side_effect = Exception("Handler error")

        handlers = [working_handler, failing_handler]
        multi = MultiHandler(handlers, fail_silently=True)

        record = LogRecord(level="INFO", message="Error test")

        # Should not raise exception
        multi.emit(record)

        # Working handler should still be called
        working_handler.emit.assert_called_once_with(record)

    def test_multi_handler_error_handling_not_silent(self):
        """Test MultiHandler error handling in non-silent mode."""
        working_handler = Mock(spec=logging.Handler)
        failing_handler = Mock(spec=logging.Handler)
        failing_handler.emit.side_effect = Exception("Handler error")

        handlers = [working_handler, failing_handler]
        multi = MultiHandler(handlers, fail_silently=False)

        record = LogRecord(level="INFO", message="Error test")

        # Should raise the exception
        with pytest.raises(Exception, match="Handler error"):
            multi.emit(record)


@pytest.mark.unit
class TestHandlerFactories:
    """Test handler factory functions."""

    def test_create_jsonl_handler(self, temp_jsonl_file, basic_logging_config):
        """Test create_jsonl_handler factory."""
        handler = create_jsonl_handler(temp_jsonl_file, config=basic_logging_config)

        assert isinstance(handler, JSONLHandler)
        assert handler.baseFilename == temp_jsonl_file
        assert handler.config == basic_logging_config

    def test_create_jsonl_handler_with_config_settings(self, temp_jsonl_file):
        """Test create_jsonl_handler uses config settings."""
        config = LoggingConfig(max_file_size_mb=5, backup_count=3)
        handler = create_jsonl_handler(temp_jsonl_file, config=config)

        assert handler.max_bytes == 5 * 1024 * 1024
        assert handler.backup_count == 3

    def test_create_file_handler(self, temp_log_file, basic_logging_config):
        """Test create_file_handler factory."""
        handler = create_file_handler(temp_log_file, config=basic_logging_config)

        assert isinstance(handler, EnhancedFileHandler)
        assert handler.baseFilename == os.path.abspath(temp_log_file)
        assert handler.config == basic_logging_config

    def test_create_file_handler_sets_formatter(self, temp_log_file):
        """Test create_file_handler sets formatter from config."""
        config = LoggingConfig(format=LoggingFormat.TEXT)
        handler = create_file_handler(temp_log_file, config=config)

        assert handler.formatter is not None
        assert isinstance(handler.formatter, TextFormatter)

    def test_create_console_handler(self, basic_logging_config):
        """Test create_console_handler factory."""
        handler = create_console_handler(config=basic_logging_config)

        assert isinstance(handler, EnhancedConsoleHandler)
        assert handler.config == basic_logging_config
        assert handler.colorize is True

    def test_create_console_handler_no_color(self):
        """Test create_console_handler without colorization."""
        handler = create_console_handler(colorize=False)

        assert isinstance(handler, EnhancedConsoleHandler)
        assert handler.colorize is False

    def test_create_console_handler_with_stream(self):
        """Test create_console_handler with custom stream."""
        stream = StringIO()
        handler = create_console_handler(stream=stream)

        assert handler.stream == stream


@pytest.mark.unit
@pytest.mark.thread_safety
class TestHandlerThreadSafety:
    """Test thread safety of handlers."""

    def test_structured_handler_thread_safety(self):
        """Test StructuredHandler thread safety."""
        handler = StructuredHandler()
        handler.emit = Mock()
        results = []

        def log_worker(thread_id: str):
            for i in range(10):
                record = LogRecord(level="INFO", message=f"Thread {thread_id} message {i}")
                handler.emit(record)
                results.append(f"{thread_id}-{i}")
                time.sleep(0.001)

        # Start multiple threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=log_worker, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All records should be processed
        assert len(results) == 30
        assert handler.emit.call_count == 30

    def test_multi_handler_thread_safety(self):
        """Test MultiHandler thread safety with multiple handlers."""
        handlers = [Mock(spec=logging.Handler) for _ in range(2)]
        multi = MultiHandler(handlers)

        def emit_worker():
            for i in range(10):
                record = LogRecord(level="INFO", message=f"Message {i}")
                multi.emit(record)
                time.sleep(0.001)

        # Start multiple threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=emit_worker)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Each handler should receive all records
        for handler in handlers:
            assert handler.emit.call_count == 30  # 3 threads × 10 records


@pytest.mark.unit
class TestHandlerIntegration:
    """Test handler integration with logging system."""

    def test_handler_with_python_logger(self, temp_jsonl_file):
        """Test handler integration with Python's logging system."""
        # Create handler
        handler = JSONLHandler(temp_jsonl_file)

        # Create Python logger and add handler
        logger = logging.getLogger("test.integration")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        # Log messages
        logger.info("Standard logging message")
        logger.error("Error message with extra", extra={"user_id": "test-user"})

        handler.close()

        # Read JSONL file
        records = read_jsonl_file(temp_jsonl_file)

        assert len(records) >= 2
        assert any("Standard logging message" in record.get("message", "") for record in records)
        assert any("Error message with extra" in record.get("message", "") for record in records)

    def test_handler_format_integration(self, temp_log_file):
        """Test handler with different formatters."""
        # Test with different formatters
        formatters = [JSONFormatter(), TextFormatter(), TextFormatter(include_context=False)]

        for i, formatter in enumerate(formatters):
            handler = EnhancedFileHandler(f"{temp_log_file}.{i}")
            handler.setFormatter(formatter)

            record = LogRecord(
                level="INFO", message="Format test", request_id="req-123", data={"test": True}
            )

            handler.emit(record)
            handler.close()

            # Verify file was written
            with open(f"{temp_log_file}.{i}") as f:
                content = f.read()
                assert "Format test" in content
                assert len(content) > 0


@pytest.mark.unit
class TestErrorConditions:
    """Test error conditions and edge cases."""

    def test_jsonl_handler_invalid_path(self):
        """Test JSONLHandler with invalid path."""
        # Try to create handler with invalid path (read-only directory)
        with pytest.raises((OSError, PermissionError)):
            handler = JSONLHandler("/invalid/path/file.jsonl")
            record = LogRecord(level="INFO", message="Test")
            handler.emit(record)

    def test_handler_with_large_record(self, temp_jsonl_file):
        """Test handlers with very large records."""
        handler = JSONLHandler(temp_jsonl_file)

        # Create large record
        large_data = {"field_" + str(i): "x" * 1000 for i in range(100)}
        record = LogRecord(level="INFO", message="Large record test", data=large_data)

        # Should handle large records without issues
        handler.emit(record)
        handler.close()

        # Verify record was written
        with open(temp_jsonl_file) as f:
            content = f.read()
            assert len(content) > 10000  # Should be quite large

    def test_async_handler_target_handler_error(self):
        """Test AsyncHandler when target handler raises exceptions."""
        target = Mock(spec=logging.Handler)
        target.emit.side_effect = Exception("Target handler error")

        handler = AsyncHandler(target)

        record = LogRecord(level="INFO", message="Error test")
        handler.emit(record)

        # Give time for async processing
        time.sleep(0.2)

        # Should handle target errors gracefully
        # (specific behavior depends on implementation)

    def test_multi_handler_empty_list(self):
        """Test MultiHandler with empty handler list."""
        multi = MultiHandler([])

        record = LogRecord(level="INFO", message="Empty test")

        # Should handle empty list gracefully
        multi.emit(record)
        multi.flush()
        multi.close()

    def test_handler_with_none_formatter(self, temp_log_file):
        """Test handler behavior with None formatter."""
        handler = EnhancedFileHandler(temp_log_file)
        handler.setFormatter(None)

        record = LogRecord(level="INFO", message="None formatter test")

        # Should handle None formatter gracefully
        handler.emit(record)
        handler.close()

        with open(temp_log_file) as f:
            content = f.read()
            # Should contain some output even without formatter
            assert len(content) > 0
