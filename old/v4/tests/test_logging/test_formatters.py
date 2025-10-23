"""
Unit tests for log formatters and PII masking functionality.

Tests cover:
- Base LogFormatter functionality
- JSONFormatter with structured data
- TextFormatter with human-readable output
- CompactFormatter for minimal logs
- StructuredFormatter with key-value pairs
- PII masking and sensitive data protection
- Formatter factory functions
- Configuration integration
"""

import json
from datetime import datetime

import pytest

from logillm.config import LoggingConfig, LoggingFormat
from logillm.logging.base import LogRecord
from logillm.logging.formatters import (
    CompactFormatter,
    JSONFormatter,
    LogFormatter,
    StructuredFormatter,
    TextFormatter,
    get_compact_formatter,
    get_formatter,
    get_json_formatter,
    get_text_formatter,
)


@pytest.mark.unit
class TestLogFormatter:
    """Test base LogFormatter functionality."""

    def test_log_formatter_is_abstract(self):
        """Test that LogFormatter cannot be instantiated directly."""
        with pytest.raises(TypeError):
            LogFormatter()

    def test_log_formatter_with_config(self, basic_logging_config):
        """Test LogFormatter subclass with configuration."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter(config=basic_logging_config)

        assert formatter.config == basic_logging_config
        assert formatter.mask_sensitive is True
        assert formatter.sensitive_fields == basic_logging_config.sensitive_fields

    def test_mask_sensitive_data_disabled(self):
        """Test that masking can be disabled."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        config = LoggingConfig(mask_sensitive_data=False)
        formatter = TestFormatter(config=config)

        # Should return data unchanged
        data = {"password": "secret123", "email": "test@example.com"}
        masked = formatter._mask_sensitive_data(data)

        assert masked == data  # Unchanged
        assert masked["password"] == "secret123"
        assert masked["email"] == "test@example.com"

    def test_mask_sensitive_data_basic(self):
        """Test basic sensitive data masking."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        data = {"password": "secret123", "api_key": "sk-1234567890", "normal_field": "safe_value"}

        masked = formatter._mask_sensitive_data(data)

        assert "password" in formatter.sensitive_fields or "pass" in formatter.sensitive_fields
        assert masked["password"] != "secret123"  # Should be masked
        assert masked["normal_field"] == "safe_value"  # Should be unchanged

    def test_mask_sensitive_data_nested(self):
        """Test masking nested dictionaries."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        data = {
            "user": {"name": "John Doe", "password": "secret123", "email": "john@example.com"},
            "settings": {"api_key": "sk-abcdefg", "timeout": 30},
        }

        masked = formatter._mask_sensitive_data(data)

        assert masked["user"]["name"] == "John Doe"  # Safe
        assert masked["user"]["password"] != "secret123"  # Masked
        assert masked["settings"]["timeout"] == 30  # Safe

    def test_mask_sensitive_data_in_lists(self):
        """Test masking sensitive data in lists."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        data = {
            "credentials": [
                {"username": "user1", "password": "pass1"},
                {"username": "user2", "password": "pass2"},
            ]
        }

        masked = formatter._mask_sensitive_data(data)

        assert masked["credentials"][0]["username"] == "user1"  # Safe
        assert masked["credentials"][0]["password"] != "pass1"  # Masked
        assert masked["credentials"][1]["password"] != "pass2"  # Masked

    def test_is_sensitive_field(self):
        """Test sensitive field detection."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        # Should detect various sensitive patterns
        assert formatter._is_sensitive_field("password")
        assert formatter._is_sensitive_field("api_key")
        assert formatter._is_sensitive_field("secret")
        assert formatter._is_sensitive_field("token")
        assert formatter._is_sensitive_field("PASSWORD")  # Case insensitive
        assert formatter._is_sensitive_field("user_password")

        # Should not detect safe fields
        assert not formatter._is_sensitive_field("username")
        assert not formatter._is_sensitive_field("timeout")
        assert not formatter._is_sensitive_field("count")

    def test_mask_value_short(self):
        """Test masking short values."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        assert formatter._mask_value("ab") == "**"
        assert formatter._mask_value("abc") == "***"
        assert formatter._mask_value("") == ""
        assert formatter._mask_value(None) is None

    def test_mask_value_long(self):
        """Test masking long values."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        result = formatter._mask_value("secret123password")
        assert result.startswith("se")
        assert result.endswith("rd")
        assert "*" in result
        assert len(result) == len("secret123password")

    def test_format_timestamp(self):
        """Test timestamp formatting."""

        class TestFormatter(LogFormatter):
            def format(self, record):
                return "test"

        formatter = TestFormatter()

        timestamp = 1234567890.123
        formatted = formatter._format_timestamp(timestamp)

        assert isinstance(formatted, str)
        # Should be ISO format
        datetime.fromisoformat(formatted)  # Should not raise exception


@pytest.mark.unit
@pytest.mark.pii_masking
class TestPIIMasking:
    """Test PII masking functionality across formatters."""

    def test_json_formatter_masks_sensitive_data(self, sensitive_data_record):
        """Test JSONFormatter masks sensitive data."""
        formatter = JSONFormatter()
        formatted = formatter.format(sensitive_data_record)

        data = json.loads(formatted)

        # Sensitive fields should be masked
        assert data["data"]["email"] != "user@example.com"
        assert data["data"]["ssn"] != "123-45-6789"
        assert data["data"]["credit_card"] != "4111 1111 1111 1111"
        assert data["data"]["api_key"] != "sk-1234567890abcdef"

        # Non-sensitive fields should be preserved
        assert data["data"]["normal_field"] == "safe_value"

    def test_text_formatter_masks_sensitive_data(self, sensitive_data_record):
        """Test TextFormatter masks sensitive data."""
        formatter = TextFormatter()
        formatted = formatter.format(sensitive_data_record)

        # Should not contain original sensitive values
        assert "user@example.com" not in formatted
        assert "123-45-6789" not in formatted
        assert "sk-1234567890abcdef" not in formatted

        # Should contain non-sensitive data
        assert "safe_value" in formatted

    def test_structured_formatter_masks_sensitive_data(self, sensitive_data_record):
        """Test StructuredFormatter masks sensitive data."""
        formatter = StructuredFormatter()
        formatted = formatter.format(sensitive_data_record)

        # Should not contain original sensitive values
        assert "user@example.com" not in formatted
        assert "123-45-6789" not in formatted

        # Should contain masked indicators
        assert "data.email=" in formatted
        assert "data.normal_field=safe_value" in formatted


@pytest.mark.unit
class TestJSONFormatter:
    """Test JSONFormatter functionality."""

    def test_json_formatter_basic(self, sample_log_record):
        """Test basic JSON formatting."""
        formatter = JSONFormatter()
        formatted = formatter.format(sample_log_record)

        # Should be valid JSON
        data = json.loads(formatted)

        assert data["level"] == "INFO"
        assert data["message"] == "Test log message"
        assert data["logger_name"] == "test.logger"
        assert data["data"]["key"] == "value"
        assert data["data"]["count"] == 10
        assert data["tags"] == ["test", "unit"]

    def test_json_formatter_with_indentation(self, sample_log_record):
        """Test JSON formatter with pretty printing."""
        formatter = JSONFormatter(indent=2, sort_keys=True)
        formatted = formatter.format(sample_log_record)

        # Should be valid JSON with formatting
        data = json.loads(formatted)
        assert data["level"] == "INFO"

        # Should contain newlines and spaces (pretty printed)
        assert "\n" in formatted
        assert "  " in formatted

    def test_json_formatter_timestamp_format(self, sample_log_record):
        """Test that JSON formatter formats timestamps as ISO strings."""
        formatter = JSONFormatter()
        formatted = formatter.format(sample_log_record)

        data = json.loads(formatted)
        timestamp_str = data["timestamp"]

        # Should be ISO format
        datetime.fromisoformat(timestamp_str)
        assert timestamp_str.startswith("2009")  # Based on sample timestamp

    def test_json_formatter_handles_none_values(self):
        """Test JSON formatter excludes None values."""
        record = LogRecord(
            level="INFO",
            message="Test",
            request_id="req-123",
            correlation_id=None,  # Should be excluded
            data={"key": "value", "none_key": None},
        )

        formatter = JSONFormatter()
        formatted = formatter.format(record)

        data = json.loads(formatted)
        assert "correlation_id" not in data
        assert data["request_id"] == "req-123"
        assert data["data"]["key"] == "value"
        assert data["data"]["none_key"] is None  # None values in data are preserved

    def test_json_formatter_with_exception(self, sample_log_record_with_error):
        """Test JSON formatter with exception information."""
        formatter = JSONFormatter()
        formatted = formatter.format(sample_log_record_with_error)

        data = json.loads(formatted)
        assert data["level"] == "ERROR"
        assert data["exception"] == "Test error message"
        assert data["exception_type"] == "ValueError"
        assert "Traceback" in data["stack_trace"]


@pytest.mark.unit
class TestTextFormatter:
    """Test TextFormatter functionality."""

    def test_text_formatter_basic(self, sample_log_record):
        """Test basic text formatting."""
        formatter = TextFormatter()
        formatted = formatter.format(sample_log_record)

        assert "INFO" in formatted
        assert "Test log message" in formatted
        assert "test.logger" in formatted
        assert "req-123" in formatted
        assert "250.50ms" in formatted

    def test_text_formatter_custom_format_string(self, sample_log_record):
        """Test text formatter with custom format string."""
        format_string = "{level} - {logger_name} - {message}"
        formatter = TextFormatter(format_string=format_string)
        formatted = formatter.format(sample_log_record)

        assert formatted.startswith("INFO     - test.logger - Test log message")

    def test_text_formatter_without_context(self, sample_log_record):
        """Test text formatter with context disabled."""
        formatter = TextFormatter(include_context=False)
        formatted = formatter.format(sample_log_record)

        assert "Test log message" in formatted
        assert "req-123" not in formatted  # Context should be excluded

    def test_text_formatter_without_data(self, sample_log_record):
        """Test text formatter with data disabled."""
        formatter = TextFormatter(include_data=False)
        formatted = formatter.format(sample_log_record)

        assert "Test log message" in formatted
        assert "key=value" not in formatted  # Data should be excluded

    def test_text_formatter_with_tags(self):
        """Test text formatter includes tags."""
        record = LogRecord(level="INFO", message="Test message", tags=["important", "user-action"])

        formatter = TextFormatter()
        formatted = formatter.format(record)

        assert "#[important, user-action]" in formatted

    def test_text_formatter_with_exception(self, sample_log_record_with_error):
        """Test text formatter with exception information."""
        formatter = TextFormatter()
        formatted = formatter.format(sample_log_record_with_error)

        assert "ERROR" in formatted
        assert "An error occurred" in formatted
        assert "\nException: Test error message" in formatted
        assert "(ValueError)" in formatted


@pytest.mark.unit
class TestCompactFormatter:
    """Test CompactFormatter functionality."""

    def test_compact_formatter_basic(self, sample_log_record):
        """Test basic compact formatting."""
        formatter = CompactFormatter()
        formatted = formatter.format(sample_log_record)

        # Should contain essential information
        assert "I" in formatted  # Level (first letter)
        assert "Test log message" in formatted
        assert "req-123"[:8] in formatted  # Truncated request ID
        assert "250ms" in formatted or "251ms" in formatted  # Duration (rounded)

    def test_compact_formatter_truncates_long_messages(self):
        """Test compact formatter truncates long messages."""
        long_message = "x" * 200
        record = LogRecord(level="INFO", message=long_message)

        formatter = CompactFormatter(max_message_length=50)
        formatted = formatter.format(record)

        assert len([part for part in formatted.split() if "x" in part][0]) <= 53  # 50 + "..."
        assert "..." in formatted

    def test_compact_formatter_timestamp_format(self, sample_log_record):
        """Test compact formatter uses short timestamp format."""
        formatter = CompactFormatter()
        formatted = formatter.format(sample_log_record)

        # Should contain HH:MM:SS.mmm format
        import re

        time_pattern = re.compile(r"\d{2}:\d{2}:\d{2}\.\d{3}")
        assert time_pattern.search(formatted) is not None

    def test_compact_formatter_without_optional_fields(self):
        """Test compact formatter with minimal record."""
        record = LogRecord(level="DEBUG", message="Simple message")

        formatter = CompactFormatter()
        formatted = formatter.format(record)

        assert "D" in formatted  # Level
        assert "Simple message" in formatted
        # Should not contain optional fields that aren't present
        assert not any(c in formatted for c in ["[", "]", "(", ")"])


@pytest.mark.unit
class TestStructuredFormatter:
    """Test StructuredFormatter functionality."""

    def test_structured_formatter_basic(self, sample_log_record):
        """Test basic structured formatting."""
        formatter = StructuredFormatter()
        formatted = formatter.format(sample_log_record)

        # Should contain key-value pairs separated by |
        assert "level=INFO" in formatted
        assert "message=Test log message" in formatted
        assert "logger_name=test.logger" in formatted
        assert "request_id=req-123" in formatted
        assert "data.key=value" in formatted
        assert "data.count=10" in formatted

    def test_structured_formatter_custom_separators(self, sample_log_record):
        """Test structured formatter with custom separators."""
        formatter = StructuredFormatter(
            separator=" :: ", key_value_separator=":", quote_values=False
        )
        formatted = formatter.format(sample_log_record)

        assert "level:INFO" in formatted
        assert " :: " in formatted
        assert "message:Test log message" in formatted  # No quotes

    def test_structured_formatter_with_quoting(self):
        """Test structured formatter with value quoting."""
        record = LogRecord(
            level="INFO",
            message="Message with spaces",
            data={"key with spaces": "value with spaces"},
        )

        formatter = StructuredFormatter(quote_values=True)
        formatted = formatter.format(record)

        assert 'message="Message with spaces"' in formatted
        assert 'data.key with spaces="value with spaces"' in formatted

    def test_structured_formatter_performance_metrics(self, sample_log_record):
        """Test structured formatter includes performance metrics."""
        formatter = StructuredFormatter()
        formatted = formatter.format(sample_log_record)

        assert "duration_ms=250.5" in formatted
        assert "memory_mb=128.0" in formatted
        assert "cpu_percent=15.5" in formatted

    def test_structured_formatter_with_tags(self):
        """Test structured formatter with tags."""
        record = LogRecord(level="INFO", message="Test", tags=["tag1", "tag2"])

        formatter = StructuredFormatter()
        formatted = formatter.format(record)

        assert 'tags="tag1,tag2"' in formatted


@pytest.mark.unit
class TestFormatterFactory:
    """Test formatter factory functions."""

    def test_get_formatter_json(self, basic_logging_config):
        """Test get_formatter with JSON format."""
        formatter = get_formatter(LoggingFormat.JSON, basic_logging_config)

        assert isinstance(formatter, JSONFormatter)
        assert formatter.config == basic_logging_config

    def test_get_formatter_text(self, basic_logging_config):
        """Test get_formatter with text format."""
        formatter = get_formatter(LoggingFormat.TEXT, basic_logging_config)

        assert isinstance(formatter, TextFormatter)
        assert formatter.config == basic_logging_config

    def test_get_formatter_structured(self, basic_logging_config):
        """Test get_formatter with structured format."""
        formatter = get_formatter(LoggingFormat.STRUCTURED, basic_logging_config)

        assert isinstance(formatter, StructuredFormatter)
        assert formatter.config == basic_logging_config

    def test_get_formatter_string_format(self):
        """Test get_formatter with string format type."""
        formatter = get_formatter("json")

        assert isinstance(formatter, JSONFormatter)

    def test_get_formatter_invalid_format(self):
        """Test get_formatter with invalid format."""
        with pytest.raises(ValueError, match="Unsupported format type"):
            get_formatter("invalid_format")

    def test_get_formatter_with_kwargs(self):
        """Test get_formatter passes through kwargs."""
        formatter = get_formatter("json", indent=4, sort_keys=True)

        assert isinstance(formatter, JSONFormatter)
        assert formatter.indent == 4
        assert formatter.sort_keys is True

    def test_get_json_formatter_pretty(self):
        """Test get_json_formatter with pretty printing."""
        formatter = get_json_formatter(pretty=True)

        assert isinstance(formatter, JSONFormatter)
        assert formatter.indent == 2
        assert formatter.sort_keys is True

    def test_get_json_formatter_compact(self):
        """Test get_json_formatter without pretty printing."""
        formatter = get_json_formatter(pretty=False)

        assert isinstance(formatter, JSONFormatter)
        assert formatter.indent is None
        assert formatter.sort_keys is False

    def test_get_text_formatter_verbose(self):
        """Test get_text_formatter with verbose mode."""
        formatter = get_text_formatter(verbose=True)

        assert isinstance(formatter, TextFormatter)
        assert formatter.include_context is True
        assert formatter.include_data is True

    def test_get_text_formatter_minimal(self):
        """Test get_text_formatter with minimal mode."""
        formatter = get_text_formatter(verbose=False)

        assert isinstance(formatter, TextFormatter)
        assert formatter.include_context is False
        assert formatter.include_data is False

    def test_get_compact_formatter_custom_length(self):
        """Test get_compact_formatter with custom max length."""
        formatter = get_compact_formatter(max_length=200)

        assert isinstance(formatter, CompactFormatter)
        assert formatter.max_message_length == 200


@pytest.mark.unit
class TestFormatterConfigurationIntegration:
    """Test formatter integration with configuration."""

    def test_formatter_uses_config_sensitive_fields(self):
        """Test that formatter uses config sensitive fields."""
        config = LoggingConfig(
            mask_sensitive_data=True, sensitive_fields={"custom_secret", "api_token"}
        )

        formatter = JSONFormatter(config=config)

        data = {
            "custom_secret": "secret_value",
            "api_token": "token_value",
            "safe_field": "safe_value",
        }

        masked = formatter._mask_sensitive_data(data)

        assert masked["custom_secret"] != "secret_value"
        assert masked["api_token"] != "token_value"
        assert masked["safe_field"] == "safe_value"

    def test_formatter_respects_masking_disabled(self):
        """Test that formatter respects disabled masking."""
        config = LoggingConfig(mask_sensitive_data=False)

        formatter = JSONFormatter(config=config)
        record = LogRecord(level="INFO", message="Test", data={"password": "secret123"})

        formatted = formatter.format(record)
        data = json.loads(formatted)

        assert data["data"]["password"] == "secret123"  # Not masked

    def test_formatter_custom_sensitive_fields_override(self):
        """Test that custom sensitive fields override config."""
        config = LoggingConfig(sensitive_fields={"password"})
        custom_fields = {"api_key", "token"}

        formatter = JSONFormatter(config=config, sensitive_fields=custom_fields)

        assert formatter.sensitive_fields == custom_fields
        assert "password" not in formatter.sensitive_fields
        assert "api_key" in formatter.sensitive_fields


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_json_formatter_with_circular_references(self):
        """Test JSON formatter handles circular references."""
        circular_data = {"self": None}
        circular_data["self"] = circular_data

        record = LogRecord(level="INFO", message="Test", data=circular_data)

        formatter = JSONFormatter()
        # Should handle gracefully - json.dumps will convert to string representation
        formatted = formatter.format(record)

        # Should be valid JSON (even if circular structure is stringified)
        data = json.loads(formatted)
        assert "data" in data

    def test_text_formatter_with_unicode(self):
        """Test text formatter handles unicode characters."""
        record = LogRecord(
            level="INFO",
            message="Test with unicode: 你好世界 🌍",
            data={"emoji": "🎉", "chinese": "测试"},
        )

        formatter = TextFormatter()
        formatted = formatter.format(record)

        assert "你好世界 🌍" in formatted
        assert "🎉" in formatted
        assert "测试" in formatted

    def test_formatters_with_very_large_data(self):
        """Test formatters handle large data structures."""
        large_data = {"field_" + str(i): "value_" + str(i) * 100 for i in range(1000)}
        record = LogRecord(level="INFO", message="Large data test", data=large_data)

        # All formatters should handle large data without crashing
        json_formatter = JSONFormatter()
        text_formatter = TextFormatter()
        compact_formatter = CompactFormatter()
        structured_formatter = StructuredFormatter()

        json_result = json_formatter.format(record)
        text_result = text_formatter.format(record)
        compact_result = compact_formatter.format(record)
        structured_result = structured_formatter.format(record)

        assert len(json_result) > 1000
        assert len(text_result) > 100
        assert len(compact_result) > 0
        assert len(structured_result) > 1000

    def test_formatter_with_none_record_fields(self):
        """Test formatters handle None values in record fields gracefully."""
        record = LogRecord(
            level="INFO", message="Test", module=None, function=None, data=None, tags=None
        )

        formatters = [JSONFormatter(), TextFormatter(), CompactFormatter(), StructuredFormatter()]

        for formatter in formatters:
            try:
                result = formatter.format(record)
                assert isinstance(result, str)
                assert len(result) > 0
            except Exception as e:
                pytest.fail(f"Formatter {type(formatter).__name__} failed with None values: {e}")

    def test_compact_formatter_with_zero_max_length(self):
        """Test compact formatter with zero max length."""
        formatter = CompactFormatter(max_message_length=0)
        record = LogRecord(level="INFO", message="Test message")

        formatted = formatter.format(record)

        # Should handle gracefully, likely showing "..." or empty message
        assert "I" in formatted  # Level should still be there

    def test_structured_formatter_empty_separators(self):
        """Test structured formatter with empty separators."""
        formatter = StructuredFormatter(separator="", key_value_separator="")
        record = LogRecord(level="INFO", message="Test")

        formatted = formatter.format(record)

        # Should still produce output, just without separators
        assert "levelINFO" in formatted or "level" in formatted
        assert "messageTest" in formatted or "message" in formatted
