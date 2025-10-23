"""
Log formatters for JSON, text, and custom formats in LogiLLM v3.

This module provides:
- JSON formatters for structured logging
- Human-readable text formatters
- Custom formatters for specific use cases
- Sensitive data masking
- Configurable output formats
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from ..config import LoggingConfig, LoggingFormat
from .base import LogRecord


class LogFormatter(ABC):
    """Base class for log formatters."""

    def __init__(
        self, config: LoggingConfig | None = None, sensitive_fields: set[str] | None = None
    ):
        self.config = config or LoggingConfig()
        self.sensitive_fields = sensitive_fields or self.config.sensitive_fields
        self.mask_sensitive = self.config.mask_sensitive_data

    @abstractmethod
    def format(self, record: LogRecord) -> str:
        """Format a log record to string."""
        pass

    def _mask_sensitive_data(self, data: dict[str, Any]) -> dict[str, Any]:
        """Mask sensitive data in a dictionary with cycle protection."""
        if not self.mask_sensitive:
            return data

        seen: set[int] = set()

        def _mask(obj):
            oid = id(obj)
            if oid in seen:
                return "[Circular]"
            if isinstance(obj, dict):
                seen.add(oid)
                result = {}
                for k, v in obj.items():
                    if self._is_sensitive_field(str(k)):
                        result[k] = self._mask_value(v)
                    else:
                        result[k] = _mask(v)
                return result
            elif isinstance(obj, list):
                seen.add(oid)
                return [_mask(item) for item in obj]
            else:
                return obj

        return _mask(data)

    def _is_sensitive_field(self, field_name: str) -> bool:
        """Check if a field name contains sensitive data."""
        field_lower = field_name.lower()
        return any(sensitive in field_lower for sensitive in self.sensitive_fields)

    def _mask_value(self, value: Any) -> str:
        """Mask a sensitive value."""
        if value is None:
            # Preserve None rather than converting to empty string
            return None

        str_value = str(value)
        if len(str_value) <= 4:
            return "*" * len(str_value)
        else:
            return str_value[:2] + "*" * (len(str_value) - 4) + str_value[-2:]

    def _format_timestamp(self, timestamp: float) -> str:
        """Format timestamp as ISO string."""
        return datetime.fromtimestamp(timestamp).isoformat()


class JSONFormatter(LogFormatter):
    """JSON formatter for structured logging."""

    def __init__(
        self,
        config: LoggingConfig | None = None,
        sensitive_fields: set[str] | None = None,
        indent: int | None = None,
        sort_keys: bool = False,
    ):
        super().__init__(config, sensitive_fields)
        self.indent = indent
        self.sort_keys = sort_keys

    def format(self, record: LogRecord) -> str:
        """Format log record as JSON."""
        data = record.to_dict()

        # Format timestamp
        data["timestamp"] = self._format_timestamp(data["timestamp"])

        # Mask sensitive data
        data = self._mask_sensitive_data(data)

        # Serialize to JSON
        return json.dumps(
            data, indent=self.indent, sort_keys=self.sort_keys, default=str, ensure_ascii=False
        )


class TextFormatter(LogFormatter):
    """Human-readable text formatter."""

    def __init__(
        self,
        config: LoggingConfig | None = None,
        sensitive_fields: set[str] | None = None,
        format_string: str | None = None,
        include_context: bool = True,
        include_data: bool = True,
    ):
        super().__init__(config, sensitive_fields)
        self.format_string = format_string or self._default_format_string()
        self.include_context = include_context
        self.include_data = include_data

    def _default_format_string(self) -> str:
        """Get default format string."""
        return "{timestamp} [{level:8}] {logger_name}: {message}"

    def format(self, record: LogRecord) -> str:
        """Format log record as human-readable text."""
        data = record.to_dict()

        # Format timestamp
        timestamp_str = self._format_timestamp(data["timestamp"])
        level_str = f"{data['level']:<8}"

        # Build basic message
        message_parts = [
            self.format_string.format(
                timestamp=timestamp_str,
                level=level_str,
                logger_name=data["logger_name"],
                message=data["message"],
                module=data.get("module", ""),
                function=data.get("function", ""),
                line_number=data.get("line_number", ""),
            )
        ]

        # Add context information
        if self.include_context:
            context_parts = []

            if data.get("request_id"):
                context_parts.append(f"req_id={data['request_id']}")
            if data.get("correlation_id"):
                context_parts.append(f"corr_id={data['correlation_id']}")
            if data.get("user_id"):
                context_parts.append(f"user={data['user_id']}")
            if data.get("session_id"):
                context_parts.append(f"session={data['session_id']}")

            if context_parts:
                message_parts.append(f" [{', '.join(context_parts)}]")

        # Add performance metrics
        if data.get("duration_ms") is not None:
            message_parts.append(f" (duration: {data['duration_ms']:.2f}ms)")
        if data.get("memory_mb") is not None:
            message_parts.append(f" (memory: {data['memory_mb']:.2f}MB)")

        # Add structured data
        if self.include_data and data.get("data"):
            masked_data = self._mask_sensitive_data(data["data"])
            if masked_data:
                data_str = ", ".join(f"{k}={v}" for k, v in masked_data.items())
                message_parts.append(f" | {data_str}")

        # Add tags
        if data.get("tags"):
            tags_str = ", ".join(data["tags"])
            message_parts.append(f" #[{tags_str}]")

        # Add exception information
        if data.get("exception"):
            message_parts.append(f"\nException: {data['exception']}")
            if data.get("exception_type"):
                message_parts.append(f" ({data['exception_type']})")

        return "".join(message_parts)


class CompactFormatter(LogFormatter):
    """Compact formatter for minimal log output."""

    def __init__(
        self,
        config: LoggingConfig | None = None,
        sensitive_fields: set[str] | None = None,
        max_message_length: int = 100,
    ):
        super().__init__(config, sensitive_fields)
        self.max_message_length = max_message_length

    def format(self, record: LogRecord) -> str:
        """Format log record in compact form."""
        # Truncate message if too long
        message = record.message
        if len(message) > self.max_message_length:
            message = message[: self.max_message_length - 3] + "..."

        # Basic format: timestamp level message
        timestamp = datetime.fromtimestamp(record.timestamp).strftime("%H:%M:%S.%f")[:-3]
        level_short = record.level[0]  # First letter of level

        parts = [f"{timestamp} {level_short} {message}"]

        # Add request ID if available
        if record.request_id:
            parts.append(f" [{record.request_id[:8]}]")

        # Add duration if available
        if record.duration_ms is not None:
            parts.append(f" ({record.duration_ms:.0f}ms)")

        return "".join(parts)


class StructuredFormatter(LogFormatter):
    """Structured formatter with key-value pairs."""

    def __init__(
        self,
        config: LoggingConfig | None = None,
        sensitive_fields: set[str] | None = None,
        separator: str = " | ",
        key_value_separator: str = "=",
        quote_values: bool = False,
    ):
        super().__init__(config, sensitive_fields)
        self.separator = separator
        self.key_value_separator = key_value_separator
        self.quote_values = quote_values

    def format(self, record: LogRecord) -> str:
        """Format log record as structured key-value pairs."""
        data = record.to_dict()

        # Format timestamp
        data["timestamp"] = self._format_timestamp(data["timestamp"])

        # Mask sensitive data
        data = self._mask_sensitive_data(data)

        # Build key-value pairs
        pairs = []

        # Always include basic fields
        basic_fields = ["timestamp", "level", "logger_name", "message"]
        for field in basic_fields:
            if field in data and data[field] is not None:
                value = data[field]
                if self.quote_values and isinstance(value, str) and " " in value:
                    value = f'"{value}"'
                pairs.append(f"{field}{self.key_value_separator}{value}")

        # Add context fields
        context_fields = ["request_id", "correlation_id", "user_id", "session_id"]
        for field in context_fields:
            if field in data and data[field] is not None:
                value = data[field]
                if self.quote_values:
                    value = f'"{value}"'
                pairs.append(f"{field}{self.key_value_separator}{value}")

        # Add performance metrics
        perf_fields = ["duration_ms", "memory_mb", "cpu_percent"]
        for field in perf_fields:
            if field in data and data[field] is not None:
                pairs.append(f"{field}{self.key_value_separator}{data[field]}")

        # Add structured data
        if data.get("data"):
            for key, value in data["data"].items():
                if self.quote_values and isinstance(value, str):
                    value = f'"{value}"'
                pairs.append(f"data.{key}{self.key_value_separator}{value}")

        # Add tags (always quoted)
        if data.get("tags"):
            tags_str = ",".join(data["tags"])
            tags_str = f'"{tags_str}"'
            pairs.append(f"tags{self.key_value_separator}{tags_str}")

        return self.separator.join(pairs)


def get_formatter(
    format_type: LoggingFormat | str, config: LoggingConfig | None = None, **kwargs
) -> LogFormatter:
    """
    Get a formatter instance based on format type.

    Args:
        format_type: Type of formatter to create
        config: Logging configuration
        **kwargs: Additional formatter arguments

    Returns:
        Configured formatter instance

    Raises:
        ValueError: If format_type is not supported
    """
    if isinstance(format_type, str):
        try:
            format_type = LoggingFormat(format_type.lower())
        except Exception:
            raise ValueError(f"Unsupported format type: {format_type}")

    formatter_map = {
        LoggingFormat.JSON: JSONFormatter,
        LoggingFormat.TEXT: TextFormatter,
        LoggingFormat.STRUCTURED: StructuredFormatter,
    }

    if format_type not in formatter_map:
        raise ValueError(f"Unsupported format type: {format_type}")

    formatter_class = formatter_map[format_type]
    return formatter_class(config=config, **kwargs)


# Pre-configured formatters for common use cases
def get_json_formatter(config: LoggingConfig | None = None, pretty: bool = False) -> JSONFormatter:
    """Get a JSON formatter with optional pretty printing."""
    indent = 2 if pretty else None
    return JSONFormatter(config=config, indent=indent, sort_keys=pretty)


def get_text_formatter(config: LoggingConfig | None = None, verbose: bool = True) -> TextFormatter:
    """Get a text formatter with optional verbosity control."""
    return TextFormatter(config=config, include_context=verbose, include_data=verbose)


def get_compact_formatter(
    config: LoggingConfig | None = None, max_length: int = 100
) -> CompactFormatter:
    """Get a compact formatter with configurable message length."""
    return CompactFormatter(config=config, max_message_length=max_length)
