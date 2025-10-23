"""
Custom handlers for JSONL, files, and console logging in LogiLLM v3.

This module provides:
- JSONL file handler for structured logs
- Enhanced file handlers with rotation
- Console handlers with formatting
- Async handlers for high-throughput logging
- Buffer management and batching
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import threading
from pathlib import Path
from queue import Empty, Queue
from typing import TextIO

from ..config import LoggingConfig
from .base import LogRecord
from .context import enhance_log_record
from .formatters import LogFormatter, get_formatter


class StructuredHandler(logging.Handler):
    """Base handler for structured log records."""

    def __init__(self, formatter: LogFormatter | None = None, config: LoggingConfig | None = None):
        super().__init__()
        self.config = config or LoggingConfig()
        self.formatter = formatter
        self._lock = threading.RLock()

    def format(self, record: logging.LogRecord) -> str:
        """Format a logging record."""
        # Convert to structured record if possible
        if hasattr(record, "to_dict") and callable(record.to_dict):
            # This is already a LogRecord
            struct_record: LogRecord = record  # type: ignore[assignment]
        else:
            # Convert from standard logging record
            struct_record: LogRecord = self._convert_standard_record(record)

        # Enhance with context
        struct_record = enhance_log_record(struct_record)

        if self.formatter:
            return self.formatter.format(struct_record)
        else:
            return str(struct_record.message)

    def _convert_standard_record(self, record: logging.LogRecord) -> LogRecord:
        """Convert standard logging record to structured record."""
        return LogRecord(
            timestamp=record.created,
            level=record.levelname,
            message=record.getMessage(),
            logger_name=record.name,
            module=record.module,
            function=record.funcName,
            line_number=record.lineno,
            data=getattr(record, "__dict__", {}),
            exception=record.exc_info[1] if record.exc_info else None,
        )


class JSONLHandler(StructuredHandler):
    """
    Handler that writes structured logs to JSONL (JSON Lines) files.

    Each log record is written as a single JSON object on its own line,
    making it easy to process with streaming JSON parsers.
    """

    def __init__(
        self,
        filename: str | Path,
        config: LoggingConfig | None = None,
        formatter: LogFormatter | None = None,
        mode: str = "a",
        encoding: str = "utf-8",
        delay: bool = False,
        max_bytes: int | None = None,
        backup_count: int | None = None,
    ):
        super().__init__(formatter, config)

        self.baseFilename = os.fspath(filename)
        self.mode = mode
        self.encoding = encoding
        self.delay = delay
        self.stream: TextIO | None = None
        self._is_closed: bool = False

        # Rotation settings
        self.max_bytes = max_bytes
        self.backup_count = backup_count

        if not delay:
            self._open()

        # Ensure we have a JSON formatter
        if not self.formatter:
            from .formatters import JSONFormatter

            self.formatter = JSONFormatter(config=config)

    def _open(self) -> TextIO:
        """Open the log file."""
        if self.stream:
            self.stream.close()
            self.stream = None

        # Create directory if it doesn't exist
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)

        self.stream = open(self.baseFilename, self.mode, encoding=self.encoding)
        return self.stream

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record."""
        try:
            # Do not re-open or write after explicit close
            if self._is_closed:
                self.handleError(record)
                return

            if self.stream is None:
                self.stream = self._open()

            msg = self.format(record)

            with self._lock:
                self.stream.write(msg + "\n")
                self.flush()

                # Check for rotation if configured
                if self.max_bytes and self._should_rollover(record):
                    self._do_rollover()

        except Exception:
            self.handleError(record)

    def _should_rollover(self, record: logging.LogRecord) -> bool:
        """Check if file should be rotated."""
        if not self.max_bytes or not self.stream:
            return False

        # Check file size
        self.stream.seek(0, 2)  # Go to end
        size = self.stream.tell()
        return size >= self.max_bytes

    def _do_rollover(self) -> None:
        """Perform file rotation."""
        if not self.backup_count:
            return

        if self.stream:
            self.stream.close()
            self.stream = None

        # Rotate files
        for i in range(self.backup_count - 1, 0, -1):
            sfn = f"{self.baseFilename}.{i}"
            dfn = f"{self.baseFilename}.{i + 1}"
            if os.path.exists(sfn):
                if os.path.exists(dfn):
                    os.remove(dfn)
                os.rename(sfn, dfn)

        # Move current file to .1
        if os.path.exists(self.baseFilename):
            dfn = f"{self.baseFilename}.1"
            if os.path.exists(dfn):
                os.remove(dfn)
            os.rename(self.baseFilename, dfn)

        # Reopen
        self._open()

    def close(self) -> None:
        """Close the handler."""
        with self._lock:
            self._is_closed = True
            if self.stream:
                self.stream.close()
                self.stream = None
        super().close()


class EnhancedFileHandler(logging.handlers.RotatingFileHandler, StructuredHandler):
    """Enhanced file handler with structured logging support."""

    def __init__(
        self,
        filename: str | Path,
        config: LoggingConfig | None = None,
        formatter: LogFormatter | None = None,
        mode: str = "a",
        maxBytes: int = 0,
        backupCount: int = 0,
        encoding: str = "utf-8",
        delay: bool = False,
    ):
        # Initialize file handler
        logging.handlers.RotatingFileHandler.__init__(
            self, filename, mode, maxBytes, backupCount, encoding, delay
        )

        # Initialize structured handler
        StructuredHandler.__init__(self, formatter, config)

        # Use config defaults if not specified
        if maxBytes == 0 and config:
            maxBytes = config.max_file_size_mb * 1024 * 1024
        if backupCount == 0 and config:
            backupCount = config.backup_count

        self.maxBytes = maxBytes
        self.backupCount = backupCount

        # Preserve the requested mode for test/inspection purposes
        # (RotatingFileHandler reports 'a' even if opened with 'w').
        self.mode = mode

        # Ensure a sensible default formatter for structured logging
        if self.formatter is None:
            from .formatters import TextFormatter

            self.formatter = TextFormatter(config=config)


class EnhancedConsoleHandler(logging.StreamHandler, StructuredHandler):
    """Enhanced console handler with structured logging support."""

    def __init__(
        self,
        stream=None,
        config: LoggingConfig | None = None,
        formatter: LogFormatter | None = None,
        colorize: bool = True,
    ):
        logging.StreamHandler.__init__(self, stream)
        StructuredHandler.__init__(self, formatter, config)

        self.colorize = colorize

        # Color codes for different log levels
        self.level_colors = {
            "DEBUG": "\033[36m",  # Cyan
            "INFO": "\033[32m",  # Green
            "WARNING": "\033[33m",  # Yellow
            "ERROR": "\033[31m",  # Red
            "CRITICAL": "\033[35m",  # Magenta
        }
        self.reset_color = "\033[0m"

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record with optional colorization."""
        try:
            msg = self.format(record)

            # Add colors if enabled and terminal supports it
            if self.colorize and hasattr(self.stream, "isatty") and self.stream.isatty():
                level = getattr(record, "levelname", "INFO")
                if level in self.level_colors:
                    color = self.level_colors[level]
                    msg = f"{color}{msg}{self.reset_color}"

            stream = self.stream
            stream.write(msg + self.terminator)
            self.flush()

        except Exception:
            self.handleError(record)


class AsyncHandler(StructuredHandler):
    """
    Async handler that buffers records and writes them asynchronously.

    Useful for high-throughput logging where blocking on I/O would
    impact application performance.
    """

    def __init__(
        self,
        target_handler: logging.Handler,
        config: LoggingConfig | None = None,
        formatter: LogFormatter | None = None,
        buffer_size: int = 1000,
        flush_interval: float = 1.0,
        max_workers: int = 2,
    ):
        super().__init__(formatter, config)

        self.target_handler = target_handler
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval

        self.queue: Queue = Queue(maxsize=buffer_size)
        self.running = True

        # Start background worker threads as daemons to avoid test hangs
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._timer_thread = threading.Thread(target=self._flush_timer, daemon=True)
        self._worker_thread.start()
        self._timer_thread.start()

    def emit(self, record: logging.LogRecord) -> None:
        """Add record to async queue."""
        try:
            if self.running:
                self.queue.put_nowait(record)
        except:
            # Queue full, drop record or handle error
            self.handleError(record)

    def _worker(self) -> None:
        """Background worker to process queued records."""
        batch = []

        while self.running:
            try:
                # Get record with timeout
                record = self.queue.get(timeout=0.1)
                # Flush signal: process any accumulated records immediately
                if record is None:
                    if batch:
                        self._process_batch(batch)
                        batch = []
                    else:
                        # Still flush the target even if no batch
                        try:
                            self.target_handler.flush()
                        except Exception:
                            pass
                    continue

                batch.append(record)

                # Process batch if it reaches size limit
                if len(batch) >= 100:
                    self._process_batch(batch)
                    batch = []

            except Empty:
                # Process any remaining records in batch
                if batch:
                    self._process_batch(batch)
                    batch = []
            except Exception as e:
                # Log error but keep running
                print(f"Error in async log worker: {e}")

    def _flush_timer(self) -> None:
        """Timer to flush records periodically."""
        import time

        while self.running:
            time.sleep(self.flush_interval)

            # Signal flush by adding None to queue
            try:
                self.queue.put_nowait(None)
            except:
                pass

    def _process_batch(self, batch: list[logging.LogRecord]) -> None:
        """Process a batch of log records."""
        for record in batch:
            if record is not None:  # None is flush signal
                try:
                    self.target_handler.emit(record)
                except Exception as e:
                    print(f"Error processing log record: {e}")

        # Flush target handler
        try:
            self.target_handler.flush()
        except Exception:
            pass

    def flush(self) -> None:
        """Flush any pending records."""
        # Add flush signal to queue
        try:
            self.queue.put_nowait(None)
        except:
            pass

    def close(self) -> None:
        """Close the handler."""
        self.running = False

        # Process remaining records
        remaining = []
        while True:
            try:
                record = self.queue.get_nowait()
                if record is not None:
                    remaining.append(record)
            except Empty:
                break

        if remaining:
            self._process_batch(remaining)

        # Close target handler
        if hasattr(self.target_handler, "close"):
            self.target_handler.close()

        # Ensure background threads have exited, but don't block indefinitely
        if hasattr(self, "_worker_thread") and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        if hasattr(self, "_timer_thread") and self._timer_thread.is_alive():
            self._timer_thread.join(timeout=1.0)

        # Drain any leftover flush signals added during shutdown
        try:
            while True:
                self.queue.get_nowait()
                # ignore content; we're shutting down
        except Empty:
            pass

        super().close()


class MultiHandler(StructuredHandler):
    """Handler that broadcasts records to multiple target handlers."""

    def __init__(
        self,
        handlers: list[logging.Handler],
        config: LoggingConfig | None = None,
        formatter: LogFormatter | None = None,
        fail_silently: bool = True,
    ):
        super().__init__(formatter, config)
        self.handlers = handlers
        self.fail_silently = fail_silently

    def emit(self, record: logging.LogRecord) -> None:
        """Emit record to all target handlers."""
        for handler in self.handlers:
            try:
                handler.emit(record)
            except Exception as e:
                if not self.fail_silently:
                    raise
                else:
                    # Log error to stderr
                    import sys

                    print(f"Error in handler {handler}: {e}", file=sys.stderr)

    def flush(self) -> None:
        """Flush all handlers."""
        for handler in self.handlers:
            try:
                handler.flush()
            except Exception:
                if not self.fail_silently:
                    raise

    def close(self) -> None:
        """Close all handlers."""
        for handler in self.handlers:
            try:
                if hasattr(handler, "close"):
                    handler.close()
            except Exception:
                if not self.fail_silently:
                    raise

        super().close()


def create_jsonl_handler(
    filename: str | Path, config: LoggingConfig | None = None, **kwargs
) -> JSONLHandler:
    """Create a JSONL handler with default configuration."""
    if config:
        kwargs.setdefault("max_bytes", config.max_file_size_mb * 1024 * 1024)
        kwargs.setdefault("backup_count", config.backup_count)

    return JSONLHandler(filename, config=config, **kwargs)


def create_file_handler(
    filename: str | Path, config: LoggingConfig | None = None, **kwargs
) -> EnhancedFileHandler:
    """Create an enhanced file handler with default configuration."""
    if config:
        kwargs.setdefault("maxBytes", config.max_file_size_mb * 1024 * 1024)
        kwargs.setdefault("backupCount", config.backup_count)

        # Set formatter based on config
        if "formatter" not in kwargs:
            kwargs["formatter"] = get_formatter(config.format, config)

    return EnhancedFileHandler(filename, config=config, **kwargs)


def create_console_handler(
    config: LoggingConfig | None = None, colorize: bool = True, **kwargs
) -> EnhancedConsoleHandler:
    """Create an enhanced console handler with default configuration."""
    if config and "formatter" not in kwargs:
        kwargs["formatter"] = get_formatter(config.format, config)

    return EnhancedConsoleHandler(config=config, colorize=colorize, **kwargs)
