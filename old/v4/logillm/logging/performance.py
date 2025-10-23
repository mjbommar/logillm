"""
Performance monitoring and sampling utilities for LogiLLM v3.

This module provides:
- System performance monitoring (CPU, memory, I/O)
- Sampling strategies for high-volume logging
- Performance metrics collection and aggregation
- Adaptive logging based on system load
- Resource usage tracking and alerts
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import psutil

from .base import BaseStructuredLogger, LogRecord, get_logger
from .callbacks import Event, EventType, emit_event


class SamplingStrategy(str, Enum):
    """Strategies for log sampling."""

    NONE = "none"  # No sampling, log everything
    SIMPLE = "simple"  # Simple percentage-based sampling
    ADAPTIVE = "adaptive"  # Adaptive sampling based on load
    RATE_LIMITED = "rate_limited"  # Rate-limited sampling
    PRIORITY_BASED = "priority_based"  # Priority-based sampling


@dataclass
class PerformanceMetrics:
    """Container for system performance metrics."""

    timestamp: float = field(default_factory=time.time)

    # CPU metrics
    cpu_percent: float = 0.0
    cpu_count: int = 0
    load_average: list[float] | None = None

    # Memory metrics
    memory_percent: float = 0.0
    memory_used_mb: float = 0.0
    memory_available_mb: float = 0.0
    memory_total_mb: float = 0.0

    # Disk I/O metrics
    disk_read_mb: float = 0.0
    disk_write_mb: float = 0.0
    disk_usage_percent: float = 0.0

    # Network I/O metrics (if available)
    network_sent_mb: float = 0.0
    network_recv_mb: float = 0.0

    # Process-specific metrics
    process_cpu_percent: float = 0.0
    process_memory_mb: float = 0.0
    process_threads: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "timestamp": self.timestamp,
            "cpu_percent": self.cpu_percent,
            "cpu_count": self.cpu_count,
            "load_average": self.load_average,
            "memory_percent": self.memory_percent,
            "memory_used_mb": self.memory_used_mb,
            "memory_available_mb": self.memory_available_mb,
            "memory_total_mb": self.memory_total_mb,
            "disk_read_mb": self.disk_read_mb,
            "disk_write_mb": self.disk_write_mb,
            "disk_usage_percent": self.disk_usage_percent,
            "network_sent_mb": self.network_sent_mb,
            "network_recv_mb": self.network_recv_mb,
            "process_cpu_percent": self.process_cpu_percent,
            "process_memory_mb": self.process_memory_mb,
            "process_threads": self.process_threads,
        }


class PerformanceMonitor:
    """
    System performance monitor with metrics collection.

    Collects system and process-level performance metrics
    for use in adaptive logging and performance analysis.
    """

    def __init__(
        self,
        collection_interval: float = 1.0,
        history_size: int = 60,
        enable_collection: bool = True,
    ):
        self.collection_interval = collection_interval
        self.history_size = history_size
        self.enable_collection = enable_collection

        self._metrics_history: deque = deque(maxlen=history_size)
        self._lock = threading.RLock()
        self._collection_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Process handle for process-specific metrics
        try:
            self._process = psutil.Process()
        except Exception:
            self._process = None

        # Baseline metrics for delta calculations
        self._last_disk_io: psutil._common.sdiskio | None = None
        self._last_network_io: psutil._common.snetio | None = None

        if enable_collection:
            self.start_collection()

    def start_collection(self) -> None:
        """Start background metrics collection."""
        if self._collection_thread and self._collection_thread.is_alive():
            return

        self._stop_event.clear()
        self._collection_thread = threading.Thread(target=self._collection_loop, daemon=True)
        self._collection_thread.start()

    def stop_collection(self) -> None:
        """Stop background metrics collection."""
        self._stop_event.set()
        if self._collection_thread:
            self._collection_thread.join(timeout=5.0)

    def _collection_loop(self) -> None:
        """Background loop for metrics collection."""
        while not self._stop_event.is_set():
            try:
                metrics = self.collect_metrics()
                with self._lock:
                    self._metrics_history.append(metrics)
            except Exception as e:
                # Log error but continue collection
                logger = get_logger("logillm.performance")
                logger.error(f"Error collecting performance metrics: {e}")

            self._stop_event.wait(self.collection_interval)

    def collect_metrics(self) -> PerformanceMetrics:
        """Collect current system performance metrics."""
        metrics = PerformanceMetrics()

        try:
            # CPU metrics
            metrics.cpu_percent = psutil.cpu_percent()
            metrics.cpu_count = psutil.cpu_count()

            # Load average (Unix-like systems only)
            try:
                getloadavg = getattr(psutil, "getloadavg", None)
                if callable(getloadavg):
                    load_avg = getloadavg()
                    metrics.load_average = list(load_avg)
                else:
                    metrics.load_average = None
            except (AttributeError, OSError):
                metrics.load_average = None

            # Memory metrics
            memory = psutil.virtual_memory()
            metrics.memory_percent = memory.percent
            metrics.memory_used_mb = memory.used / 1024 / 1024
            metrics.memory_available_mb = memory.available / 1024 / 1024
            metrics.memory_total_mb = memory.total / 1024 / 1024

            # Disk I/O metrics
            disk_io = psutil.disk_io_counters()
            if disk_io and self._last_disk_io:
                read_delta = disk_io.read_bytes - self._last_disk_io.read_bytes
                write_delta = disk_io.write_bytes - self._last_disk_io.write_bytes
                metrics.disk_read_mb = read_delta / 1024 / 1024
                metrics.disk_write_mb = write_delta / 1024 / 1024
            self._last_disk_io = disk_io

            # Disk usage
            try:
                disk_usage = psutil.disk_usage("/")
                metrics.disk_usage_percent = (disk_usage.used / disk_usage.total) * 100
            except (OSError, AttributeError):
                metrics.disk_usage_percent = 0.0

            # Network I/O metrics
            try:
                network_io = psutil.net_io_counters()
                if network_io and self._last_network_io:
                    sent_delta = network_io.bytes_sent - self._last_network_io.bytes_sent
                    recv_delta = network_io.bytes_recv - self._last_network_io.bytes_recv
                    metrics.network_sent_mb = sent_delta / 1024 / 1024
                    metrics.network_recv_mb = recv_delta / 1024 / 1024
                self._last_network_io = network_io
            except (AttributeError, OSError):
                pass

            # Process-specific metrics
            if self._process:
                try:
                    metrics.process_cpu_percent = self._process.cpu_percent()
                    process_memory = self._process.memory_info()
                    metrics.process_memory_mb = process_memory.rss / 1024 / 1024
                    metrics.process_threads = self._process.num_threads()
                except (psutil.Error, AttributeError):
                    pass

        except Exception as e:
            # Return empty metrics on error
            logger = get_logger("logillm.performance")
            logger.error(f"Error collecting metrics: {e}")

        return metrics

    def get_current_metrics(self) -> PerformanceMetrics | None:
        """Get the most recent metrics."""
        with self._lock:
            return self._metrics_history[-1] if self._metrics_history else None

    def get_average_metrics(self, window_size: int | None = None) -> PerformanceMetrics | None:
        """Get average metrics over a time window."""
        with self._lock:
            if not self._metrics_history:
                return None

            window_size = window_size or min(10, len(self._metrics_history))
            recent_metrics = list(self._metrics_history)[-window_size:]

            if not recent_metrics:
                return None

            # Calculate averages
            avg_metrics = PerformanceMetrics()
            count = len(recent_metrics)

            for attr in [
                "cpu_percent",
                "memory_percent",
                "memory_used_mb",
                "memory_available_mb",
                "disk_read_mb",
                "disk_write_mb",
                "disk_usage_percent",
                "network_sent_mb",
                "network_recv_mb",
                "process_cpu_percent",
                "process_memory_mb",
            ]:
                values = [getattr(m, attr) for m in recent_metrics]
                setattr(avg_metrics, attr, sum(values) / count)

            # Use values from most recent metrics for non-averaged fields
            latest = recent_metrics[-1]
            avg_metrics.cpu_count = latest.cpu_count
            avg_metrics.memory_total_mb = latest.memory_total_mb
            avg_metrics.process_threads = latest.process_threads
            avg_metrics.load_average = latest.load_average

            return avg_metrics

    def is_system_under_load(self, thresholds: dict[str, float] | None = None) -> bool:
        """Check if system is under high load."""
        thresholds = thresholds or {
            "cpu_percent": 80.0,
            "memory_percent": 85.0,
            "disk_usage_percent": 90.0,
        }

        current = self.get_current_metrics()
        if not current:
            return False

        return (
            current.cpu_percent > thresholds.get("cpu_percent", 80.0)
            or current.memory_percent > thresholds.get("memory_percent", 85.0)
            or current.disk_usage_percent > thresholds.get("disk_usage_percent", 90.0)
        )


class LogSampler:
    """
    Sampling controller for managing log volume based on performance.

    Implements various sampling strategies to reduce logging overhead
    when system is under load or log volume is high.
    """

    def __init__(
        self,
        strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE,
        base_sample_rate: float = 1.0,
        min_sample_rate: float = 0.1,
        performance_monitor: PerformanceMonitor | None = None,
    ):
        self.strategy = strategy
        self.base_sample_rate = base_sample_rate
        self.min_sample_rate = min_sample_rate
        self.performance_monitor = performance_monitor or PerformanceMonitor()

        # Rate limiting
        self._rate_limiter = defaultdict(lambda: {"count": 0, "last_reset": time.time()})
        self._rate_limits = defaultdict(lambda: 100)  # Default 100 logs per minute

        # Priority mapping
        self._priority_weights = {"ERROR": 1.0, "WARNING": 0.8, "INFO": 0.5, "DEBUG": 0.2}

    def should_log(self, record: LogRecord) -> bool:
        """
        Determine if a log record should be logged based on sampling strategy.

        Args:
            record: Log record to evaluate

        Returns:
            True if the record should be logged
        """
        if self.strategy == SamplingStrategy.NONE:
            return True

        elif self.strategy == SamplingStrategy.SIMPLE:
            return self._simple_sample()

        elif self.strategy == SamplingStrategy.ADAPTIVE:
            return self._adaptive_sample(record)

        elif self.strategy == SamplingStrategy.RATE_LIMITED:
            return self._rate_limited_sample(record)

        elif self.strategy == SamplingStrategy.PRIORITY_BASED:
            return self._priority_based_sample(record)

        return True

    def _simple_sample(self) -> bool:
        """Simple percentage-based sampling."""
        import random

        return random.random() < self.base_sample_rate

    def _adaptive_sample(self, record: LogRecord) -> bool:
        """Adaptive sampling based on system load."""
        # Always log errors
        if record.level == "ERROR":
            return True

        # Get current sample rate based on system load
        sample_rate = self._calculate_adaptive_rate()

        # Apply priority weighting
        priority_weight = self._priority_weights.get(record.level, 0.5)
        adjusted_rate = sample_rate * priority_weight

        import random

        return random.random() < adjusted_rate

    def _calculate_adaptive_rate(self) -> float:
        """Calculate adaptive sample rate based on system performance."""
        if not self.performance_monitor:
            return self.base_sample_rate

        metrics = self.performance_monitor.get_current_metrics()
        if not metrics:
            return self.base_sample_rate

        # Calculate load factor (0.0 = no load, 1.0 = high load)
        cpu_load = min(metrics.cpu_percent / 100.0, 1.0)
        memory_load = min(metrics.memory_percent / 100.0, 1.0)
        load_factor = max(cpu_load, memory_load)

        # Reduce sample rate as load increases
        # Use a slightly stronger curve so that very high load drops below 0.5
        sample_rate = self.base_sample_rate * (1.0 - load_factor * 0.6)
        return max(sample_rate, self.min_sample_rate)

    def _rate_limited_sample(self, record: LogRecord) -> bool:
        """Rate-limited sampling per logger/level."""
        key = f"{record.logger_name}:{record.level}"
        now = time.time()

        # Reset counter every minute
        limiter = self._rate_limiter[key]
        if now - limiter["last_reset"] > 60:
            limiter["count"] = 0
            limiter["last_reset"] = now

        # Check if within rate limit
        limit = self._rate_limits[key]
        if limiter["count"] < limit:
            limiter["count"] += 1
            return True

        return False

    def _priority_based_sample(self, record: LogRecord) -> bool:
        """Priority-based sampling with higher rates for important logs."""
        priority_weight = self._priority_weights.get(record.level, 0.5)

        import random

        return random.random() < (self.base_sample_rate * priority_weight)

    def set_rate_limit(self, logger_level: str, limit: int) -> None:
        """Set rate limit for a specific logger:level combination."""
        self._rate_limits[logger_level] = limit

    def get_stats(self) -> dict[str, Any]:
        """Get sampling statistics."""
        return {
            "strategy": self.strategy,
            "base_sample_rate": self.base_sample_rate,
            "min_sample_rate": self.min_sample_rate,
            "current_adaptive_rate": self._calculate_adaptive_rate(),
            "system_under_load": self.performance_monitor.is_system_under_load(),
        }


@contextmanager
def track_performance(
    operation_name: str,
    logger: BaseStructuredLogger | None = None,
    emit_events: bool = True,
    min_duration_ms: float = 0.0,
):
    """
    Context manager to track operation performance.

    Args:
        operation_name: Name of the operation being tracked
        logger: Optional logger for recording metrics
        emit_events: Whether to emit callback events
        min_duration_ms: Minimum duration to log (filters out very fast operations)
    """
    start_time = time.time()
    start_metrics = None

    # Collect start metrics if available
    monitor = PerformanceMonitor(enable_collection=False)
    try:
        start_metrics = monitor.collect_metrics()
    except Exception:
        pass

    try:
        yield
    finally:
        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        # Skip if duration is too short
        if duration_ms < min_duration_ms:
            return

        # Collect end metrics
        end_metrics = None
        try:
            end_metrics = monitor.collect_metrics()
        except Exception:
            pass

        # Log performance metrics
        if logger:
            data = {
                "operation": operation_name,
                "duration_ms": duration_ms,
                "start_time": start_time,
                "end_time": end_time,
            }

            if start_metrics and end_metrics:
                data.update(
                    {
                        "cpu_delta": end_metrics.process_cpu_percent
                        - start_metrics.process_cpu_percent,
                        "memory_delta_mb": end_metrics.process_memory_mb
                        - start_metrics.process_memory_mb,
                        "start_memory_mb": start_metrics.process_memory_mb,
                        "end_memory_mb": end_metrics.process_memory_mb,
                    }
                )

            logger.info(f"Performance: {operation_name} completed in {duration_ms:.2f}ms", **data)

        # Emit performance event
        if emit_events:
            event = Event(
                event_type=EventType.PERFORMANCE_METRIC,
                operation_name=operation_name,
                duration_ms=duration_ms,
                data={"operation": operation_name, "start_time": start_time, "end_time": end_time},
            )

            if end_metrics:
                event.memory_usage_mb = end_metrics.process_memory_mb
                event.cpu_percent = end_metrics.process_cpu_percent

            emit_event(event)


# Global instances
_performance_monitor: PerformanceMonitor | None = None
_log_sampler: LogSampler | None = None


def get_performance_monitor(enable_collection: bool = True, **kwargs) -> PerformanceMonitor:
    """Get the global performance monitor instance."""
    global _performance_monitor

    if _performance_monitor is None:
        _performance_monitor = PerformanceMonitor(enable_collection=enable_collection, **kwargs)

    return _performance_monitor


def get_log_sampler(strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE, **kwargs) -> LogSampler:
    """Get the global log sampler instance."""
    global _log_sampler

    if _log_sampler is None:
        _log_sampler = LogSampler(
            strategy=strategy, performance_monitor=get_performance_monitor(), **kwargs
        )

    return _log_sampler
