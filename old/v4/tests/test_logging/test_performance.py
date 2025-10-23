"""
Unit tests for performance monitoring and sampling utilities.

Tests cover:
- PerformanceMetrics data structure
- PerformanceMonitor system monitoring
- LogSampler sampling strategies
- SamplingStrategy enum and logic
- Global instances and factory functions
- track_performance context manager
- Thread safety and resource management
- System load detection and adaptive behavior
"""

import threading
import time
from collections import deque
from unittest.mock import Mock, patch

import pytest

from logillm.logging.base import LogRecord
from logillm.logging.callbacks import Event, EventType
from logillm.logging.performance import (
    LogSampler,
    PerformanceMetrics,
    PerformanceMonitor,
    SamplingStrategy,
    get_log_sampler,
    get_performance_monitor,
    track_performance,
)


@pytest.mark.unit
class TestSamplingStrategy:
    """Test SamplingStrategy enum."""

    def test_sampling_strategy_values(self):
        """Test SamplingStrategy enum values."""
        assert SamplingStrategy.NONE == "none"
        assert SamplingStrategy.SIMPLE == "simple"
        assert SamplingStrategy.ADAPTIVE == "adaptive"
        assert SamplingStrategy.RATE_LIMITED == "rate_limited"
        assert SamplingStrategy.PRIORITY_BASED == "priority_based"

    def test_sampling_strategy_enum_membership(self):
        """Test that all sampling strategies are valid enum members."""
        strategies = [
            SamplingStrategy.NONE,
            SamplingStrategy.SIMPLE,
            SamplingStrategy.ADAPTIVE,
            SamplingStrategy.RATE_LIMITED,
            SamplingStrategy.PRIORITY_BASED,
        ]

        for strategy in strategies:
            assert strategy in SamplingStrategy
            assert isinstance(strategy, SamplingStrategy)


@pytest.mark.unit
class TestPerformanceMetrics:
    """Test PerformanceMetrics data structure."""

    def test_performance_metrics_creation_default(self):
        """Test PerformanceMetrics creation with default values."""
        metrics = PerformanceMetrics()

        assert isinstance(metrics.timestamp, float)
        assert metrics.cpu_percent == 0.0
        assert metrics.cpu_count == 0
        assert metrics.load_average is None
        assert metrics.memory_percent == 0.0
        assert metrics.memory_used_mb == 0.0
        assert metrics.memory_available_mb == 0.0
        assert metrics.memory_total_mb == 0.0
        assert metrics.disk_read_mb == 0.0
        assert metrics.disk_write_mb == 0.0
        assert metrics.disk_usage_percent == 0.0
        assert metrics.network_sent_mb == 0.0
        assert metrics.network_recv_mb == 0.0
        assert metrics.process_cpu_percent == 0.0
        assert metrics.process_memory_mb == 0.0
        assert metrics.process_threads == 0

    def test_performance_metrics_creation_with_values(self, sample_performance_metrics):
        """Test PerformanceMetrics creation with provided values."""
        metrics = sample_performance_metrics

        assert metrics.timestamp == 1234567890.123
        assert metrics.cpu_percent == 45.5
        assert metrics.cpu_count == 8
        assert metrics.load_average == [1.2, 1.5, 1.8]
        assert metrics.memory_percent == 65.0
        assert metrics.memory_used_mb == 4096.0
        assert metrics.memory_available_mb == 2048.0
        assert metrics.memory_total_mb == 8192.0
        assert metrics.disk_read_mb == 10.5
        assert metrics.disk_write_mb == 5.2
        assert metrics.disk_usage_percent == 75.0
        assert metrics.process_cpu_percent == 12.5
        assert metrics.process_memory_mb == 256.0
        assert metrics.process_threads == 15

    def test_performance_metrics_to_dict(self, sample_performance_metrics):
        """Test PerformanceMetrics to_dict conversion."""
        metrics = sample_performance_metrics
        data = metrics.to_dict()

        expected_keys = {
            "timestamp",
            "cpu_percent",
            "cpu_count",
            "load_average",
            "memory_percent",
            "memory_used_mb",
            "memory_available_mb",
            "memory_total_mb",
            "disk_read_mb",
            "disk_write_mb",
            "disk_usage_percent",
            "network_sent_mb",
            "network_recv_mb",
            "process_cpu_percent",
            "process_memory_mb",
            "process_threads",
        }

        assert set(data.keys()) == expected_keys
        assert data["timestamp"] == 1234567890.123
        assert data["cpu_percent"] == 45.5
        assert data["memory_used_mb"] == 4096.0
        assert data["load_average"] == [1.2, 1.5, 1.8]


@pytest.mark.unit
class TestPerformanceMonitor:
    """Test PerformanceMonitor functionality."""

    def test_performance_monitor_creation(self):
        """Test PerformanceMonitor creation."""
        monitor = PerformanceMonitor(
            collection_interval=2.0,
            history_size=100,
            enable_collection=False,  # Don't start background thread
        )

        assert monitor.collection_interval == 2.0
        assert monitor.history_size == 100
        assert monitor.enable_collection is False
        assert isinstance(monitor._metrics_history, deque)
        assert monitor._metrics_history.maxlen == 100
        assert monitor._collection_thread is None

    def test_performance_monitor_default_values(self):
        """Test PerformanceMonitor with default values."""
        with patch.object(PerformanceMonitor, "start_collection"):
            monitor = PerformanceMonitor()

            assert monitor.collection_interval == 1.0
            assert monitor.history_size == 60
            assert monitor.enable_collection is True

    @patch("logillm.logging.performance.psutil")
    def test_collect_metrics_basic(self, mock_psutil):
        """Test basic metrics collection."""
        # Mock psutil functions
        mock_psutil.cpu_percent.return_value = 25.5
        mock_psutil.cpu_count.return_value = 4
        mock_psutil.getloadavg.return_value = (1.0, 1.1, 1.2)

        mock_memory = Mock()
        mock_memory.percent = 60.0
        mock_memory.used = 2048 * 1024 * 1024  # 2GB in bytes
        mock_memory.available = 1024 * 1024 * 1024  # 1GB in bytes
        mock_memory.total = 4096 * 1024 * 1024  # 4GB in bytes
        mock_psutil.virtual_memory.return_value = mock_memory

        mock_disk_io = Mock()
        mock_disk_io.read_bytes = 1000000
        mock_disk_io.write_bytes = 500000
        mock_psutil.disk_io_counters.return_value = mock_disk_io

        mock_disk_usage = Mock()
        mock_disk_usage.used = 750 * 1024 * 1024 * 1024  # 750GB
        mock_disk_usage.total = 1000 * 1024 * 1024 * 1024  # 1TB
        mock_psutil.disk_usage.return_value = mock_disk_usage

        monitor = PerformanceMonitor(enable_collection=False)
        metrics = monitor.collect_metrics()

        assert isinstance(metrics, PerformanceMetrics)
        assert metrics.cpu_percent == 25.5
        assert metrics.cpu_count == 4
        assert metrics.load_average == [1.0, 1.1, 1.2]
        assert metrics.memory_percent == 60.0
        assert metrics.memory_used_mb == 2048.0
        assert metrics.memory_available_mb == 1024.0
        assert metrics.memory_total_mb == 4096.0
        assert metrics.disk_usage_percent == 75.0

    @patch("logillm.logging.performance.psutil")
    def test_collect_metrics_with_process_info(self, mock_psutil):
        """Test metrics collection with process information."""
        # Mock system metrics
        mock_psutil.cpu_percent.return_value = 30.0
        mock_psutil.cpu_count.return_value = 8
        mock_psutil.virtual_memory.return_value = Mock(
            percent=50.0, used=1024**3, available=1024**3, total=2 * 1024**3
        )
        mock_psutil.disk_io_counters.return_value = None
        mock_psutil.disk_usage.return_value = Mock(used=1, total=2)
        mock_psutil.net_io_counters.return_value = None
        mock_psutil.getloadavg.return_value = (0.5, 0.6, 0.7)

        # Mock process metrics
        mock_process = Mock()
        mock_process.cpu_percent.return_value = 15.5
        mock_process.memory_info.return_value = Mock(rss=512 * 1024 * 1024)  # 512MB
        mock_process.num_threads.return_value = 8
        mock_psutil.Process.return_value = mock_process

        monitor = PerformanceMonitor(enable_collection=False)
        metrics = monitor.collect_metrics()

        assert metrics.process_cpu_percent == 15.5
        assert metrics.process_memory_mb == 512.0
        assert metrics.process_threads == 8

    @patch("logillm.logging.performance.psutil")
    def test_collect_metrics_with_errors(self, mock_psutil):
        """Test metrics collection handles errors gracefully."""
        # Mock psutil to raise exceptions
        mock_psutil.cpu_percent.side_effect = Exception("CPU error")
        mock_psutil.virtual_memory.side_effect = Exception("Memory error")
        mock_psutil.disk_io_counters.return_value = None
        mock_psutil.disk_usage.side_effect = OSError("Disk error")

        monitor = PerformanceMonitor(enable_collection=False)

        # Should not raise exception, but return default metrics
        metrics = monitor.collect_metrics()
        assert isinstance(metrics, PerformanceMetrics)
        assert metrics.cpu_percent == 0.0  # Default value

    def test_start_stop_collection(self):
        """Test starting and stopping background collection."""
        monitor = PerformanceMonitor(
            collection_interval=0.1,  # Fast interval for testing
            enable_collection=False,
        )

        # Start collection
        monitor.start_collection()
        assert monitor._collection_thread is not None
        assert monitor._collection_thread.is_alive()
        assert not monitor._stop_event.is_set()

        # Stop collection
        monitor.stop_collection()
        assert monitor._stop_event.is_set()

        # Thread should stop (give it time)
        monitor._collection_thread.join(timeout=1.0)
        assert not monitor._collection_thread.is_alive()

    def test_collection_loop_error_handling(self):
        """Test that collection loop handles errors gracefully."""
        monitor = PerformanceMonitor(
            collection_interval=0.01,  # Very fast for testing
            enable_collection=False,
        )

        # Mock collect_metrics to raise exception
        monitor.collect_metrics = Mock(side_effect=Exception("Collection error"))

        # Start collection briefly
        monitor.start_collection()
        time.sleep(0.1)  # Let it run and fail a few times
        monitor.stop_collection()

        # Should have handled errors without crashing
        # History might be empty due to errors
        assert isinstance(monitor._metrics_history, deque)

    def test_get_current_metrics(self):
        """Test getting current metrics."""
        monitor = PerformanceMonitor(enable_collection=False)

        # No metrics yet
        assert monitor.get_current_metrics() is None

        # Add metrics manually
        metrics = PerformanceMetrics(cpu_percent=25.0)
        monitor._metrics_history.append(metrics)

        current = monitor.get_current_metrics()
        assert current == metrics
        assert current.cpu_percent == 25.0

    def test_get_average_metrics(self):
        """Test getting average metrics."""
        monitor = PerformanceMonitor(enable_collection=False)

        # No metrics
        assert monitor.get_average_metrics() is None

        # Add several metrics
        metrics_data = [
            PerformanceMetrics(cpu_percent=10.0, memory_percent=20.0),
            PerformanceMetrics(cpu_percent=20.0, memory_percent=30.0),
            PerformanceMetrics(cpu_percent=30.0, memory_percent=40.0),
        ]

        for metrics in metrics_data:
            monitor._metrics_history.append(metrics)

        avg = monitor.get_average_metrics()
        assert avg is not None
        assert avg.cpu_percent == 20.0  # (10+20+30)/3
        assert avg.memory_percent == 30.0  # (20+30+40)/3

    def test_get_average_metrics_with_window(self):
        """Test getting average metrics with custom window size."""
        monitor = PerformanceMonitor(enable_collection=False)

        # Add many metrics
        for i in range(10):
            metrics = PerformanceMetrics(cpu_percent=float(i * 10))
            monitor._metrics_history.append(metrics)

        # Get average of last 3
        avg = monitor.get_average_metrics(window_size=3)
        assert avg is not None
        # Last 3 are 70.0, 80.0, 90.0
        assert avg.cpu_percent == 80.0  # (70+80+90)/3

    def test_is_system_under_load_default_thresholds(self):
        """Test system load detection with default thresholds."""
        monitor = PerformanceMonitor(enable_collection=False)

        # No metrics - should return False
        assert monitor.is_system_under_load() is False

        # Low load
        low_load = PerformanceMetrics(
            cpu_percent=50.0, memory_percent=60.0, disk_usage_percent=70.0
        )
        monitor._metrics_history.append(low_load)
        assert monitor.is_system_under_load() is False

        # High load
        high_load = PerformanceMetrics(
            cpu_percent=85.0,  # Above 80% threshold
            memory_percent=50.0,
            disk_usage_percent=70.0,
        )
        monitor._metrics_history.clear()
        monitor._metrics_history.append(high_load)
        assert monitor.is_system_under_load() is True

    def test_is_system_under_load_custom_thresholds(self):
        """Test system load detection with custom thresholds."""
        monitor = PerformanceMonitor(enable_collection=False)

        metrics = PerformanceMetrics(cpu_percent=70.0, memory_percent=60.0, disk_usage_percent=50.0)
        monitor._metrics_history.append(metrics)

        # Custom low thresholds - should be under load
        custom_thresholds = {
            "cpu_percent": 60.0,
            "memory_percent": 50.0,
            "disk_usage_percent": 40.0,
        }
        assert monitor.is_system_under_load(custom_thresholds) is True

        # Custom high thresholds - should not be under load
        high_thresholds = {"cpu_percent": 90.0, "memory_percent": 90.0, "disk_usage_percent": 90.0}
        assert monitor.is_system_under_load(high_thresholds) is False


@pytest.mark.unit
class TestLogSampler:
    """Test LogSampler functionality."""

    def test_log_sampler_creation(self, mock_performance_monitor):
        """Test LogSampler creation."""
        sampler = LogSampler(
            strategy=SamplingStrategy.SIMPLE,
            base_sample_rate=0.5,
            min_sample_rate=0.1,
            performance_monitor=mock_performance_monitor,
        )

        assert sampler.strategy == SamplingStrategy.SIMPLE
        assert sampler.base_sample_rate == 0.5
        assert sampler.min_sample_rate == 0.1
        assert sampler.performance_monitor == mock_performance_monitor

    def test_log_sampler_default_values(self):
        """Test LogSampler with default values."""
        sampler = LogSampler()

        assert sampler.strategy == SamplingStrategy.ADAPTIVE
        assert sampler.base_sample_rate == 1.0
        assert sampler.min_sample_rate == 0.1
        assert isinstance(sampler.performance_monitor, PerformanceMonitor)

    def test_should_log_none_strategy(self, sample_log_record):
        """Test should_log with NONE strategy (always log)."""
        sampler = LogSampler(strategy=SamplingStrategy.NONE)

        # Should always return True
        for _ in range(10):
            assert sampler.should_log(sample_log_record) is True

    @patch("random.random")
    def test_should_log_simple_strategy(self, mock_random, sample_log_record):
        """Test should_log with SIMPLE strategy."""
        sampler = LogSampler(strategy=SamplingStrategy.SIMPLE, base_sample_rate=0.5)

        # Mock random to return value below threshold
        mock_random.return_value = 0.3
        assert sampler.should_log(sample_log_record) is True

        # Mock random to return value above threshold
        mock_random.return_value = 0.7
        assert sampler.should_log(sample_log_record) is False

    @patch("random.random")
    def test_should_log_adaptive_strategy(self, mock_random, sample_log_record):
        """Test should_log with ADAPTIVE strategy."""
        mock_monitor = Mock()
        mock_monitor.get_current_metrics.return_value = PerformanceMetrics(
            cpu_percent=50.0, memory_percent=60.0
        )

        sampler = LogSampler(strategy=SamplingStrategy.ADAPTIVE, performance_monitor=mock_monitor)

        # ERROR level should always be logged
        error_record = LogRecord(level="ERROR", message="Error")
        assert sampler.should_log(error_record) is True

        # Other levels depend on random and load
        mock_random.return_value = 0.3  # Below calculated threshold
        assert sampler.should_log(sample_log_record) is True

    def test_calculate_adaptive_rate(self):
        """Test adaptive rate calculation."""
        mock_monitor = Mock()

        sampler = LogSampler(
            strategy=SamplingStrategy.ADAPTIVE,
            base_sample_rate=1.0,
            min_sample_rate=0.1,
            performance_monitor=mock_monitor,
        )

        # Low load
        mock_monitor.get_current_metrics.return_value = PerformanceMetrics(
            cpu_percent=20.0, memory_percent=30.0
        )
        rate = sampler._calculate_adaptive_rate()
        assert rate > 0.5  # Should be high with low load

        # High load
        mock_monitor.get_current_metrics.return_value = PerformanceMetrics(
            cpu_percent=90.0, memory_percent=85.0
        )
        rate = sampler._calculate_adaptive_rate()
        assert rate < 0.5  # Should be lower with high load
        assert rate >= sampler.min_sample_rate  # But not below minimum

    def test_calculate_adaptive_rate_no_metrics(self):
        """Test adaptive rate when no metrics available."""
        mock_monitor = Mock()
        mock_monitor.get_current_metrics.return_value = None

        sampler = LogSampler(strategy=SamplingStrategy.ADAPTIVE, performance_monitor=mock_monitor)

        rate = sampler._calculate_adaptive_rate()
        assert rate == sampler.base_sample_rate  # Should fallback to base rate

    def test_should_log_rate_limited_strategy(self):
        """Test should_log with RATE_LIMITED strategy."""
        sampler = LogSampler(strategy=SamplingStrategy.RATE_LIMITED)

        # Set rate limit for specific logger:level
        sampler.set_rate_limit("test.logger:INFO", 3)

        record = LogRecord(level="INFO", message="Test", logger_name="test.logger")

        # First 3 should pass
        assert sampler.should_log(record) is True
        assert sampler.should_log(record) is True
        assert sampler.should_log(record) is True

        # 4th should fail (rate limited)
        assert sampler.should_log(record) is False

    def test_rate_limited_strategy_reset(self):
        """Test that rate limiting resets after time window."""
        sampler = LogSampler(strategy=SamplingStrategy.RATE_LIMITED)
        sampler.set_rate_limit("test.logger:INFO", 1)

        record = LogRecord(level="INFO", message="Test", logger_name="test.logger")

        # First should pass
        assert sampler.should_log(record) is True

        # Second should fail immediately
        assert sampler.should_log(record) is False

        # Mock time to simulate window reset
        key = "test.logger:INFO"
        limiter = sampler._rate_limiter[key]
        limiter["last_reset"] = time.time() - 61  # 61 seconds ago

        # Should pass again after reset
        assert sampler.should_log(record) is True

    @patch("random.random")
    def test_should_log_priority_based_strategy(self, mock_random):
        """Test should_log with PRIORITY_BASED strategy."""
        sampler = LogSampler(strategy=SamplingStrategy.PRIORITY_BASED, base_sample_rate=0.5)

        mock_random.return_value = 0.3

        # ERROR (priority weight 1.0) - 0.3 < 0.5 * 1.0 = 0.5
        error_record = LogRecord(level="ERROR", message="Error")
        assert sampler.should_log(error_record) is True

        # DEBUG (priority weight 0.2) - 0.3 < 0.5 * 0.2 = 0.1
        debug_record = LogRecord(level="DEBUG", message="Debug")
        assert sampler.should_log(debug_record) is False

    def test_set_rate_limit(self):
        """Test setting custom rate limits."""
        sampler = LogSampler(strategy=SamplingStrategy.RATE_LIMITED)

        sampler.set_rate_limit("custom.logger:ERROR", 5)
        assert sampler._rate_limits["custom.logger:ERROR"] == 5

        # Test with the custom rate limit
        record = LogRecord(level="ERROR", message="Test", logger_name="custom.logger")

        # Should allow 5 logs
        for _ in range(5):
            assert sampler.should_log(record) is True

        # 6th should fail
        assert sampler.should_log(record) is False

    def test_get_stats(self, mock_performance_monitor):
        """Test get_stats method."""
        mock_performance_monitor.is_system_under_load.return_value = True

        sampler = LogSampler(
            strategy=SamplingStrategy.ADAPTIVE,
            base_sample_rate=0.8,
            min_sample_rate=0.2,
            performance_monitor=mock_performance_monitor,
        )

        with patch.object(sampler, "_calculate_adaptive_rate", return_value=0.4):
            stats = sampler.get_stats()

            assert stats["strategy"] == SamplingStrategy.ADAPTIVE
            assert stats["base_sample_rate"] == 0.8
            assert stats["min_sample_rate"] == 0.2
            assert stats["current_adaptive_rate"] == 0.4
            assert stats["system_under_load"] is True


@pytest.mark.unit
class TestTrackPerformance:
    """Test track_performance context manager."""

    @patch("logillm.logging.performance.PerformanceMonitor")
    def test_track_performance_basic(self, mock_monitor_class):
        """Test basic track_performance functionality."""
        mock_monitor = Mock()
        mock_monitor.collect_metrics.side_effect = [
            PerformanceMetrics(process_memory_mb=100.0, process_cpu_percent=10.0),
            PerformanceMetrics(process_memory_mb=120.0, process_cpu_percent=15.0),
        ]
        mock_monitor_class.return_value = mock_monitor

        mock_logger = Mock()

        with track_performance("test_operation", logger=mock_logger):
            time.sleep(0.01)  # Small delay to ensure measurable duration

        # Should log performance metrics
        mock_logger.info.assert_called_once()
        call_args = mock_logger.info.call_args
        assert "test_operation completed" in call_args[0][0]
        assert "duration_ms" in call_args[1]
        assert call_args[1]["duration_ms"] > 0

    @patch("logillm.logging.performance.PerformanceMonitor")
    @patch("logillm.logging.performance.emit_event")
    def test_track_performance_with_events(self, mock_emit_event, mock_monitor_class):
        """Test track_performance emits events."""
        mock_monitor = Mock()
        mock_monitor.collect_metrics.return_value = PerformanceMetrics()
        mock_monitor_class.return_value = mock_monitor

        with track_performance("test_operation", emit_events=True):
            pass

        # Should emit performance event
        mock_emit_event.assert_called_once()
        event = mock_emit_event.call_args[0][0]
        assert isinstance(event, Event)
        assert event.event_type == EventType.PERFORMANCE_METRIC
        assert event.operation_name == "test_operation"
        assert event.duration_ms is not None

    def test_track_performance_no_events(self):
        """Test track_performance without events."""
        with patch("logillm.logging.performance.emit_event") as mock_emit_event:
            with track_performance("test_operation", emit_events=False):
                pass

            mock_emit_event.assert_not_called()

    def test_track_performance_min_duration_filter(self):
        """Test track_performance with minimum duration filter."""
        mock_logger = Mock()

        with track_performance("fast_operation", logger=mock_logger, min_duration_ms=100.0):
            pass  # Very fast operation

        # Should not log due to minimum duration filter
        mock_logger.info.assert_not_called()

    @patch("logillm.logging.performance.PerformanceMonitor")
    def test_track_performance_with_memory_delta(self, mock_monitor_class):
        """Test track_performance calculates memory delta."""
        mock_monitor = Mock()
        mock_monitor.collect_metrics.side_effect = [
            PerformanceMetrics(process_memory_mb=100.0, process_cpu_percent=10.0),
            PerformanceMetrics(process_memory_mb=150.0, process_cpu_percent=20.0),
        ]
        mock_monitor_class.return_value = mock_monitor

        mock_logger = Mock()

        with track_performance("memory_operation", logger=mock_logger):
            pass

        # Should include memory delta in log
        call_args = mock_logger.info.call_args[1]
        assert call_args["memory_delta_mb"] == 50.0  # 150 - 100
        assert call_args["start_memory_mb"] == 100.0
        assert call_args["end_memory_mb"] == 150.0
        assert call_args["cpu_delta"] == 10.0  # 20 - 10

    @patch("logillm.logging.performance.PerformanceMonitor")
    def test_track_performance_metrics_error(self, mock_monitor_class):
        """Test track_performance handles metrics collection errors."""
        mock_monitor = Mock()
        mock_monitor.collect_metrics.side_effect = Exception("Metrics error")
        mock_monitor_class.return_value = mock_monitor

        mock_logger = Mock()

        # Should not raise exception
        with track_performance("error_operation", logger=mock_logger):
            pass

        # Should still log basic performance info
        mock_logger.info.assert_called_once()
        call_args = mock_logger.info.call_args[1]
        assert "duration_ms" in call_args
        # Memory deltas should not be present due to error
        assert "memory_delta_mb" not in call_args


@pytest.mark.unit
class TestGlobalInstances:
    """Test global instance management."""

    @patch("logillm.logging.performance._performance_monitor", None)
    def test_get_performance_monitor_singleton(self):
        """Test get_performance_monitor returns singleton."""
        monitor1 = get_performance_monitor(enable_collection=False)
        monitor2 = get_performance_monitor(enable_collection=False)

        assert monitor1 is monitor2
        assert isinstance(monitor1, PerformanceMonitor)

    @patch("logillm.logging.performance._performance_monitor", None)
    def test_get_performance_monitor_with_options(self):
        """Test get_performance_monitor with custom options."""
        monitor = get_performance_monitor(
            enable_collection=False, collection_interval=2.0, history_size=200
        )

        assert monitor.collection_interval == 2.0
        assert monitor.history_size == 200
        assert monitor.enable_collection is False

    @patch("logillm.logging.performance._log_sampler", None)
    def test_get_log_sampler_singleton(self):
        """Test get_log_sampler returns singleton."""
        sampler1 = get_log_sampler()
        sampler2 = get_log_sampler()

        assert sampler1 is sampler2
        assert isinstance(sampler1, LogSampler)

    @patch("logillm.logging.performance._log_sampler", None)
    def test_get_log_sampler_with_strategy(self):
        """Test get_log_sampler with custom strategy."""
        sampler = get_log_sampler(
            strategy=SamplingStrategy.SIMPLE, base_sample_rate=0.7, min_sample_rate=0.05
        )

        assert sampler.strategy == SamplingStrategy.SIMPLE
        assert sampler.base_sample_rate == 0.7
        assert sampler.min_sample_rate == 0.05


@pytest.mark.unit
@pytest.mark.thread_safety
class TestPerformanceThreadSafety:
    """Test thread safety of performance components."""

    def test_performance_monitor_thread_safety(self):
        """Test PerformanceMonitor thread safety."""
        monitor = PerformanceMonitor(enable_collection=False)
        results = []

        def collect_worker():
            for _ in range(10):
                try:
                    metrics = monitor.collect_metrics()
                    results.append(metrics.timestamp)
                except Exception as e:
                    results.append(f"error: {e}")
                time.sleep(0.001)

        # Start multiple collection threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=collect_worker)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Should have collected metrics from all threads
        assert len(results) == 30
        # Most results should be timestamps (floats)
        timestamps = [r for r in results if isinstance(r, float)]
        assert len(timestamps) >= 25  # Allow for some potential errors

    def test_log_sampler_thread_safety(self):
        """Test LogSampler thread safety."""
        sampler = LogSampler(strategy=SamplingStrategy.RATE_LIMITED)
        sampler.set_rate_limit("test.logger:INFO", 10)  # Allow 10 per minute

        results = []

        def sample_worker():
            record = LogRecord(level="INFO", message="Test", logger_name="test.logger")
            for _ in range(5):
                result = sampler.should_log(record)
                results.append(result)
                time.sleep(0.001)

        # Start multiple sampling threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=sample_worker)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Should have results from all threads
        assert len(results) == 15  # 3 threads × 5 samples

        # Some should be True (within rate limit), some might be False
        true_count = sum(1 for r in results if r is True)
        assert true_count <= 10  # Should respect rate limit

    def test_track_performance_concurrent(self):
        """Test concurrent track_performance operations."""
        mock_logger = Mock()
        results = []

        def performance_worker(operation_id: str):
            with track_performance(f"operation_{operation_id}", logger=mock_logger):
                time.sleep(0.01)  # Small delay
                results.append(operation_id)

        # Start multiple performance tracking threads
        threads = []
        for i in range(5):
            thread = threading.Thread(target=performance_worker, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All operations should complete
        assert len(results) == 5
        assert set(results) == {"0", "1", "2", "3", "4"}

        # Logger should be called for each operation
        assert mock_logger.info.call_count == 5


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_performance_metrics_with_none_load_average(self):
        """Test PerformanceMetrics handles None load_average."""
        metrics = PerformanceMetrics(load_average=None)
        data = metrics.to_dict()

        assert data["load_average"] is None

    def test_performance_monitor_history_limit(self):
        """Test PerformanceMonitor respects history size limit."""
        monitor = PerformanceMonitor(history_size=3, enable_collection=False)

        # Add more metrics than history size
        for i in range(5):
            metrics = PerformanceMetrics(cpu_percent=float(i))
            monitor._metrics_history.append(metrics)

        # Should only keep last 3
        assert len(monitor._metrics_history) == 3
        assert monitor._metrics_history[-1].cpu_percent == 4.0
        assert monitor._metrics_history[0].cpu_percent == 2.0  # Oldest kept

    def test_log_sampler_unknown_strategy(self, sample_log_record):
        """Test LogSampler with unknown strategy falls back to default."""
        # Create sampler with valid strategy first
        sampler = LogSampler(strategy=SamplingStrategy.NONE)

        # Manually set invalid strategy
        sampler.strategy = "invalid_strategy"

        # Should handle gracefully (likely return True as fallback)
        result = sampler.should_log(sample_log_record)
        assert isinstance(result, bool)

    def test_adaptive_rate_with_extreme_values(self):
        """Test adaptive rate calculation with extreme system values."""
        mock_monitor = Mock()

        sampler = LogSampler(strategy=SamplingStrategy.ADAPTIVE, performance_monitor=mock_monitor)

        # Extreme high load (over 100%)
        mock_monitor.get_current_metrics.return_value = PerformanceMetrics(
            cpu_percent=150.0,  # Over 100%
            memory_percent=120.0,
        )

        rate = sampler._calculate_adaptive_rate()
        assert rate >= sampler.min_sample_rate  # Should not go below minimum
        assert rate <= sampler.base_sample_rate  # Should not exceed base

    def test_track_performance_with_exception(self):
        """Test track_performance when operation raises exception."""
        mock_logger = Mock()

        with pytest.raises(ValueError):
            with track_performance("failing_operation", logger=mock_logger):
                raise ValueError("Test error")

        # Should still log performance even when exception occurs
        mock_logger.info.assert_called_once()
        call_args = mock_logger.info.call_args
        assert "failing_operation completed" in call_args[0][0]

    def test_rate_limiter_with_rapid_requests(self):
        """Test rate limiter with very rapid requests."""
        sampler = LogSampler(strategy=SamplingStrategy.RATE_LIMITED)
        sampler.set_rate_limit("rapid.logger:INFO", 1)

        record = LogRecord(level="INFO", message="Rapid", logger_name="rapid.logger")

        # Fire many requests rapidly
        results = []
        for _ in range(100):
            results.append(sampler.should_log(record))

        # Only first request should pass
        true_count = sum(1 for r in results if r is True)
        assert true_count == 1
        assert results[0] is True
        assert all(r is False for r in results[1:])

    def test_performance_monitor_process_not_available(self):
        """Test PerformanceMonitor when process info is not available."""
        with patch("logillm.logging.performance.psutil.Process") as mock_process:
            mock_process.side_effect = Exception("Process not found")

            monitor = PerformanceMonitor(enable_collection=False)
            assert monitor._process is None

            # Should still collect system metrics
            with patch("logillm.logging.performance.psutil.cpu_percent", return_value=50.0):
                metrics = monitor.collect_metrics()
                assert metrics.cpu_percent == 50.0
                assert metrics.process_cpu_percent == 0.0  # Default when process not available
