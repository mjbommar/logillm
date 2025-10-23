"""
Unit tests for callback system and event handling.

Tests cover:
- Event creation and serialization
- EventCallback base functionality
- LoggingCallback and PerformanceCallback implementations
- CallbackRegistry event dispatch
- Async callback support
- Module and operation tracking context managers
- Thread safety and error handling
"""

import asyncio
import threading
import time
from unittest.mock import Mock, patch

import pytest

from logillm.logging.base import LogRecord
from logillm.logging.callbacks import (
    AsyncCallbackProtocol,
    CallbackRegistry,
    Event,
    EventCallback,
    EventType,
    LoggingCallback,
    PerformanceCallback,
    emit_event,
    get_callback_registry,
    register_async_callback,
    register_callback,
    track_async_module,
    track_module,
)


@pytest.mark.unit
class TestEvent:
    """Test Event data structure."""

    def test_event_creation_basic(self):
        """Test basic Event creation."""
        event = Event(event_type=EventType.MODULE_START)

        assert event.event_type == EventType.MODULE_START
        assert isinstance(event.timestamp, float)
        assert isinstance(event.event_id, str)
        assert len(event.event_id) > 0
        assert event.data == {}
        assert event.tags == []

    def test_event_creation_with_all_fields(self, sample_event):
        """Test Event creation with all fields."""
        event = sample_event

        assert event.event_type == EventType.MODULE_START
        assert event.timestamp == 1234567890.123
        assert event.event_id == "event-123"
        assert event.module_name == "test_module"
        assert event.operation_name == "test_operation"
        assert event.request_id == "req-123"
        assert event.correlation_id == "corr-456"
        assert event.data == {"param": "value"}
        assert event.tags == ["test"]
        assert event.duration_ms == 100.0

    def test_event_to_log_record(self, sample_event):
        """Test Event conversion to LogRecord."""
        event = sample_event
        record = event.to_log_record(level="DEBUG")

        assert isinstance(record, LogRecord)
        assert record.level == "DEBUG"
        assert record.timestamp == event.timestamp
        assert record.request_id == event.request_id
        assert record.correlation_id == event.correlation_id
        assert record.data == event.data
        assert f"event:{event.event_type}" in record.tags
        assert "test" in record.tags
        assert record.duration_ms == event.duration_ms

    def test_event_generate_message_module_start(self):
        """Test Event message generation for module start."""
        event = Event(event_type=EventType.MODULE_START, module_name="test_module")

        message = event._generate_message()
        assert message == "Module 'test_module' started"

    def test_event_generate_message_module_end(self):
        """Test Event message generation for module end."""
        event = Event(event_type=EventType.MODULE_END, module_name="test_module", duration_ms=250.5)

        message = event._generate_message()
        assert message == "Module 'test_module' completed (took 250.50ms)"

    def test_event_generate_message_module_error(self):
        """Test Event message generation for module error."""
        event = Event(
            event_type=EventType.MODULE_ERROR,
            module_name="test_module",
            error_message="Something went wrong",
        )

        message = event._generate_message()
        assert message == "Module 'test_module' failed: Something went wrong"

    def test_event_generate_message_operation_start(self):
        """Test Event message generation for operation start."""
        event = Event(event_type=EventType.OPERATION_START, operation_name="data_processing")

        message = event._generate_message()
        assert message == "Operation 'data_processing' started"

    def test_event_generate_message_performance_metric(self):
        """Test Event message generation for performance metrics."""
        event = Event(
            event_type=EventType.PERFORMANCE_METRIC,
            duration_ms=150.0,
            memory_usage_mb=64.5,
            cpu_percent=25.3,
        )

        message = event._generate_message()
        assert "duration: 150.00ms" in message
        assert "memory: 64.50MB" in message
        assert "CPU: 25.3%" in message

    def test_event_generate_message_custom(self):
        """Test Event message generation for custom events."""
        event = Event(event_type=EventType.CUSTOM)

        message = event._generate_message()
        assert message == "Event: custom"


@pytest.mark.unit
class TestEventCallback:
    """Test EventCallback base class."""

    def test_event_callback_is_abstract(self):
        """Test that EventCallback cannot be instantiated directly."""
        with pytest.raises(TypeError):
            EventCallback()

    def test_event_callback_subclass_basic(self):
        """Test EventCallback subclass implementation."""

        class TestCallback(EventCallback):
            def __init__(self):
                super().__init__()
                self.handled_events = []

            def handle_event(self, event):
                self.handled_events.append(event)

        callback = TestCallback()

        assert callback.enabled is True
        assert callback.event_types == set(EventType)
        assert callback.handled_events == []

    def test_event_callback_with_specific_types(self):
        """Test EventCallback with specific event types."""

        class TestCallback(EventCallback):
            def handle_event(self, event):
                pass

        callback = TestCallback(event_types={EventType.MODULE_START, EventType.MODULE_END})

        assert callback.event_types == {EventType.MODULE_START, EventType.MODULE_END}
        assert EventType.MODULE_ERROR not in callback.event_types

    def test_should_handle_enabled(self):
        """Test should_handle when callback is enabled."""

        class TestCallback(EventCallback):
            def handle_event(self, event):
                pass

        callback = TestCallback(event_types={EventType.MODULE_START})

        # Should handle matching event type
        event = Event(event_type=EventType.MODULE_START)
        assert callback.should_handle(event) is True

        # Should not handle non-matching event type
        event = Event(event_type=EventType.MODULE_END)
        assert callback.should_handle(event) is False

    def test_should_handle_disabled(self):
        """Test should_handle when callback is disabled."""

        class TestCallback(EventCallback):
            def handle_event(self, event):
                pass

        callback = TestCallback(event_types={EventType.MODULE_START})
        callback.enabled = False

        # Should not handle even matching event type when disabled
        event = Event(event_type=EventType.MODULE_START)
        assert callback.should_handle(event) is False


@pytest.mark.unit
class TestLoggingCallback:
    """Test LoggingCallback implementation."""

    def test_logging_callback_creation(self, mock_logger):
        """Test LoggingCallback creation."""
        callback = LoggingCallback(logger=mock_logger)

        assert callback.logger == mock_logger
        assert callback.enabled is True
        assert EventType.MODULE_START in callback.event_types
        assert EventType.MODULE_ERROR in callback.log_level_map

    def test_logging_callback_default_logger(self):
        """Test LoggingCallback with default logger."""
        with patch("logillm.logging.callbacks.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            callback = LoggingCallback()

            mock_get_logger.assert_called_once_with("logillm.callbacks")
            assert callback.logger == mock_logger

    def test_logging_callback_custom_event_types(self, mock_logger):
        """Test LoggingCallback with custom event types."""
        event_types = {EventType.MODULE_START, EventType.MODULE_END}
        callback = LoggingCallback(logger=mock_logger, event_types=event_types)

        assert callback.event_types == event_types

    def test_logging_callback_custom_log_levels(self, mock_logger):
        """Test LoggingCallback with custom log level mapping."""
        log_level_map = {EventType.MODULE_START: "DEBUG", EventType.MODULE_ERROR: "CRITICAL"}
        callback = LoggingCallback(logger=mock_logger, log_level_map=log_level_map)

        assert callback.log_level_map[EventType.MODULE_START] == "DEBUG"
        assert callback.log_level_map[EventType.MODULE_ERROR] == "CRITICAL"

    def test_handle_event_logs_correctly(self, mock_logger):
        """Test that handle_event logs events correctly."""
        callback = LoggingCallback(logger=mock_logger)

        event = Event(
            event_type=EventType.MODULE_START, module_name="test_module", data={"param": "value"}
        )

        callback.handle_event(event)

        # Should call logger.log with the event converted to LogRecord
        mock_logger.log.assert_called_once()
        record = mock_logger.log.call_args[0][0]
        assert isinstance(record, LogRecord)
        assert record.level == "INFO"  # Default for MODULE_START
        assert "Module 'test_module' started" in record.message

    def test_handle_event_different_levels(self, mock_logger):
        """Test handle_event with different event types and log levels."""
        callback = LoggingCallback(logger=mock_logger)

        test_cases = [
            (EventType.MODULE_START, "INFO"),
            (EventType.MODULE_ERROR, "ERROR"),
            (EventType.OPERATION_END, "DEBUG"),
            (EventType.REQUEST_ERROR, "ERROR"),
        ]

        for event_type, expected_level in test_cases:
            event = Event(event_type=event_type)
            callback.handle_event(event)

            # Get the last call to logger.log
            record = mock_logger.log.call_args[0][0]
            assert record.level == expected_level


@pytest.mark.unit
class TestPerformanceCallback:
    """Test PerformanceCallback implementation."""

    def test_performance_callback_creation(self):
        """Test PerformanceCallback creation."""
        callback = PerformanceCallback()

        assert callback.enabled is True
        assert EventType.MODULE_END in callback.event_types
        assert EventType.OPERATION_END in callback.event_types
        assert callback.track_slow_operations is True
        assert callback.slow_threshold_ms == 1000.0
        assert callback.metrics == {}

    def test_performance_callback_custom_options(self):
        """Test PerformanceCallback with custom options."""
        event_types = {EventType.MODULE_END}
        callback = PerformanceCallback(
            event_types=event_types, track_slow_operations=False, slow_threshold_ms=500.0
        )

        assert callback.event_types == event_types
        assert callback.track_slow_operations is False
        assert callback.slow_threshold_ms == 500.0

    def test_handle_event_tracks_metrics(self):
        """Test that handle_event tracks performance metrics."""
        callback = PerformanceCallback()

        event = Event(event_type=EventType.MODULE_END, module_name="test_module", duration_ms=250.0)

        callback.handle_event(event)

        # Should track the metric
        assert "test_module" in callback.metrics
        assert callback.metrics["test_module"] == [250.0]

    def test_handle_event_multiple_operations(self):
        """Test handle_event with multiple operations."""
        callback = PerformanceCallback()

        # Multiple events for the same operation
        for duration in [100.0, 200.0, 300.0]:
            event = Event(
                event_type=EventType.MODULE_END, module_name="test_module", duration_ms=duration
            )
            callback.handle_event(event)

        assert callback.metrics["test_module"] == [100.0, 200.0, 300.0]

    def test_handle_event_without_duration(self):
        """Test handle_event ignores events without duration."""
        callback = PerformanceCallback()

        event = Event(
            event_type=EventType.MODULE_END,
            module_name="test_module",
            # No duration_ms
        )

        callback.handle_event(event)

        # Should not track anything
        assert "test_module" not in callback.metrics

    def test_get_operation_key_generation(self):
        """Test operation key generation logic."""
        callback = PerformanceCallback()

        test_cases = [
            (Event(module_name="mod", operation_name="op"), "mod.op"),
            (Event(module_name="mod", operation_name=None), "mod"),
            (Event(module_name=None, operation_name="op"), "op"),
            (Event(event_type=EventType.MODULE_END), "unknown.module_end"),
        ]

        for event, expected_key in test_cases:
            key = callback._get_operation_key(event)
            assert key == expected_key

    def test_track_slow_operations(self):
        """Test slow operation tracking and logging."""
        with patch("logillm.logging.callbacks.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            callback = PerformanceCallback(slow_threshold_ms=100.0)

            # Slow operation
            event = Event(
                event_type=EventType.MODULE_END, module_name="slow_module", duration_ms=250.0
            )

            callback.handle_event(event)

            # Should log warning for slow operation
            mock_logger.warning.assert_called_once()
            call_args = mock_logger.warning.call_args
            assert "Slow operation detected" in call_args[0][0]
            assert "slow_module" in call_args[0][0]
            assert "250.00ms" in call_args[0][0]

    def test_get_stats_with_data(self):
        """Test get_stats returns correct statistics."""
        callback = PerformanceCallback()

        # Add some metrics
        durations = [100.0, 200.0, 300.0, 400.0, 500.0]
        for duration in durations:
            event = Event(
                event_type=EventType.MODULE_END, module_name="test_module", duration_ms=duration
            )
            callback.handle_event(event)

        stats = callback.get_stats("test_module")

        assert stats is not None
        assert stats["count"] == 5
        assert stats["min_ms"] == 100.0
        assert stats["max_ms"] == 500.0
        assert stats["mean_ms"] == 300.0  # (100+200+300+400+500)/5
        assert stats["total_ms"] == 1500.0

    def test_get_stats_no_data(self):
        """Test get_stats with no data."""
        callback = PerformanceCallback()

        stats = callback.get_stats("nonexistent_module")
        assert stats is None


@pytest.mark.unit
class TestCallbackRegistry:
    """Test CallbackRegistry functionality."""

    def test_callback_registry_creation(self):
        """Test CallbackRegistry creation."""
        registry = CallbackRegistry()

        assert registry.callbacks == []
        assert registry.async_callbacks == []
        assert hasattr(registry, "lock")

    def test_register_callback(self):
        """Test registering synchronous callbacks."""
        registry = CallbackRegistry()
        callback = Mock(spec=EventCallback)

        registry.register_callback(callback)

        assert callback in registry.callbacks
        assert len(registry.callbacks) == 1

    def test_register_async_callback(self):
        """Test registering asynchronous callbacks."""
        registry = CallbackRegistry()
        callback = Mock(spec=AsyncCallbackProtocol)

        registry.register_async_callback(callback)

        assert callback in registry.async_callbacks
        assert len(registry.async_callbacks) == 1

    def test_unregister_callback(self):
        """Test unregistering callbacks."""
        registry = CallbackRegistry()
        sync_callback = Mock(spec=EventCallback)
        async_callback = Mock(spec=AsyncCallbackProtocol)

        registry.register_callback(sync_callback)
        registry.register_async_callback(async_callback)

        # Unregister sync callback
        result = registry.unregister_callback(sync_callback)
        assert result is True
        assert sync_callback not in registry.callbacks

        # Unregister async callback
        result = registry.unregister_callback(async_callback)
        assert result is True
        assert async_callback not in registry.async_callbacks

        # Try to unregister non-existent callback
        result = registry.unregister_callback(Mock())
        assert result is False

    @patch("logillm.logging.callbacks.get_current_context")
    def test_emit_event_enhances_context(self, mock_get_context):
        """Test that emit_event enhances events with current context."""
        from logillm.logging.context import LoggingContext

        context = LoggingContext(
            request_id="ctx-req",
            correlation_id="ctx-corr",
            user_id="ctx-user",
            session_id="ctx-session",
        )
        mock_get_context.return_value = context

        registry = CallbackRegistry()
        callback = Mock(spec=EventCallback)
        callback.should_handle.return_value = True
        registry.register_callback(callback)

        event = Event(event_type=EventType.MODULE_START)
        registry.emit_event(event)

        # Event should be enhanced with context
        assert event.request_id == "ctx-req"
        assert event.correlation_id == "ctx-corr"
        assert event.user_id == "ctx-user"
        assert event.session_id == "ctx-session"

        # Callback should be called
        callback.handle_event.assert_called_once_with(event)

    def test_emit_event_to_sync_callbacks(self):
        """Test emit_event calls sync callbacks."""
        registry = CallbackRegistry()

        # Create callbacks
        callback1 = Mock(spec=EventCallback)
        callback1.should_handle.return_value = True
        callback2 = Mock(spec=EventCallback)
        callback2.should_handle.return_value = False  # Should not be called

        registry.register_callback(callback1)
        registry.register_callback(callback2)

        event = Event(event_type=EventType.MODULE_START)
        registry.emit_event(event)

        # Only callback1 should be called
        callback1.handle_event.assert_called_once_with(event)
        callback2.handle_event.assert_not_called()

    def test_emit_event_handles_callback_errors(self):
        """Test that callback errors are handled gracefully."""
        registry = CallbackRegistry()
        registry._handle_callback_error = Mock()

        callback = Mock(spec=EventCallback)
        callback.should_handle.return_value = True
        callback.handle_event.side_effect = Exception("Callback error")

        registry.register_callback(callback)

        event = Event(event_type=EventType.MODULE_START)
        registry.emit_event(event)

        # Error handler should be called
        registry._handle_callback_error.assert_called_once()

    def test_handle_callback_error_logs_error(self):
        """Test that callback errors are logged."""
        with patch("logillm.logging.callbacks.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            registry = CallbackRegistry()
            callback = Mock()
            callback.__class__.__name__ = "TestCallback"

            event = Event(event_type=EventType.MODULE_START, event_id="test-event")
            error = Exception("Test error")

            registry._handle_callback_error(callback, event, error)

            # Should log error
            mock_logger.error.assert_called_once()
            call_args = mock_logger.error.call_args
            assert "Error in callback TestCallback" in call_args[0][0]


@pytest.mark.unit
@pytest.mark.async_test
class TestAsyncCallbacks:
    """Test async callback functionality."""

    @pytest.mark.asyncio
    async def test_emit_async_callbacks(self):
        """Test emit_event with async callbacks."""
        registry = CallbackRegistry()

        # Create async callback
        async_callback = Mock()
        async_callback.return_value = asyncio.coroutine(lambda: None)()

        registry.register_async_callback(async_callback)

        event = Event(event_type=EventType.MODULE_START)

        # Emit event (this creates async task)
        registry.emit_event(event)

        # Give async task time to run
        await asyncio.sleep(0.1)

        # Async callback should have been called
        async_callback.assert_called_once_with(event)

    @pytest.mark.asyncio
    async def test_async_callback_error_handling(self):
        """Test error handling in async callbacks."""
        registry = CallbackRegistry()
        registry._handle_callback_error = Mock()

        # Create failing async callback
        async def failing_callback(event):
            raise Exception("Async callback error")

        registry.register_async_callback(failing_callback)

        event = Event(event_type=EventType.MODULE_START)
        registry.emit_event(event)

        # Give async task time to run and fail
        await asyncio.sleep(0.1)

        # Error handler should be called
        registry._handle_callback_error.assert_called_once()


@pytest.mark.unit
class TestGlobalCallbackFunctions:
    """Test global callback management functions."""

    def test_get_callback_registry_singleton(self):
        """Test that get_callback_registry returns singleton."""
        registry1 = get_callback_registry()
        registry2 = get_callback_registry()

        assert registry1 is registry2
        assert isinstance(registry1, CallbackRegistry)

    @patch("logillm.logging.callbacks._callback_registry")
    def test_emit_event_global(self, mock_registry):
        """Test global emit_event function."""
        event = Event(event_type=EventType.MODULE_START)

        emit_event(event)

        mock_registry.emit_event.assert_called_once_with(event)

    @patch("logillm.logging.callbacks._callback_registry")
    def test_register_callback_global(self, mock_registry):
        """Test global register_callback function."""
        callback = Mock(spec=EventCallback)

        register_callback(callback)

        mock_registry.register_callback.assert_called_once_with(callback)

    @patch("logillm.logging.callbacks._callback_registry")
    def test_register_async_callback_global(self, mock_registry):
        """Test global register_async_callback function."""
        callback = Mock(spec=AsyncCallbackProtocol)

        register_async_callback(callback)

        mock_registry.register_async_callback.assert_called_once_with(callback)


@pytest.mark.unit
class TestTrackModule:
    """Test track_module context manager."""

    @patch("logillm.logging.callbacks.emit_event")
    @patch("logillm.logging.callbacks.update_context")
    def test_track_module_success(self, mock_update_context, mock_emit_event):
        """Test track_module with successful execution."""
        with track_module("test_module", param="value") as start_event:
            assert isinstance(start_event, Event)
            assert start_event.event_type == EventType.MODULE_START
            assert start_event.module_name == "test_module"
            assert start_event.data == {"param": "value"}

            # Context should be updated
            mock_update_context.assert_called_once_with(operation_name="test_module")

        # Should emit start and end events
        assert mock_emit_event.call_count == 2

        # Check start event
        start_call = mock_emit_event.call_args_list[0]
        start_event_arg = start_call[0][0]
        assert start_event_arg.event_type == EventType.MODULE_START
        assert start_event_arg.module_name == "test_module"

        # Check end event
        end_call = mock_emit_event.call_args_list[1]
        end_event_arg = end_call[0][0]
        assert end_event_arg.event_type == EventType.MODULE_END
        assert end_event_arg.module_name == "test_module"
        assert end_event_arg.duration_ms is not None
        assert end_event_arg.duration_ms > 0

    @patch("logillm.logging.callbacks.emit_event")
    def test_track_module_with_exception(self, mock_emit_event):
        """Test track_module with exception."""
        test_exception = ValueError("Test error")

        with pytest.raises(ValueError):
            with track_module("test_module"):
                raise test_exception

        # Should emit start and error events
        assert mock_emit_event.call_count == 2

        # Check error event
        error_call = mock_emit_event.call_args_list[1]
        error_event_arg = error_call[0][0]
        assert error_event_arg.event_type == EventType.MODULE_ERROR
        assert error_event_arg.module_name == "test_module"
        assert error_event_arg.error == test_exception
        assert error_event_arg.error_message == "Test error"
        assert error_event_arg.stack_trace is not None
        assert "Traceback" in error_event_arg.stack_trace


@pytest.mark.unit
@pytest.mark.async_test
class TestTrackAsyncModule:
    """Test track_async_module context manager."""

    @pytest.mark.asyncio
    @patch("logillm.logging.callbacks.emit_event")
    @patch("logillm.logging.callbacks.update_context")
    async def test_track_async_module_success(self, mock_update_context, mock_emit_event):
        """Test track_async_module with successful execution."""
        async with track_async_module("async_module", param="value") as start_event:
            assert isinstance(start_event, Event)
            assert start_event.event_type == EventType.MODULE_START
            assert start_event.module_name == "async_module"
            assert start_event.data == {"param": "value"}

            # Context should be updated
            mock_update_context.assert_called_once_with(operation_name="async_module")

            # Simulate async work
            await asyncio.sleep(0.01)

        # Should emit start and end events
        assert mock_emit_event.call_count == 2

        # Check events
        start_event_call = mock_emit_event.call_args_list[0][0][0]
        assert start_event_call.event_type == EventType.MODULE_START

        end_event_call = mock_emit_event.call_args_list[1][0][0]
        assert end_event_call.event_type == EventType.MODULE_END
        assert end_event_call.duration_ms > 10  # Should have some duration from sleep

    @pytest.mark.asyncio
    @patch("logillm.logging.callbacks.emit_event")
    async def test_track_async_module_with_exception(self, mock_emit_event):
        """Test track_async_module with exception."""
        test_exception = ValueError("Async test error")

        with pytest.raises(ValueError):
            async with track_async_module("async_module"):
                raise test_exception

        # Should emit start and error events
        assert mock_emit_event.call_count == 2

        # Check error event
        error_event_call = mock_emit_event.call_args_list[1][0][0]
        assert error_event_call.event_type == EventType.MODULE_ERROR
        assert error_event_call.error == test_exception


@pytest.mark.unit
@pytest.mark.thread_safety
class TestCallbackThreadSafety:
    """Test thread safety of callback system."""

    def test_registry_thread_safety(self):
        """Test CallbackRegistry thread safety."""
        registry = CallbackRegistry()
        callbacks = []

        def register_callbacks():
            for i in range(10):
                callback = Mock(spec=EventCallback)
                callback.should_handle.return_value = True
                registry.register_callback(callback)
                callbacks.append(callback)
                time.sleep(0.001)

        # Start multiple threads registering callbacks
        threads = []
        for i in range(3):
            thread = threading.Thread(target=register_callbacks)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Should have all callbacks registered
        assert len(registry.callbacks) == 30
        assert len(callbacks) == 30

    def test_concurrent_event_emission(self):
        """Test concurrent event emission."""
        registry = CallbackRegistry()
        handled_events = []
        lock = threading.Lock()

        def mock_handler(event):
            with lock:
                handled_events.append(event.event_id)

        callback = Mock(spec=EventCallback)
        callback.should_handle.return_value = True
        callback.handle_event.side_effect = mock_handler
        registry.register_callback(callback)

        def emit_events():
            for i in range(10):
                event = Event(event_type=EventType.MODULE_START)
                registry.emit_event(event)
                time.sleep(0.001)

        # Start multiple threads emitting events
        threads = []
        for i in range(3):
            thread = threading.Thread(target=emit_events)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All events should be handled
        assert len(handled_events) == 30

    def test_performance_callback_thread_safety(self):
        """Test PerformanceCallback thread safety."""
        callback = PerformanceCallback()

        def track_performance():
            for i in range(100):
                event = Event(
                    event_type=EventType.MODULE_END,
                    module_name="concurrent_module",
                    duration_ms=float(i + 1),
                )
                callback.handle_event(event)

        # Start multiple threads tracking performance
        threads = []
        for i in range(3):
            thread = threading.Thread(target=track_performance)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Should have tracked all metrics
        assert "concurrent_module" in callback.metrics
        assert len(callback.metrics["concurrent_module"]) == 300  # 3 threads × 100 events


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_event_with_none_values(self):
        """Test Event handles None values gracefully."""
        event = Event(
            event_type=EventType.MODULE_START,
            module_name=None,
            operation_name=None,
            data=None,
            tags=None,
        )

        message = event._generate_message()
        assert "Module 'None' started" in message

        record = event.to_log_record()
        assert isinstance(record, LogRecord)
        assert record.data == {}  # Should use default factory
        assert record.tags == []  # Should use default factory

    def test_performance_callback_with_negative_duration(self):
        """Test PerformanceCallback handles negative duration."""
        callback = PerformanceCallback()

        event = Event(event_type=EventType.MODULE_END, module_name="test_module", duration_ms=-10.0)

        # Should handle gracefully
        callback.handle_event(event)

        assert "test_module" in callback.metrics
        assert callback.metrics["test_module"] == [-10.0]

    def test_callback_registry_with_no_callbacks(self):
        """Test CallbackRegistry with no registered callbacks."""
        registry = CallbackRegistry()

        event = Event(event_type=EventType.MODULE_START)

        # Should not raise exception
        registry.emit_event(event)

    def test_track_module_zero_duration(self):
        """Test track_module with very fast execution."""
        with patch("logillm.logging.callbacks.emit_event") as mock_emit_event:
            with track_module("fast_module"):
                pass  # Very fast execution

            # Should still emit events with small duration
            assert mock_emit_event.call_count == 2
            end_event = mock_emit_event.call_args_list[1][0][0]
            assert end_event.duration_ms >= 0  # Should be non-negative

    def test_logging_callback_with_unknown_event_type(self, mock_logger):
        """Test LoggingCallback with unknown event type."""
        callback = LoggingCallback(logger=mock_logger)

        # Create event with custom event type not in log_level_map
        event = Event(event_type=EventType.CUSTOM)

        callback.handle_event(event)

        # Should use default level
        record = mock_logger.log.call_args[0][0]
        assert record.level == "INFO"  # Default level

    def test_empty_event_data_serialization(self):
        """Test Event serialization with empty data."""
        event = Event(event_type=EventType.MODULE_START)

        record = event.to_log_record()

        # Should handle empty data gracefully
        assert record.data == {}
        assert record.tags == [f"event:{event.event_type}"]

    def test_callback_error_with_complex_exception(self):
        """Test callback error handling with complex exception."""
        registry = CallbackRegistry()

        # Create complex exception chain
        try:
            try:
                raise ValueError("Inner error")
            except ValueError as e:
                raise RuntimeError("Outer error") from e
        except RuntimeError:
            pass

        callback = Mock(spec=EventCallback)
        callback.should_handle.return_value = True
        callback.handle_event.side_effect = complex_error
        callback.__class__.__name__ = "ComplexCallback"

        registry.register_callback(callback)

        with patch("logillm.logging.callbacks.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            event = Event(event_type=EventType.MODULE_START)
            registry.emit_event(event)

            # Should log the complex error
            mock_logger.error.assert_called_once()
            error_args = mock_logger.error.call_args
            assert "ComplexCallback" in str(error_args)
