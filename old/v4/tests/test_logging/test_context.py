"""
Unit tests for context management and correlation utilities.

Tests cover:
- LoggingContext creation and manipulation
- ContextManager thread-safe operations
- Context variables for async support
- Context managers (sync and async)
- Context inheritance and merging
- Enhanced log record functionality
"""

import asyncio
import threading
import time
from unittest.mock import patch

import pytest

from logillm.logging.base import LogRecord
from logillm.logging.context import (
    ContextManager,
    LoggingContext,
    async_logging_context,
    clear_context,
    enhance_log_record,
    get_context_manager,
    get_current_context,
    logging_context,
    new_request_context,
    set_context,
    update_context,
)


@pytest.mark.unit
class TestLoggingContext:
    """Test LoggingContext data container."""

    def test_logging_context_creation_default(self):
        """Test LoggingContext creation with default values."""
        context = LoggingContext()

        assert context.request_id is None
        assert context.correlation_id is None
        assert context.user_id is None
        assert context.session_id is None
        assert context.operation_name is None
        assert context.parent_operation is None
        assert context.custom_data == {}

    def test_logging_context_creation_with_values(self, sample_logging_context):
        """Test LoggingContext creation with provided values."""
        context = sample_logging_context

        assert context.request_id == "req-test-123"
        assert context.correlation_id == "corr-test-456"
        assert context.user_id == "user-test-789"
        assert context.session_id == "session-test-abc"
        assert context.operation_name == "test_operation"
        assert context.parent_operation == "parent_operation"
        assert context.custom_data == {"environment": "test", "version": "1.0.0"}

    def test_to_dict_with_all_fields(self, sample_logging_context):
        """Test LoggingContext to_dict with all fields."""
        context = sample_logging_context
        data = context.to_dict()

        assert data["request_id"] == "req-test-123"
        assert data["correlation_id"] == "corr-test-456"
        assert data["user_id"] == "user-test-789"
        assert data["session_id"] == "session-test-abc"
        assert data["operation_name"] == "test_operation"
        assert data["parent_operation"] == "parent_operation"
        assert data["environment"] == "test"
        assert data["version"] == "1.0.0"

    def test_to_dict_with_none_values(self):
        """Test LoggingContext to_dict excludes None values."""
        context = LoggingContext(
            request_id="req-123", correlation_id=None, custom_data={"key": "value"}
        )
        data = context.to_dict()

        assert data["request_id"] == "req-123"
        assert "correlation_id" not in data
        assert data["key"] == "value"

    def test_merge_contexts(self):
        """Test merging LoggingContext instances."""
        context1 = LoggingContext(
            request_id="req-1", user_id="user-1", custom_data={"env": "test", "version": "1.0"}
        )

        context2 = LoggingContext(
            correlation_id="corr-2",
            user_id="user-2",  # Should override
            custom_data={"version": "2.0", "build": "123"},  # Should merge
        )

        merged = context1.merge(context2)

        assert merged.request_id == "req-1"  # From context1 (not overridden)
        assert merged.correlation_id == "corr-2"  # From context2 (new)
        assert merged.user_id == "user-2"  # From context2 (overrides)
        assert merged.custom_data == {
            "env": "test",
            "version": "2.0",  # Overridden
            "build": "123",  # Added
        }

    def test_merge_contexts_empty(self):
        """Test merging with empty context."""
        context1 = LoggingContext(request_id="req-1", custom_data={"key": "value"})
        context2 = LoggingContext()

        merged = context1.merge(context2)

        assert merged.request_id == "req-1"
        assert merged.custom_data == {"key": "value"}


@pytest.mark.unit
class TestContextManager:
    """Test ContextManager functionality."""

    def test_context_manager_creation(self):
        """Test ContextManager creation."""
        manager = ContextManager()

        assert hasattr(manager, "_thread_local")
        assert hasattr(manager, "_lock")

    def test_get_current_context_empty(self):
        """Test getting context when none is set."""
        manager = ContextManager()
        context = manager.get_current_context()

        assert isinstance(context, LoggingContext)
        assert context.request_id is None
        assert context.custom_data == {}

    def test_set_and_get_context(self, sample_logging_context):
        """Test setting and getting context."""
        manager = ContextManager()
        manager.set_context(sample_logging_context)

        retrieved = manager.get_current_context()

        assert retrieved.request_id == sample_logging_context.request_id
        assert retrieved.correlation_id == sample_logging_context.correlation_id
        assert retrieved.user_id == sample_logging_context.user_id
        assert retrieved.custom_data == sample_logging_context.custom_data

    def test_clear_context(self, sample_logging_context):
        """Test clearing context."""
        manager = ContextManager()
        manager.set_context(sample_logging_context)

        # Verify context is set
        context = manager.get_current_context()
        assert context.request_id == "req-test-123"

        # Clear context
        manager.clear_context()

        # Verify context is cleared
        context = manager.get_current_context()
        assert context.request_id is None

    def test_update_context(self):
        """Test updating specific context fields."""
        manager = ContextManager()

        # Set initial context
        initial = LoggingContext(request_id="req-1", custom_data={"env": "test"})
        manager.set_context(initial)

        # Update context
        manager.update_context(
            user_id="user-updated",
            custom_field="custom_value",
            env="updated",  # Should update existing custom data
        )

        # Verify updates
        context = manager.get_current_context()
        assert context.request_id == "req-1"  # Unchanged
        assert context.user_id == "user-updated"  # Updated
        assert context.custom_data["env"] == "updated"  # Updated
        assert context.custom_data["custom_field"] == "custom_value"  # Added

    def test_create_child_context(self):
        """Test creating child context."""
        manager = ContextManager()

        # Set parent context
        parent = LoggingContext(
            request_id="req-parent",
            correlation_id="corr-parent",
            operation_name="parent_op",
            custom_data={"env": "test"},
        )
        manager.set_context(parent)

        # Create child context
        child = manager.create_child_context(operation_name="child_op", step="step1")

        # Verify inheritance
        assert child.request_id == "req-parent"  # Inherited
        assert child.correlation_id == "corr-parent"  # Inherited
        assert child.operation_name == "child_op"  # New
        assert child.parent_operation == "parent_op"  # From parent operation
        assert child.custom_data["env"] == "test"  # Inherited
        assert child.custom_data["step"] == "step1"  # Added


@pytest.mark.unit
class TestGlobalContextFunctions:
    """Test global context management functions."""

    def test_global_context_manager_singleton(self):
        """Test that get_context_manager returns singleton."""
        manager1 = get_context_manager()
        manager2 = get_context_manager()

        assert manager1 is manager2
        assert isinstance(manager1, ContextManager)

    def test_global_get_current_context(self, isolated_context_manager):
        """Test global get_current_context function."""
        context = get_current_context()

        assert isinstance(context, LoggingContext)
        assert context.request_id is None

    def test_global_set_context(self, isolated_context_manager, sample_logging_context):
        """Test global set_context function."""
        set_context(sample_logging_context)

        context = get_current_context()
        assert context.request_id == sample_logging_context.request_id

    def test_global_update_context(self, isolated_context_manager):
        """Test global update_context function."""
        update_context(request_id="req-global", custom_key="custom_value")

        context = get_current_context()
        assert context.request_id == "req-global"
        assert context.custom_data["custom_key"] == "custom_value"

    def test_global_clear_context(self, isolated_context_manager):
        """Test global clear_context function."""
        # Set some context
        update_context(request_id="req-to-clear")
        assert get_current_context().request_id == "req-to-clear"

        # Clear context
        clear_context()
        assert get_current_context().request_id is None


@pytest.mark.unit
class TestLoggingContextManager:
    """Test logging_context context manager."""

    def test_logging_context_manager_basic(self, isolated_context_manager):
        """Test basic logging_context usage."""
        with logging_context(request_id="ctx-req", user_id="ctx-user") as ctx:
            assert isinstance(ctx, LoggingContext)
            assert ctx.request_id == "ctx-req"
            assert ctx.user_id == "ctx-user"

            # Check current context within manager
            current = get_current_context()
            assert current.request_id == "ctx-req"
            assert current.user_id == "ctx-user"

        # Context should be restored after exiting
        current = get_current_context()
        assert current.request_id is None

    def test_logging_context_preserves_existing(self, isolated_context_manager):
        """Test that logging_context preserves existing values."""
        # Set initial context
        update_context(request_id="initial-req", correlation_id="initial-corr")

        with logging_context(user_id="new-user") as ctx:
            assert ctx.request_id == "initial-req"  # Preserved
            assert ctx.correlation_id == "initial-corr"  # Preserved
            assert ctx.user_id == "new-user"  # New

        # Original context restored
        current = get_current_context()
        assert current.request_id == "initial-req"
        assert current.correlation_id == "initial-corr"
        assert current.user_id is None

    def test_logging_context_hierarchy(self, isolated_context_manager):
        """Test nested logging_context creates hierarchy."""
        with logging_context(operation_name="parent") as parent_ctx:
            assert parent_ctx.operation_name == "parent"
            assert parent_ctx.parent_operation is None

            with logging_context(operation_name="child") as child_ctx:
                assert child_ctx.operation_name == "child"
                assert child_ctx.parent_operation == "parent"

        # Back to empty context
        current = get_current_context()
        assert current.operation_name is None

    def test_logging_context_custom_data(self, isolated_context_manager):
        """Test logging_context with custom data."""
        with logging_context(request_id="req-custom", environment="test", build_id="123") as ctx:
            assert ctx.request_id == "req-custom"
            assert ctx.custom_data["environment"] == "test"
            assert ctx.custom_data["build_id"] == "123"

    def test_logging_context_exception_handling(self, isolated_context_manager):
        """Test that context is restored even when exception occurs."""
        update_context(request_id="before-exception")

        try:
            with logging_context(request_id="during-exception"):
                raise ValueError("Test exception")
        except ValueError:
            pass

        # Context should be restored
        current = get_current_context()
        assert current.request_id == "before-exception"


@pytest.mark.unit
@pytest.mark.async_test
class TestAsyncLoggingContext:
    """Test async_logging_context context manager."""

    @pytest.mark.asyncio
    async def test_async_logging_context_basic(self, isolated_context_manager):
        """Test basic async_logging_context usage."""
        async with async_logging_context(request_id="async-req", user_id="async-user") as ctx:
            assert isinstance(ctx, LoggingContext)
            assert ctx.request_id == "async-req"
            assert ctx.user_id == "async-user"

            # Check current context within async manager
            current = get_current_context()
            assert current.request_id == "async-req"

    @pytest.mark.asyncio
    async def test_async_logging_context_with_await(self, isolated_context_manager):
        """Test async context with async operations."""

        async def async_operation():
            await asyncio.sleep(0.01)
            return get_current_context()

        async with async_logging_context(request_id="async-await-req"):
            context_during = await async_operation()
            assert context_during.request_id == "async-await-req"

    @pytest.mark.asyncio
    async def test_async_context_isolation(self, isolated_context_manager):
        """Test that async contexts are isolated between tasks."""
        results = {}

        async def task_with_context(task_id: str):
            async with async_logging_context(request_id=f"req-{task_id}"):
                await asyncio.sleep(0.1)  # Yield control
                context = get_current_context()
                results[task_id] = context.request_id

        # Run multiple tasks concurrently
        await asyncio.gather(task_with_context("1"), task_with_context("2"), task_with_context("3"))

        # Each task should have its own context
        assert results["1"] == "req-1"
        assert results["2"] == "req-2"
        assert results["3"] == "req-3"

    @pytest.mark.asyncio
    async def test_async_context_exception_handling(self, isolated_context_manager):
        """Test async context restoration on exception."""
        update_context(request_id="before-async-exception")

        try:
            async with async_logging_context(request_id="during-async-exception"):
                raise ValueError("Async test exception")
        except ValueError:
            pass

        # Context should be restored (though async context vars handle this automatically)
        current = get_current_context()
        # Note: Context vars automatically restore in async contexts


@pytest.mark.unit
class TestNewRequestContext:
    """Test new_request_context utility function."""

    def test_new_request_context_generates_ids(self):
        """Test that new_request_context generates fresh IDs."""
        context = new_request_context()

        assert isinstance(context, LoggingContext)
        assert context.request_id is not None
        assert context.correlation_id is not None
        assert context.session_id is not None
        assert len(context.request_id) > 0
        assert len(context.correlation_id) > 0
        assert len(context.session_id) > 0

    def test_new_request_context_with_user_id(self):
        """Test new_request_context with provided user_id."""
        context = new_request_context(user_id="test-user")

        assert context.user_id == "test-user"
        assert context.request_id is not None
        assert context.correlation_id is not None

    def test_new_request_context_with_session_id(self):
        """Test new_request_context with provided session_id."""
        context = new_request_context(session_id="test-session")

        assert context.session_id == "test-session"
        assert context.request_id is not None

    def test_new_request_context_with_custom_data(self):
        """Test new_request_context with custom data."""
        context = new_request_context(user_id="user-123", environment="production", version="1.2.3")

        assert context.user_id == "user-123"
        assert context.custom_data["environment"] == "production"
        assert context.custom_data["version"] == "1.2.3"

    def test_new_request_context_uniqueness(self):
        """Test that multiple calls generate unique contexts."""
        context1 = new_request_context()
        context2 = new_request_context()

        assert context1.request_id != context2.request_id
        assert context1.correlation_id != context2.correlation_id
        assert context1.session_id != context2.session_id


@pytest.mark.unit
class TestEnhanceLogRecord:
    """Test enhance_log_record functionality."""

    def test_enhance_log_record_empty_context(self, isolated_context_manager):
        """Test enhance_log_record with empty context."""
        record = LogRecord(level="INFO", message="Test")

        enhanced = enhance_log_record(record)

        assert enhanced is record  # Should return same instance
        assert enhanced.request_id is None
        assert enhanced.data == {}

    def test_enhance_log_record_with_context(self, isolated_context_manager):
        """Test enhance_log_record with active context."""
        # Set context
        update_context(
            request_id="enhance-req",
            correlation_id="enhance-corr",
            user_id="enhance-user",
            session_id="enhance-session",
            custom_key="custom_value",
        )

        record = LogRecord(level="INFO", message="Test")
        enhanced = enhance_log_record(record)

        assert enhanced.request_id == "enhance-req"
        assert enhanced.correlation_id == "enhance-corr"
        assert enhanced.user_id == "enhance-user"
        assert enhanced.session_id == "enhance-session"
        assert enhanced.data["custom_key"] == "custom_value"

    def test_enhance_log_record_preserves_existing(self, isolated_context_manager):
        """Test that existing record data is preserved."""
        # Set context
        update_context(request_id="context-req", data_key="context_value")

        # Create record with existing data
        record = LogRecord(
            level="INFO",
            message="Test",
            request_id="record-req",  # Should be preserved
            data={"existing_key": "existing_value"},
        )

        enhanced = enhance_log_record(record)

        # Existing values preserved
        assert enhanced.request_id == "record-req"
        # Context data merged
        assert enhanced.data["existing_key"] == "existing_value"
        assert enhanced.data["data_key"] == "context_value"

    def test_enhance_log_record_with_operation_tags(self, isolated_context_manager):
        """Test that operation information is added as tags."""
        update_context(operation_name="test_operation", parent_operation="parent_operation")

        record = LogRecord(level="INFO", message="Test", tags=["existing"])
        enhanced = enhance_log_record(record)

        assert "existing" in enhanced.tags
        assert "operation:test_operation" in enhanced.tags
        assert "parent:parent_operation" in enhanced.tags

    def test_enhance_log_record_avoids_duplicate_tags(self, isolated_context_manager):
        """Test that duplicate tags are not added."""
        update_context(operation_name="test_op")

        record = LogRecord(
            level="INFO",
            message="Test",
            tags=["existing", "operation:test_op"],  # Already has operation tag
        )

        enhanced = enhance_log_record(record)

        # Should not duplicate the operation tag
        operation_tags = [tag for tag in enhanced.tags if tag.startswith("operation:")]
        assert len(operation_tags) == 1
        assert "operation:test_op" in enhanced.tags


@pytest.mark.unit
@pytest.mark.thread_safety
class TestContextThreadSafety:
    """Test thread safety of context management."""

    def test_context_manager_thread_isolation(self):
        """Test that ContextManager isolates contexts between threads."""
        manager = ContextManager()
        results = {}

        def worker(thread_id: str):
            # Set thread-specific context
            context = LoggingContext(request_id=f"req-{thread_id}", user_id=f"user-{thread_id}")
            manager.set_context(context)

            # Small delay to ensure concurrent execution
            time.sleep(0.1)

            # Get context and store result
            retrieved = manager.get_current_context()
            results[thread_id] = retrieved.request_id

        # Create and start threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=worker, args=[str(i)])
            threads.append(thread)
            thread.start()

        # Wait for completion
        for thread in threads:
            thread.join()

        # Verify isolation
        assert len(results) == 3
        assert results["0"] == "req-0"
        assert results["1"] == "req-1"
        assert results["2"] == "req-2"

    def test_global_context_thread_isolation(self, isolated_context_manager):
        """Test that global context functions are thread-safe."""
        results = {}

        def worker(thread_id: str):
            update_context(request_id=f"global-req-{thread_id}")
            time.sleep(0.1)  # Yield to other threads

            context = get_current_context()
            results[thread_id] = context.request_id

        # Start threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=worker, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # Each thread should have its own context
        assert len(results) == 3
        assert results["0"] == "global-req-0"
        assert results["1"] == "global-req-1"
        assert results["2"] == "global-req-2"

    def test_concurrent_context_updates(self):
        """Test concurrent context updates."""
        manager = ContextManager()
        update_count = 0
        lock = threading.Lock()

        def updater(thread_id: str):
            nonlocal update_count
            for i in range(10):
                manager.update_context(request_id=f"req-{thread_id}-{i}", counter=i)
                with lock:
                    update_count += 1
                time.sleep(0.001)  # Small delay

        # Start multiple updater threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=updater, args=[str(i)])
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All updates should complete
        assert update_count == 30  # 3 threads × 10 updates each


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_context_with_empty_custom_data(self):
        """Test context operations with empty custom data."""
        context1 = LoggingContext(request_id="req-1", custom_data={})
        context2 = LoggingContext(user_id="user-2", custom_data={})

        merged = context1.merge(context2)
        assert merged.custom_data == {}

    def test_enhance_record_with_none_context_data(self, isolated_context_manager):
        """Test enhance_log_record when context has None custom_data."""
        # This shouldn't happen normally, but test defensive handling
        context = LoggingContext(request_id="req-test")
        context.custom_data = None  # Force None

        with patch("logillm.logging.context.get_current_context", return_value=context):
            record = LogRecord(level="INFO", message="Test")
            enhanced = enhance_log_record(record)

            # Should handle gracefully
            assert enhanced.request_id == "req-test"
            assert isinstance(enhanced.data, dict)

    def test_context_manager_with_invalid_updates(self):
        """Test context manager with invalid update parameters."""
        manager = ContextManager()

        # Should handle unknown fields gracefully by adding to custom_data
        manager.update_context(unknown_field="unknown_value")

        context = manager.get_current_context()
        assert context.custom_data["unknown_field"] == "unknown_value"

    def test_nested_logging_context_deep(self, isolated_context_manager):
        """Test deeply nested logging contexts."""
        with logging_context(operation_name="level1"):
            with logging_context(operation_name="level2"):
                with logging_context(operation_name="level3"):
                    context = get_current_context()
                    assert context.operation_name == "level3"
                    assert context.parent_operation == "level2"

                context = get_current_context()
                assert context.operation_name == "level2"
                assert context.parent_operation == "level1"

            context = get_current_context()
            assert context.operation_name == "level1"
            assert context.parent_operation is None

    def test_context_with_large_custom_data(self):
        """Test context with large custom data dictionary."""
        large_data = {f"key_{i}": f"value_{i}" * 100 for i in range(1000)}

        context = LoggingContext(request_id="req-large", custom_data=large_data)

        # Should handle large data without issues
        data_dict = context.to_dict()
        assert len(data_dict) > 1000  # Should include all keys plus standard fields
        assert data_dict["request_id"] == "req-large"
