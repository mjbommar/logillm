"""
Tests for the Retry module.
"""

import asyncio
import time

import pytest

from logillm.core.modules.retry import (
    CircuitBreakerState,
    Retry,
    RetryAttempt,
    RetryConfig,
    RetryPolicy,
)
from logillm.core.modules.types import BackoffStrategy, ExecutionContext, ModuleCapability


class TestRetryModule:
    """Test suite for Retry module."""

    def test_retry_creation(self):
        """Test basic module creation."""
        retry_module = Retry()
        assert retry_module.config is not None
        assert retry_module.get_capabilities() == [ModuleCapability.ERROR_HANDLING]
        assert len(retry_module.attempts) == 0

    def test_retry_with_custom_config(self):
        """Test creation with custom configuration."""
        config = RetryConfig(
            max_attempts=5, base_delay=2.0, backoff_strategy=BackoffStrategy.LINEAR
        )
        retry_module = Retry(config)

        typed_config = retry_module.get_config()
        assert typed_config.max_attempts == 5
        assert typed_config.base_delay == 2.0
        assert typed_config.backoff_strategy == BackoffStrategy.LINEAR

    @pytest.mark.asyncio
    async def test_successful_execution_no_retry(self):
        """Test successful function execution without retries."""
        retry_module = Retry()

        def successful_function():
            return "success"

        result = await retry_module.execute_with_retry(successful_function)

        assert result == "success"
        assert len(retry_module.attempts) == 0  # No retries needed

    @pytest.mark.asyncio
    async def test_async_successful_execution(self):
        """Test successful async function execution."""
        retry_module = Retry()

        async def successful_async_function():
            return "async_success"

        result = await retry_module.execute_with_retry(successful_async_function)

        assert result == "async_success"
        assert len(retry_module.attempts) == 0

    @pytest.mark.asyncio
    async def test_retry_on_failure(self):
        """Test retry behavior on transient failures."""
        config = RetryConfig(max_attempts=3, base_delay=0.1)
        retry_module = Retry(config)

        call_count = 0

        def failing_then_succeeding_function():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Transient network error")
            return "success_after_retries"

        result = await retry_module.execute_with_retry(failing_then_succeeding_function)

        assert result == "success_after_retries"
        assert call_count == 3
        assert len(retry_module.attempts) == 2  # Two failed attempts before success

    @pytest.mark.asyncio
    async def test_retry_exhaustion(self):
        """Test behavior when all retries are exhausted."""
        config = RetryConfig(max_attempts=2, base_delay=0.1)
        retry_module = Retry(config)

        def always_failing_function():
            raise ConnectionError("Persistent error")

        with pytest.raises(ConnectionError, match="Persistent error"):
            await retry_module.execute_with_retry(always_failing_function)

        assert len(retry_module.attempts) == 2  # All attempts failed

    @pytest.mark.asyncio
    async def test_non_retryable_error(self):
        """Test that non-retryable errors are not retried."""
        retry_module = Retry()

        def function_with_non_retryable_error():
            raise ValueError("Invalid input - not retryable")

        with pytest.raises(ValueError, match="Invalid input"):
            await retry_module.execute_with_retry(function_with_non_retryable_error)

        # Should fail immediately without retries
        assert len(retry_module.attempts) == 1
        assert not retry_module.attempts[0].recoverable

    def test_should_retry_logic(self):
        """Test retry decision logic for different exceptions."""
        retry_module = Retry()

        # Retryable exceptions
        assert retry_module.should_retry(ConnectionError("Network issue"))
        assert retry_module.should_retry(TimeoutError("Request timeout"))
        assert retry_module.should_retry(OSError("System error"))

        # Non-retryable exceptions
        assert not retry_module.should_retry(ValueError("Invalid value"))
        assert not retry_module.should_retry(TypeError("Type error"))

    def test_custom_retryable_exceptions(self):
        """Test custom retryable exception configuration."""
        config = RetryConfig(
            retryable_exceptions=["CustomError"],
            non_retryable_exceptions=["ConnectionError"],  # Override default
        )
        retry_module = Retry(config)

        # ConnectionError should not be retryable due to override
        assert not retry_module.should_retry(ConnectionError("Should not retry"))

    def test_delay_calculations(self):
        """Test different backoff strategies."""
        # Exponential backoff
        exp_config = RetryConfig(
            base_delay=1.0,
            backoff_factor=2.0,
            backoff_strategy=BackoffStrategy.EXPONENTIAL,
            jitter=False,
        )
        exp_retry = Retry(exp_config)

        assert exp_retry.calculate_delay(1) == 1.0
        assert exp_retry.calculate_delay(2) == 2.0
        assert exp_retry.calculate_delay(3) == 4.0

        # Linear backoff
        linear_config = RetryConfig(
            base_delay=1.0, backoff_strategy=BackoffStrategy.LINEAR, jitter=False
        )
        linear_retry = Retry(linear_config)

        assert linear_retry.calculate_delay(1) == 1.0
        assert linear_retry.calculate_delay(2) == 2.0
        assert linear_retry.calculate_delay(3) == 3.0

        # Fixed backoff
        fixed_config = RetryConfig(
            base_delay=2.0, backoff_strategy=BackoffStrategy.FIXED, jitter=False
        )
        fixed_retry = Retry(fixed_config)

        assert fixed_retry.calculate_delay(1) == 2.0
        assert fixed_retry.calculate_delay(2) == 2.0
        assert fixed_retry.calculate_delay(3) == 2.0

    def test_max_delay_enforcement(self):
        """Test that maximum delay is enforced."""
        config = RetryConfig(
            base_delay=1.0,
            max_delay=5.0,
            backoff_factor=10.0,  # Would cause large delays
            backoff_strategy=BackoffStrategy.EXPONENTIAL,
            jitter=False,
        )
        retry_module = Retry(config)

        # Even with large backoff factor, should be capped at max_delay
        assert retry_module.calculate_delay(10) <= 5.0

    def test_jitter_application(self):
        """Test that jitter is applied when enabled."""
        config = RetryConfig(
            base_delay=1.0, jitter=True, jitter_range=0.5, backoff_strategy=BackoffStrategy.FIXED
        )
        retry_module = Retry(config)

        # With jitter, delays should vary
        delays = [retry_module.calculate_delay(1) for _ in range(10)]

        # Should have some variation (not all identical)
        assert len(set(delays)) > 1
        # All delays should be positive
        assert all(delay > 0 for delay in delays)

    @pytest.mark.asyncio
    async def test_circuit_breaker_functionality(self):
        """Test circuit breaker pattern."""
        config = RetryConfig(
            enable_circuit_breaker=True,
            circuit_failure_threshold=2,
            circuit_recovery_timeout=0.1,  # Short for testing
            max_attempts=1,  # Fail fast
        )
        retry_module = Retry(config)

        def failing_function():
            raise ConnectionError("Service unavailable")

        # First few failures should be attempted
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await retry_module.execute_with_retry(failing_function, operation_id="test_service")

        # Circuit should now be open - next call should fail immediately
        with pytest.raises(RuntimeError, match="Circuit breaker is open"):
            await retry_module.execute_with_retry(failing_function, operation_id="test_service")

        # After timeout, circuit should allow requests again
        await asyncio.sleep(0.15)

        with pytest.raises(ConnectionError):  # Should try again, not circuit breaker error
            await retry_module.execute_with_retry(failing_function, operation_id="test_service")

    def test_circuit_breaker_reset(self):
        """Test manual circuit breaker reset."""
        config = RetryConfig(enable_circuit_breaker=True)
        retry_module = Retry(config)

        # Manually trigger circuit open state
        circuit = retry_module._get_circuit_breaker("test_op")
        circuit.is_open = True
        circuit.failure_count = 10

        # Reset circuit breaker
        success = retry_module.reset_circuit_breaker("test_op")
        assert success is True

        # Circuit should be closed now
        assert not circuit.is_open
        assert circuit.failure_count == 0

    @pytest.mark.asyncio
    async def test_execution_through_base_interface(self):
        """Test retry execution through base module interface."""
        retry_module = Retry()
        context = ExecutionContext(session_id="test")

        def test_function(value):
            return f"processed_{value}"

        result = await retry_module.execute_with_context(
            context, func=test_function, args=("test_data",)
        )

        assert result.success is True
        assert result.data == "processed_test_data"

    class MockRetryable:
        """Mock object implementing Retryable protocol."""

        def __init__(self, fail_count=1):
            self.fail_count = fail_count
            self.attempt_count = 0

        async def execute(self):
            self.attempt_count += 1
            if self.attempt_count <= self.fail_count:
                raise ConnectionError("Mock failure")
            return "success"

        def is_retryable_error(self, error):
            return isinstance(error, ConnectionError)

    @pytest.mark.asyncio
    async def test_retryable_object_execution(self):
        """Test execution of object implementing Retryable protocol."""
        retry_module = Retry()
        retryable_obj = self.MockRetryable(fail_count=2)

        result = await retry_module.execute_retryable_operation(retryable_obj)

        assert result == "success"
        assert retryable_obj.attempt_count == 3  # Failed twice, succeeded on third

    def test_retry_statistics(self):
        """Test retry statistics collection."""
        retry_module = Retry()

        # Add some mock attempts
        retry_module.attempts.extend(
            [
                RetryAttempt(
                    attempt_number=1,
                    error="ConnectionError",
                    error_type="ConnectionError",
                    wait_time=1.0,
                    recoverable=True,
                ),
                RetryAttempt(
                    attempt_number=2,
                    error="TimeoutError",
                    error_type="TimeoutError",
                    wait_time=2.0,
                    recoverable=True,
                ),
            ]
        )

        stats = retry_module.get_retry_statistics()

        assert stats["total_attempts"] == 2
        assert stats["total_wait_time"] == 3.0
        assert len(stats["most_common_errors"]) > 0
        assert stats["most_common_errors"][0]["error_type"] in ["ConnectionError", "TimeoutError"]

    def test_retry_history_management(self):
        """Test retry history management."""
        retry_module = Retry()

        # Add some attempts
        retry_module.attempts.append(
            RetryAttempt(
                attempt_number=1, error="Test error", error_type="TestError", wait_time=1.0
            )
        )

        history = retry_module.get_attempts_history()
        assert len(history) == 1
        assert history[0].error == "Test error"

        # Clear history
        retry_module.clear_attempts_history()
        assert len(retry_module.attempts) == 0

    def test_predefined_policies(self):
        """Test predefined retry policies."""
        # Conservative policy
        conservative = RetryPolicy.conservative()
        assert conservative.max_attempts == 2
        assert conservative.base_delay == 2.0
        assert conservative.backoff_factor == 1.5

        # Aggressive policy
        aggressive = RetryPolicy.aggressive()
        assert aggressive.max_attempts == 5
        assert aggressive.base_delay == 0.5
        assert aggressive.jitter is True

        # Network resilient policy
        network = RetryPolicy.network_resilient()
        assert network.enable_circuit_breaker is True
        assert "ConnectionError" in network.retryable_exceptions

        # Database resilient policy
        database = RetryPolicy.database_resilient()
        assert "OperationalError" in database.retryable_exceptions
        assert "IntegrityError" in database.non_retryable_exceptions


class TestCircuitBreakerState:
    """Test suite for CircuitBreakerState."""

    def test_initial_state(self):
        """Test initial circuit breaker state."""
        circuit = CircuitBreakerState()

        assert circuit.failure_count == 0
        assert circuit.last_failure_time is None
        assert not circuit.is_open

    def test_failure_recording(self):
        """Test failure recording and threshold."""
        circuit = CircuitBreakerState()
        config = RetryConfig(circuit_failure_threshold=3)

        # Record failures below threshold
        circuit.record_failure(config)
        circuit.record_failure(config)
        assert not circuit.is_open
        assert circuit.failure_count == 2

        # Record failure that crosses threshold
        circuit.record_failure(config)
        assert circuit.is_open
        assert circuit.failure_count == 3

    def test_success_recording(self):
        """Test success recording and state reset."""
        circuit = CircuitBreakerState()
        config = RetryConfig()

        # Simulate open circuit
        circuit.failure_count = 5
        circuit.is_open = True

        # Record success should reset
        circuit.record_success()
        assert not circuit.is_open
        assert circuit.failure_count == 0

    def test_recovery_timeout(self):
        """Test circuit recovery timeout logic."""
        circuit = CircuitBreakerState()
        config = RetryConfig(circuit_recovery_timeout=0.1)

        # Open the circuit
        for _ in range(config.circuit_failure_threshold):
            circuit.record_failure(config)

        assert circuit.is_open
        assert not circuit.should_allow_request(config)

        # Wait for recovery timeout
        time.sleep(0.15)

        # Should allow request after timeout
        assert circuit.should_allow_request(config)
        assert not circuit.is_open  # Should be closed after allowing request
