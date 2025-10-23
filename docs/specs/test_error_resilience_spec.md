# Test Specification: Error Handling & Resilience

## Overview
This document specifies comprehensive tests for integrating error handling and resilience into LogiLLM v5 modules (Phase 06, Task 007).

## Test Categories

### 1. Retry Mechanism Tests

#### 1.1 Basic Retry on Provider Errors
```python
def test_module_retries_on_provider_error():
    """Test that modules automatically retry on retryable provider errors."""
    module = LogiLLMModule(
        signature="text: str -> summary: str",
        model="openai:gpt-5-mini",
        max_retries=3,
        enable_resilience=True  # New flag
    )

    # Mock agent to fail first 2 times with retryable error
    call_count = 0

    async def mock_run(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise RateLimitError("Rate limit exceeded", retry_after=0.1)
        return "Success"

    module.agent.run = mock_run

    result = await module.acall(text="Test input")

    assert result == "Success"
    assert call_count == 3  # Failed twice, succeeded on third
```

#### 1.2 Exponential Backoff
```python
def test_exponential_backoff_retry():
    """Test exponential backoff between retries."""
    module = LogiLLMModule(
        signature="input -> output",
        retry_strategy="exponential",
        retry_base_delay=0.1,
        retry_max_delay=2.0
    )

    # Track delays between calls
    call_times = []

    async def mock_run(**kwargs):
        call_times.append(time.time())
        if len(call_times) < 3:
            raise RetryableError("Temporary failure")
        return "Success"

    module.agent.run = mock_run
    result = await module.acall(input="test")

    # Verify exponential delays
    delay1 = call_times[1] - call_times[0]
    delay2 = call_times[2] - call_times[1]
    assert delay2 > delay1 * 1.5  # Exponential increase
```

#### 1.3 Max Retries Exceeded
```python
def test_max_retries_exceeded():
    """Test that MaxRetriesExceeded is raised after exhausting retries."""
    module = LogiLLMModule(
        signature="input -> output",
        max_retries=2
    )

    # Always fail
    async def mock_run(**kwargs):
        raise RetryableError("Persistent failure")

    module.agent.run = mock_run

    with pytest.raises(MaxRetriesExceeded) as exc_info:
        await module.acall(input="test")

    assert exc_info.value.attempts == 3  # Initial + 2 retries
```

### 2. Circuit Breaker Tests

#### 2.1 Circuit Breaker Opens on Failures
```python
def test_circuit_breaker_opens():
    """Test circuit breaker opens after threshold failures."""
    module = LogiLLMModule(
        signature="input -> output",
        circuit_breaker_enabled=True,
        circuit_breaker_threshold=3,
        circuit_breaker_timeout=1.0
    )

    # Fail consistently
    async def mock_run(**kwargs):
        raise ProviderError("Service unavailable")

    module.agent.run = mock_run

    # First 3 calls fail and trip the breaker
    for i in range(3):
        with pytest.raises(ProviderError):
            await module.acall(input=f"test{i}")

    # 4th call should fail fast with CircuitBreakerOpen
    with pytest.raises(CircuitBreakerOpen):
        await module.acall(input="test4")
```

#### 2.2 Circuit Breaker Recovery
```python
def test_circuit_breaker_recovery():
    """Test circuit breaker transitions to half-open and closes."""
    module = LogiLLMModule(
        signature="input -> output",
        circuit_breaker_enabled=True,
        circuit_breaker_threshold=2,
        circuit_breaker_timeout=0.5,
        circuit_breaker_half_open_requests=1
    )

    call_count = 0

    async def mock_run(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise ProviderError("Failure")
        return "Success"

    module.agent.run = mock_run

    # Trip the breaker
    for i in range(2):
        with pytest.raises(ProviderError):
            await module.acall(input=f"fail{i}")

    # Verify breaker is open
    with pytest.raises(CircuitBreakerOpen):
        await module.acall(input="blocked")

    # Wait for timeout
    await asyncio.sleep(0.6)

    # Should allow one request (half-open)
    result = await module.acall(input="recover")
    assert result == "Success"

    # Breaker should be closed now
    result2 = await module.acall(input="normal")
    assert result2 == "Success"
```

### 3. Error Classification Tests

#### 3.1 Retryable vs Fatal Errors
```python
def test_error_classification():
    """Test that errors are correctly classified as retryable or fatal."""
    module = LogiLLMModule(
        signature="input -> output",
        max_retries=3
    )

    # Test retryable errors
    retryable_errors = [
        RateLimitError("Rate limited"),
        ProviderTimeout("Timeout"),
        RetryableError("Temporary failure"),
    ]

    for error in retryable_errors:
        assert module._is_retryable(error) is True

    # Test fatal errors
    fatal_errors = [
        AuthenticationError("Invalid API key"),
        ValidationError("Invalid input"),
        UserError("User mistake"),
    ]

    for error in fatal_errors:
        assert module._is_retryable(error) is False
```

#### 3.2 Provider-Specific Error Handling
```python
def test_provider_specific_error_handling():
    """Test provider-specific error classification and retry strategies."""
    openai_module = LogiLLMModule(
        signature="input -> output",
        model="openai:gpt-5-mini",
        enable_provider_resilience=True
    )

    # OpenAI-specific errors
    openai_error = ModelHTTPError(
        status_code=429,
        message="Rate limit",
        provider="openai",
        retry_after=2.0
    )

    retry_config = openai_module._get_retry_config(openai_error)
    assert retry_config.retry_after == 2.0
    assert retry_config.strategy == "exponential"
```

### 4. Error Context Preservation Tests

#### 4.1 Rich Error Context
```python
def test_error_context_preservation():
    """Test that error context is preserved through retries."""
    module = LogiLLMModule(
        signature="question: str -> answer: str",
        max_retries=2,
        track_error_history=True
    )

    errors = []

    async def mock_run(**kwargs):
        error = ProviderError(
            f"Attempt {len(errors) + 1} failed",
            context={"timestamp": time.time()}
        )
        errors.append(error)
        raise error

    module.agent.run = mock_run

    with pytest.raises(MaxRetriesExceeded) as exc_info:
        await module.acall(question="What is 2+2?")

    # Verify error history is preserved
    assert len(exc_info.value.error_history) == 3
    assert all(e.message.startswith("Attempt") for e in exc_info.value.error_history)
```

#### 4.2 Error Metrics Tracking
```python
def test_error_metrics_tracking():
    """Test that error metrics are tracked in module state."""
    module = LogiLLMModule(
        signature="input -> output",
        enable_optimization=True
    )

    # Cause some errors
    async def mock_run(**kwargs):
        if module.metrics["total_calls"] < 2:
            raise RetryableError("Temporary")
        return "Success"

    module.agent.run = mock_run

    result = await module.acall(input="test")

    # Check metrics
    assert module.metrics["total_errors"] == 2
    assert module.metrics["total_retries"] == 2
    assert module.optimization_state.error_rate > 0
```

### 5. Tool Failure Resilience Tests

#### 5.1 Tool Failure Handling
```python
def test_tool_failure_resilience():
    """Test graceful handling of tool failures."""
    module = LogiLLMModule(
        signature="query: str -> result: str",
        enable_tool_resilience=True
    )

    @module.tool
    def search_database(query: str) -> str:
        raise ConnectionError("Database unavailable")

    # Module should handle tool failure gracefully
    result = await module.acall(query="Find user data")

    # Should provide fallback response
    assert "unable to access database" in result.lower()
    assert module.metrics["tool_failures"] == 1
```

#### 5.2 Tool Timeout Handling
```python
def test_tool_timeout_handling():
    """Test handling of tool execution timeouts."""
    module = LogiLLMModule(
        signature="input -> output",
        tool_timeout=1.0
    )

    @module.tool
    async def slow_tool(input: str) -> str:
        await asyncio.sleep(2.0)
        return "Too late"

    # Should timeout and handle gracefully
    result = await module.acall(input="test")

    assert module.metrics["tool_timeouts"] == 1
```

### 6. Integration Tests with Real Models

#### 6.1 Real Model Retry Behavior
```python
@pytest.mark.integration
async def test_real_model_retry_on_rate_limit():
    """Test retry behavior with real model rate limits."""
    module = LogiLLMModule(
        signature="text: str -> summary: str",
        model="openai:gpt-5-mini",
        max_retries=3,
        retry_strategy="exponential"
    )

    # Simulate rapid calls to trigger rate limit
    tasks = []
    for i in range(10):
        task = module.acall(text=f"Summarize this text {i}")
        tasks.append(task)

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Some should succeed despite rate limits
    successes = [r for r in results if not isinstance(r, Exception)]
    assert len(successes) > 0

    # Check retry metrics
    assert module.metrics["total_retries"] > 0
```

#### 6.2 Cross-Provider Resilience
```python
@pytest.mark.integration
async def test_cross_provider_fallback():
    """Test fallback between providers on failures."""
    primary_module = LogiLLMModule(
        signature="text: str -> category: str",
        model="openai:gpt-5-mini",
        fallback_models=["anthropic:claude-sonnet-4-20250514", "google-gla:gemini-2.5-flash"]
    )

    # Mock primary to fail
    original_run = primary_module.agent.run
    call_count = 0

    async def failing_run(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ProviderError("Primary provider down")
        return await original_run(**kwargs)

    primary_module.agent.run = failing_run

    result = await primary_module.acall(text="Categorize this text")

    assert result is not None
    assert primary_module.metrics["provider_fallbacks"] == 1
```

### 7. Validation Error Handling Tests

#### 7.1 Input Validation Errors
```python
def test_input_validation_error_handling():
    """Test handling of input validation errors."""
    module = LogiLLMModule(
        signature="age: int -> category: str",
        validate_inputs=True
    )

    # Invalid input type
    with pytest.raises(ValidationError) as exc_info:
        await module.acall(age="not_an_integer")

    assert "age must be an integer" in str(exc_info.value)
    assert exc_info.value.recoverable is False  # Not retryable
```

#### 7.2 Output Validation Recovery
```python
def test_output_validation_recovery():
    """Test recovery from output validation errors."""
    module = LogiLLMModule(
        signature="input: str -> count: int",
        output_validation_retries=2
    )

    call_count = 0

    async def mock_run(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "not_a_number"  # Invalid
        return 42  # Valid

    module.agent.run = mock_run

    result = await module.acall(input="Count items")

    assert result == 42
    assert call_count == 2  # Retried once
```

### 8. Performance and Resource Tests

#### 8.1 Retry Performance Impact
```python
def test_retry_performance_overhead():
    """Test that retry logic has minimal performance overhead."""
    # Module without resilience
    basic_module = LogiLLMModule("input -> output")

    # Module with resilience
    resilient_module = LogiLLMModule(
        signature="input -> output",
        enable_resilience=True,
        max_retries=3,
        circuit_breaker_enabled=True
    )

    # Measure overhead on successful calls
    start = time.perf_counter()
    for _ in range(100):
        await basic_module.acall(input="test")
    basic_time = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(100):
        await resilient_module.acall(input="test")
    resilient_time = time.perf_counter() - start

    # Overhead should be < 5%
    overhead = (resilient_time - basic_time) / basic_time
    assert overhead < 0.05
```

#### 8.2 Resource Cleanup on Errors
```python
def test_resource_cleanup_on_errors():
    """Test that resources are properly cleaned up on errors."""
    module = LogiLLMModule(
        signature="input -> output",
        max_retries=2
    )

    resources_acquired = []
    resources_released = []

    async def mock_run(**kwargs):
        resource_id = len(resources_acquired)
        resources_acquired.append(resource_id)

        try:
            raise ProviderError("Failure")
        finally:
            resources_released.append(resource_id)

    module.agent.run = mock_run

    with pytest.raises(MaxRetriesExceeded):
        await module.acall(input="test")

    # All resources should be released
    assert len(resources_acquired) == 3  # Initial + 2 retries
    assert len(resources_released) == 3
    assert resources_acquired == resources_released
```

## Error Categories to Test

1. **Provider Errors**
   - Rate limits
   - Timeouts
   - Service unavailable
   - Authentication failures

2. **Validation Errors**
   - Input type mismatches
   - Output parsing failures
   - Schema violations

3. **Tool Errors**
   - Tool execution failures
   - Tool timeouts
   - Missing tool dependencies

4. **System Errors**
   - Out of memory
   - Disk full
   - Network failures

## Configuration Options to Test

```python
resilience_config = {
    # Retry Configuration
    "max_retries": 3,
    "retry_strategy": "exponential",  # or "linear", "fixed"
    "retry_base_delay": 0.1,
    "retry_max_delay": 10.0,
    "retry_jitter": 0.1,

    # Circuit Breaker Configuration
    "circuit_breaker_enabled": True,
    "circuit_breaker_threshold": 5,
    "circuit_breaker_timeout": 60.0,
    "circuit_breaker_half_open_requests": 2,

    # Error Tracking
    "track_error_history": True,
    "max_error_history": 10,

    # Validation
    "validate_inputs": True,
    "validate_outputs": True,
    "output_validation_retries": 2,

    # Tool Resilience
    "tool_timeout": 30.0,
    "tool_failure_fallback": True,

    # Provider Fallback
    "fallback_models": [],
    "enable_provider_resilience": True,
}
```

## Test Execution Requirements

- Unit tests must pass without API keys
- Integration tests require valid API keys for all providers
- Performance tests should complete in < 10 seconds
- Resource tests should verify no leaks
- Thread-safety tests for concurrent operations
- Async compatibility verification