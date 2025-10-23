# Test Specification: Error Mapping & Exception Handling

## Overview

Comprehensive test specifications for Task 007: Error handling and pydantic-ai exception mapping.
Tests verify that pydantic-ai exceptions are properly mapped to LogiLLM's exception hierarchy,
error recovery mechanisms work, and logging integration functions correctly.

## Test Categories

### 1. Exception Mapping Tests

#### 1.1 Pydantic-AI to LogiLLM Mapping
```python
def test_pydantic_user_error_maps_to_logillm():
    """Test pydantic_ai.UserError maps to LogiLLM UserError."""

def test_pydantic_model_retry_maps_to_recoverable():
    """Test ModelRetry becomes recoverable LogiLLM error."""

def test_pydantic_agent_run_error_maps():
    """Test AgentRunError becomes LogiLLMRuntimeError."""

def test_unexpected_model_behavior_maps():
    """Test UnexpectedModelBehavior preserves body and context."""

def test_model_http_error_maps_with_status():
    """Test ModelHTTPError preserves status code and provider info."""

def test_usage_limit_exceeded_maps():
    """Test UsageLimitExceeded becomes QuotaExceededError."""

def test_fallback_exception_group_handling():
    """Test FallbackExceptionGroup unwrapping and chaining."""
```

#### 1.2 Context Preservation
```python
def test_error_context_preserved():
    """Test error context transferred from pydantic-ai to LogiLLM."""

def test_correlation_id_maintained():
    """Test correlation IDs preserved through error chains."""

def test_request_id_tracking():
    """Test request IDs maintained in async contexts."""

def test_parent_error_chaining():
    """Test error chains preserve parent relationships."""
```

#### 1.3 Secret Masking
```python
def test_api_key_masked_in_context():
    """Test API keys masked in error context."""

def test_bearer_token_masked():
    """Test bearer tokens masked in error messages."""

def test_exception_tokens_used_not_masked():
    """Test tokens_used/tokens_limit not incorrectly masked."""

def test_custom_secret_patterns():
    """Test custom secret patterns are masked."""
```

### 2. Recovery Mechanism Tests

#### 2.1 Retry Logic
```python
def test_recoverable_errors_can_retry():
    """Test recoverable errors trigger retry attempts."""

def test_non_recoverable_errors_no_retry():
    """Test non-recoverable errors don't retry."""

def test_retry_with_exponential_backoff():
    """Test retry backoff calculations."""

def test_max_retries_respected():
    """Test retry limits are enforced."""
```

#### 2.2 Circuit Breaker Integration
```python
def test_circuit_breaker_opens_on_repeated_failures():
    """Test circuit breaker opens after threshold."""

def test_circuit_breaker_closes_after_timeout():
    """Test circuit breaker recovery."""

def test_half_open_state_testing():
    """Test circuit breaker half-open state."""
```

#### 2.3 Fallback Strategies
```python
def test_model_fallback_on_provider_error():
    """Test falling back to alternate model."""

def test_graceful_degradation():
    """Test degraded functionality on errors."""

def test_fallback_chain_execution():
    """Test multiple fallback attempts."""
```

### 3. Logging Integration Tests

#### 3.1 Event Emission
```python
def test_error_events_emitted():
    """Test errors emit correct events."""

def test_error_event_contains_context():
    """Test error events include full context."""

def test_error_severity_levels():
    """Test error severity properly logged."""
```

#### 3.2 Structured Logging
```python
def test_error_json_serialization():
    """Test errors serialize to JSON properly."""

def test_error_dict_format():
    """Test to_dict() includes all fields."""

def test_error_logging_with_masking():
    """Test logged errors have secrets masked."""
```

### 4. Provider-Specific Error Handling

#### 4.1 OpenAI Errors
```python
def test_openai_rate_limit_handling():
    """Test OpenAI rate limit error handling."""

def test_openai_invalid_api_key():
    """Test OpenAI authentication errors."""

def test_openai_model_not_found():
    """Test OpenAI model availability errors."""
```

#### 4.2 Anthropic Errors
```python
def test_anthropic_overloaded_error():
    """Test Anthropic overload handling."""

def test_anthropic_context_too_long():
    """Test Anthropic context limit errors."""

def test_anthropic_invalid_tool_call():
    """Test Anthropic tool validation errors."""
```

#### 4.3 Google Errors
```python
def test_google_quota_exceeded():
    """Test Google quota errors."""

def test_google_invalid_json_schema():
    """Test Google schema validation errors."""

def test_google_region_not_available():
    """Test Google regional availability."""
```

### 5. Adapter Integration Tests

#### 5.1 Signature Adapter Error Handling
```python
def test_adapter_wraps_pydantic_errors():
    """Test adapter properly wraps pydantic-ai errors."""

def test_adapter_preserves_stack_trace():
    """Test stack traces preserved through adapter."""

def test_adapter_error_recovery():
    """Test adapter can recover from errors."""
```

#### 5.2 Error Propagation
```python
def test_error_propagates_through_predict():
    """Test errors propagate through predict() calls."""

def test_async_error_propagation():
    """Test errors in async execution."""

def test_streaming_error_handling():
    """Test errors during streaming."""
```

### 6. Real Provider Integration Tests

#### 6.1 Live Error Scenarios
```python
@pytest.mark.integration
def test_real_openai_error_handling():
    """Test with actual OpenAI API errors."""

@pytest.mark.integration
def test_real_anthropic_error_handling():
    """Test with actual Anthropic API errors."""

@pytest.mark.integration
def test_real_google_error_handling():
    """Test with actual Google API errors."""
```

#### 6.2 Error Recovery E2E
```python
@pytest.mark.integration
def test_end_to_end_error_recovery():
    """Test full error recovery flow with real providers."""

@pytest.mark.integration
def test_fallback_between_providers():
    """Test falling back from one provider to another."""
```

### 7. Performance Tests

#### 7.1 Error Handling Overhead
```python
def test_exception_creation_performance():
    """Test exception creation doesn't add significant overhead."""

def test_context_masking_performance():
    """Test secret masking performance with large contexts."""

def test_error_serialization_performance():
    """Test error serialization speed."""
```

## Test Implementation Guidelines

### Setup Requirements
```python
@pytest.fixture
def mock_pydantic_error():
    """Create mock pydantic-ai errors for testing."""

@pytest.fixture
def error_mapper():
    """Create error mapper instance."""

@pytest.fixture
def event_logger():
    """Create event logger for integration tests."""
```

### Assertion Patterns
```python
# Check error type mapping
assert isinstance(mapped_error, LogiLLMError)
assert mapped_error.category == ErrorCategory.PROVIDER_ERROR

# Check context preservation
assert mapped_error.context["status_code"] == 429
assert mapped_error.context["api_key"] == "***MASKED***"

# Check recovery flags
assert mapped_error.recoverable is True
assert mapped_error.retry_after == 60.0

# Check logging integration
assert event_logger.last_event.type == "error"
assert event_logger.last_event.severity == ErrorSeverity.ERROR
```

### Edge Cases to Test
1. Nested exception groups
2. Circular error references
3. Very large error contexts
4. Unicode in error messages
5. Concurrent error handling
6. Memory leaks in error chains
7. Error handling during shutdown

## Acceptance Criteria

- [ ] All pydantic-ai exception types have LogiLLM mappings
- [ ] Error context and metadata preserved
- [ ] Secrets properly masked in all contexts
- [ ] Retry mechanisms respect error recoverability
- [ ] Circuit breakers integrate with error types
- [ ] Event logging captures all errors
- [ ] Provider-specific errors handled appropriately
- [ ] Performance overhead < 1ms per error
- [ ] No memory leaks in error chains
- [ ] Integration tests pass with real providers

## Test Execution Plan

1. **Unit Tests First** (no external dependencies)
   - Exception mapping logic
   - Context preservation
   - Secret masking

2. **Integration Tests** (with mocked providers)
   - Adapter integration
   - Error propagation
   - Recovery mechanisms

3. **Real Provider Tests** (requires API keys)
   - Live error scenarios
   - End-to-end recovery
   - Provider fallback

4. **Performance Tests**
   - Measure overhead
   - Profile memory usage
   - Benchmark serialization

## Notes

- Use pytest fixtures for consistent test setup
- Mock pydantic-ai errors for unit tests
- Use real providers for integration tests
- Ensure all tests are idempotent
- Test both sync and async code paths
- Verify error messages are helpful to users