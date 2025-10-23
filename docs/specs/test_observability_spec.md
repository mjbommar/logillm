# Test Specifications: Observability Through Pydantic-AI Hooks

## Overview
Comprehensive tests for integrating LogiLLM's event logging with pydantic-ai's observability capabilities.

## Test Categories

### 1. Basic Event Emission
- **Test**: Agent execution emits LogiLLM events
- **Input**: Simple predict() call with text prompt
- **Expected**:
  - MODULE_START event at prediction start
  - PROVIDER_REQUEST event when calling LLM
  - PROVIDER_RESPONSE event when receiving response
  - MODULE_END event at completion
- **Acceptance**: All events emitted with correct context

### 2. Token Usage Tracking
- **Test**: Token counts flow through event system
- **Input**: Predict call with known token usage
- **Expected**:
  - PROVIDER_RESPONSE event contains usage data
  - Input tokens, output tokens recorded
  - Total tokens calculated correctly
- **Acceptance**: Token counts match pydantic-ai's reported usage

### 3. Cost Calculation
- **Test**: Cost metrics calculated from token usage
- **Input**: Predict call with different models (OpenAI, Anthropic, Google)
- **Expected**:
  - Cost calculated based on provider pricing
  - Cost included in PERFORMANCE_METRIC event
  - Different models have different costs
- **Acceptance**: Costs match known pricing models

### 4. Error Event Emission
- **Test**: Provider errors emit appropriate events
- **Input**: Predict call that triggers provider error
- **Expected**:
  - PROVIDER_ERROR event emitted
  - Error context includes provider, model, error type
  - MODULE_ERROR event if execution fails
- **Acceptance**: Errors tracked with full context

### 5. Retry Event Tracking
- **Test**: Retry attempts emit events
- **Input**: Predict call that requires retry
- **Expected**:
  - PROVIDER_RETRY event for each retry attempt
  - Retry count and backoff included
  - Final success/failure event
- **Acceptance**: Full retry chain trackable

### 6. Request/Response Correlation
- **Test**: Events maintain correlation IDs
- **Input**: Multiple concurrent predict calls
- **Expected**:
  - Each call has unique correlation_id
  - All events in chain share correlation_id
  - Parent/child relationships preserved
- **Acceptance**: Events correlatable across async execution

### 7. Tool Call Observability
- **Test**: Tool calls emit events
- **Input**: Agent with tools that get called
- **Expected**:
  - TOOL_CALL event when tool invoked
  - TOOL_RESULT event when tool completes
  - TOOL_ERROR event if tool fails
- **Acceptance**: Tool execution fully observable

### 8. Streaming Observability
- **Test**: Streaming responses emit chunk events
- **Input**: predict.stream() call
- **Expected**:
  - Initial PROVIDER_REQUEST event
  - Stream chunk events as data arrives
  - Final PROVIDER_RESPONSE with complete usage
- **Acceptance**: Stream progress trackable

### 9. Custom Callback Integration
- **Test**: Custom callbacks receive events
- **Input**: Register custom callback, run prediction
- **Expected**:
  - Callback receives all events
  - Events include LogiLLM context
  - Callback errors don't crash execution
- **Acceptance**: Callbacks work with priority and filtering

### 10. OpenTelemetry Bridge
- **Test**: Events bridge to OpenTelemetry when configured
- **Input**: Configure OTel export, run prediction
- **Expected**:
  - Spans created for agent runs
  - Metrics exported for token usage
  - Traces maintain parent/child relationships
- **Acceptance**: Full OTel compatibility

## Implementation Strategy

### Test Infrastructure
```python
@pytest.fixture
def event_collector():
    """Collect events for verification."""
    events = []

    def callback(event):
        events.append(event)

    # Register callback
    return events, callback

@pytest.fixture
def mock_agent():
    """Agent with instrumentation enabled."""
    from pydantic_ai import Agent
    from logillm.adapters import SignatureAdapter

    agent = Agent(model=TestModel(), instrument=True)
    adapter = SignatureAdapter(agent)
    return adapter
```

### Event Verification Helpers
```python
def assert_event_emitted(events, event_type, **kwargs):
    """Assert specific event was emitted with attributes."""
    matching = [e for e in events if e.type == event_type]
    assert matching, f"No {event_type} event found"

    event = matching[0]
    for key, value in kwargs.items():
        assert event.data.get(key) == value

def assert_event_chain(events, *expected_types):
    """Assert events occurred in order."""
    event_types = [e.type for e in events]
    for expected in expected_types:
        assert expected in event_types
        # Check order...
```

### Real Model Testing
```python
@pytest.mark.integration
async def test_real_model_events():
    """Test with actual provider."""
    # Use minimal token models
    agent = create_agent("anthropic:claude-sonnet-4-20250514")

    events = []
    agent.register_callback(lambda e: events.append(e))

    result = await agent.predict("Say 'test'")

    # Verify full event chain
    assert_event_chain(events,
        EventType.MODULE_START,
        EventType.PROVIDER_REQUEST,
        EventType.PROVIDER_RESPONSE,
        EventType.MODULE_END
    )
```

## Acceptance Criteria

### Unit Tests (Mocked)
- [ ] All 10 test categories pass with TestModel
- [ ] Events contain required fields
- [ ] Context propagation works
- [ ] Error handling doesn't break flow

### Integration Tests (Real Models)
- [ ] OpenAI gpt-5-mini emits correct events
- [ ] Anthropic claude-sonnet-4 emits correct events
- [ ] Google gemini-2.5-flash emits correct events
- [ ] Token counts match actual usage
- [ ] Costs calculated correctly

### Performance Tests
- [ ] Event emission < 0.1ms overhead
- [ ] No memory leaks with many events
- [ ] Callbacks don't block execution
- [ ] Streaming doesn't buffer excessively

## Dependencies
- Phase 02 event system must be working
- Phase 04 tasks 001-007 complete
- pydantic-ai instrumentation API stable

## Risk Mitigation
- Mock providers for most tests
- Use cheapest models for integration tests
- Limit token usage in tests
- Timeout protection on all tests

## Notes
- Focus on thin adapter approach - don't reinvent pydantic-ai's observability
- Ensure events are useful for debugging and monitoring
- Consider backward compatibility with any existing logging
- Document event schema clearly for consumers