# Phase 06: Comprehensive Module System Test Specification

## Overview

Complete end-to-end test suite for LogiLLM v5 module system, covering all Phase 06 components.

## Test Categories

### 1. Module Integration Tests

#### Test: Complete Module Workflow
```python
def test_complete_module_workflow():
    """Test complete workflow from signature to output."""
    # Create module with all features enabled
    module = LogiLLMModule(
        signature="question: str -> answer: str",
        model="openai:gpt-5-mini",
        enable_optimization=True,
        enable_resilience=True,
        enable_observability=True
    )

    # Execute with real provider
    answer = await module.acall(question="What is 2+2?")

    # Verify all systems work
    assert answer is not None
    assert module.get_observability_metrics()["total_tokens"] > 0
    assert module.get_resilience_metrics()["total_errors"] == 0
```

### 2. Module Types Integration

#### Test: All Module Types With Real Providers
```python
@pytest.mark.parametrize("module_type,model", [
    (Predict, "openai:gpt-5-mini"),
    (ChainOfThought, "anthropic:claude-sonnet-4-20250514"),
    (ReAct, "google-gla:gemini-2.5-flash"),
    (Retry, "openai:gpt-5-mini"),
    (Refine, "anthropic:claude-sonnet-4-20250514"),
    (Program, "google-gla:gemini-2.5-flash")
])
async def test_all_module_types_real(module_type, model):
    """Test all module types with real providers."""
    module = module_type(
        signature="input: str -> output: str",
        model=model
    )
    result = await module.acall(input="test")
    assert result is not None
```

### 3. Execution Modes

#### Test: All Execution Modes
```python
async def test_all_execution_modes():
    """Test single, multi-completion, batch, parallel, streaming."""
    module = LogiLLMModule(signature="text -> summary")

    # Single
    single = await module.acall(text="test")

    # Multi-completion
    module.n = 3
    multi = await module.acall(text="test")
    assert len(multi) == 3

    # Batch
    batch = await module.batch_process([
        {"text": "test1"},
        {"text": "test2"}
    ])
    assert len(batch) == 2

    # Parallel
    parallel = await module.parallel_process(
        [{"text": f"test{i}"} for i in range(5)],
        max_concurrency=3
    )
    assert len(parallel) == 5

    # Streaming
    chunks = []
    async for chunk in module.stream(text="test"):
        chunks.append(chunk)
    assert len(chunks) > 0
```

### 4. Tool Integration

#### Test: Tool Registration and Execution
```python
async def test_tool_integration():
    """Test tool registration and execution with real providers."""
    module = LogiLLMModule(
        signature="query: str -> result: str",
        model="openai:gpt-5-mini"
    )

    @module.tool
    def calculate(expression: str) -> float:
        return eval(expression)

    @module.tool
    async def search(query: str) -> str:
        return f"Results for {query}"

    # Execute with tools
    result = await module.acall(query="Calculate 5*8")
    assert "40" in result
```

### 5. Optimization Hooks

#### Test: Optimization State and Hooks
```python
async def test_optimization_system():
    """Test optimization hooks and parameter management."""
    module = LogiLLMModule(
        signature="text -> category",
        enable_optimization=True
    )

    # Register hooks
    pre_called = []
    post_called = []

    module.register_pre_hook(lambda x: pre_called.append(x))
    module.register_post_hook(lambda x, m: post_called.append(m))

    # Set parameters
    module.set_parameter("temperature", 0.5)
    module.set_parameter("instruction", "Be concise")

    # Execute
    await module.acall(text="test")

    # Verify hooks called
    assert len(pre_called) > 0
    assert len(post_called) > 0

    # Check optimization metrics
    metrics = module.get_optimization_metrics()
    assert metrics["total_calls"] == 1
```

### 6. State Management

#### Test: State Capture and Restoration
```python
async def test_state_management():
    """Test module state capture and restoration."""
    # Create and use module
    module1 = LogiLLMModule(signature="num: int -> doubled: int")
    await module1.acall(num=5)

    # Capture state
    state = module1.capture_state()

    # Create new module from state
    module2 = LogiLLMModule.from_state(state)

    # Should work identically
    result = await module2.acall(num=10)
    assert result == 20
```

### 7. Error Resilience

#### Test: Resilience Features
```python
async def test_resilience_system():
    """Test error handling and resilience."""
    module = LogiLLMModule(
        signature="text -> analysis",
        enable_resilience=True,
        resilience_config=ResilienceConfig(
            max_retries=3,
            circuit_breaker_enabled=True
        )
    )

    # Simulate transient error then success
    call_count = 0
    original_run = module.agent.run

    async def mock_run(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RetryableError("Transient")
        return await original_run(**kwargs)

    module.agent.run = mock_run

    # Should retry and succeed
    result = await module.acall(text="test")
    assert result is not None
    assert call_count == 3
```

### 8. Observability

#### Test: Complete Observability
```python
async def test_observability_system():
    """Test observability and metrics."""
    events = []
    callbacks = []

    config = ObservabilityConfig(
        event_handler=lambda e: events.append(e),
        enable_tracing=True
    )

    module = LogiLLMModule(
        signature="text -> summary",
        observability_config=config
    )

    module.register_metrics_callback(lambda m: callbacks.append(m))

    # Execute
    await module.acall(text="test")

    # Check events
    assert any(e.type == EventType.MODULE_START for e in events)
    assert any(e.type == EventType.MODULE_END for e in events)

    # Check metrics
    metrics = module.get_observability_metrics()
    assert metrics["total_tokens"] > 0
    assert metrics["total_cost"] > 0

    # Check trace
    trace = module.get_last_trace()
    assert trace is not None

    # Check callbacks
    assert len(callbacks) > 0
```

## Integration Test Suite

### Test: Full System Integration
```python
async def test_full_system_integration():
    """Test all Phase 06 components working together."""

    # Create fully-featured module
    module = ChainOfThought(
        signature="problem: str -> solution: str, steps: list[str]",
        model="openai:gpt-5-mini",
        enable_optimization=True,
        enable_resilience=True,
        enable_observability=True,
        n=2  # Multi-completion
    )

    # Add tools
    @module.tool
    def calculate(expr: str) -> float:
        return eval(expr)

    # Add hooks
    module.register_pre_hook(lambda x: x)
    module.register_post_hook(lambda x, m: None)

    # Set parameters
    module.set_parameter("temperature", 0.7)
    module.set_parameter("examples", ["Example: 2+2=4"])

    # Execute
    results = await module.acall(
        problem="If I have 3 apples and buy 5 more, how many do I have?"
    )

    # Should get 2 completions
    assert len(results) == 2

    # Check all systems
    assert module.get_observability_metrics()["total_calls"] == 2
    assert module.get_resilience_metrics()["total_errors"] == 0
    assert module.get_optimization_metrics()["total_calls"] == 2

    # Capture and restore state
    state = module.capture_state()
    new_module = ChainOfThought.from_state(state)
    assert new_module.parameters == module.parameters
```

## Performance Tests

### Test: Module Overhead
```python
def test_module_overhead():
    """Ensure module adds minimal overhead."""
    # Direct agent
    agent = Agent(model="openai:gpt-5-mini")

    # Module wrapper
    module = LogiLLMModule(
        signature="text -> output",
        model="openai:gpt-5-mini"
    )

    # Time both
    import time

    # Direct
    start = time.perf_counter()
    for _ in range(10):
        await agent.run("test")
    direct_time = time.perf_counter() - start

    # Module
    start = time.perf_counter()
    for _ in range(10):
        await module.acall(text="test")
    module_time = time.perf_counter() - start

    # Overhead should be < 10%
    overhead = (module_time - direct_time) / direct_time
    assert overhead < 0.1
```

## Cross-Provider Tests

### Test: Provider Compatibility
```python
@pytest.mark.parametrize("model", [
    "openai:gpt-5-mini",
    "anthropic:claude-sonnet-4-20250514",
    "google-gla:gemini-2.5-flash"
])
async def test_cross_provider_compatibility(model):
    """Test all features work with all providers."""

    module = LogiLLMModule(
        signature="text: str -> summary: str",
        model=model,
        enable_optimization=True,
        enable_resilience=True,
        enable_observability=True
    )

    # Add tool
    @module.tool
    def word_count(text: str) -> int:
        return len(text.split())

    # Execute
    result = await module.acall(text="The quick brown fox")

    # Verify
    assert result is not None
    assert module.get_observability_metrics()["total_tokens"] > 0
```

## Acceptance Criteria

### Unit Tests
- [ ] All module types tested
- [ ] All execution modes tested
- [ ] All hooks and parameters tested
- [ ] State management tested
- [ ] Resilience features tested
- [ ] Observability tested

### Integration Tests
- [ ] Real provider tests pass
- [ ] Cross-provider compatibility verified
- [ ] Tool integration works
- [ ] Full system integration passes

### Performance Tests
- [ ] Overhead < 10%
- [ ] Memory usage bounded
- [ ] No resource leaks

### Documentation
- [ ] All APIs documented
- [ ] Examples for each feature
- [ ] Migration guide from v4