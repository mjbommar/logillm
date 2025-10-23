# Test Specification: State Management & Checkpoints

## Overview
This document specifies comprehensive tests for LogiLLM v5's state management and checkpoint functionality (Phase 06, Task 006).

## Test Categories

### 1. State Serialization Tests

#### 1.1 Basic State Capture
```python
def test_module_state_capture():
    """Test that module state can be captured accurately."""
    # Create module with specific configuration
    module = LogiLLMModule(
        signature="text: str -> summary: str",
        model="openai:gpt-5-mini",
        n=2
    )

    # Capture state
    state = module.capture_state()

    # Verify state contains expected fields
    assert state.signature == module.signature
    assert state.model == module.model
    assert state.parameters == module.parameters
    assert state.metrics == module.metrics
    assert state.n == 2
```

#### 1.2 State with Optimization
```python
def test_state_with_optimization():
    """Test state capture with optimization features enabled."""
    module = LogiLLMModule(
        signature="text: str -> category: str",
        enable_optimization=True
    )

    # Execute to generate metrics
    result = await module.acall(text="Test input")

    # Capture state including optimization data
    state = module.capture_state()

    assert state.optimization_state is not None
    assert state.optimization_state.total_calls > 0
    assert state.optimization_state.collected_examples != []
```

#### 1.3 State Serialization to JSON
```python
def test_state_json_serialization():
    """Test that state can be serialized to JSON."""
    module = LogiLLMModule("input -> output")
    state = module.capture_state()

    # Serialize to JSON
    json_str = state.to_json()

    # Verify JSON is valid
    parsed = json.loads(json_str)
    assert parsed["module_type"] == "LogiLLMModule"
    assert "created_at" in parsed
    assert "signature" in parsed
```

### 2. State Restoration Tests

#### 2.1 Basic Restoration
```python
def test_module_state_restoration():
    """Test that module can be restored from captured state."""
    # Create and configure original module
    original = LogiLLMModule(
        signature="question: str -> answer: str",
        model="anthropic:claude-sonnet-4-20250514"
    )
    original.parameters = {"temperature": 0.7}

    # Capture state
    state = original.capture_state()

    # Create new module from state
    restored = LogiLLMModule.from_state(state)

    # Verify restoration
    assert restored.signature == original.signature
    assert restored.model == original.model
    assert restored.parameters == original.parameters
```

#### 2.2 Restoration with Examples
```python
def test_restoration_with_examples():
    """Test restoration preserves collected examples."""
    module = LogiLLMModule("text -> sentiment", enable_optimization=True)

    # Collect examples
    await module.acall(text="I love this!")
    await module.acall(text="This is terrible")

    state = module.capture_state()
    restored = LogiLLMModule.from_state(state)

    assert len(restored.optimization_state.collected_examples) == 2
```

### 3. Checkpoint Management Tests

#### 3.1 Checkpoint Creation
```python
def test_checkpoint_creation():
    """Test creating checkpoints at specific intervals."""
    executor = DurableExecutor(
        checkpoint_dir=Path("/tmp/test_checkpoints"),
        checkpoint_interval=2
    )

    module = LogiLLMModule("input -> output")

    # Execute multiple times
    for i in range(5):
        result, snapshot = await executor.execute_with_recovery(
            module,
            input=f"test_{i}",
            agent_id="test_module"
        )

    # Verify checkpoints created
    checkpoints = executor.list_checkpoints()
    assert len(checkpoints) >= 2  # At least 2 checkpoints (at 2 and 4)
```

#### 3.2 Checkpoint Loading
```python
def test_checkpoint_loading():
    """Test loading module from checkpoint."""
    executor = DurableExecutor(checkpoint_dir=Path("/tmp/test_checkpoints"))

    # Create and checkpoint module
    module = LogiLLMModule("text -> summary")
    result, snapshot = await executor.execute_with_recovery(
        module, text="Long text", agent_id="test_load"
    )

    # Save checkpoint
    snapshot.save(executor.checkpoint_dir / "test_load.json")

    # Load from checkpoint
    loaded_snapshot = AgentSnapshot.load(executor.checkpoint_dir / "test_load.json")
    restored_module = loaded_snapshot.restore_agent()

    assert restored_module.signature == module.signature
```

### 4. Auto-Recovery Tests

#### 4.1 Recovery After Failure
```python
def test_auto_recovery_after_failure():
    """Test automatic recovery from checkpoint after failure."""
    executor = DurableExecutor(
        checkpoint_dir=Path("/tmp/test_recovery"),
        auto_recover=True
    )

    module = LogiLLMModule("input -> output")

    # Execute successfully
    result1, snapshot1 = await executor.execute_with_recovery(
        module, input="test1", agent_id="recover_test"
    )

    # Simulate failure
    with pytest.raises(Exception):
        # Force an error
        module.model = "invalid:model"
        await executor.execute_with_recovery(
            module, input="test2", agent_id="recover_test"
        )

    # Verify checkpoint saved on error
    assert (executor.checkpoint_dir / "recover_test.json").exists()

    # Attempt recovery with valid module
    module.model = "openai:gpt-5-mini"
    result2, snapshot2 = await executor.execute_with_recovery(
        module, input="test3", agent_id="recover_test"
    )

    # Verify execution count continued
    assert snapshot2.execution_count > snapshot1.execution_count
```

#### 4.2 Recovery with State Preservation
```python
def test_recovery_preserves_state():
    """Test that recovery preserves optimization state."""
    executor = DurableExecutor(auto_recover=True)

    module = LogiLLMModule("text -> category", enable_optimization=True)

    # Execute and collect examples
    for i in range(3):
        await executor.execute_with_recovery(
            module, text=f"text_{i}", agent_id="state_test"
        )

    # Load from checkpoint
    snapshot = AgentSnapshot.load(executor.checkpoint_dir / "state_test.json")
    recovered = snapshot.restore_agent()

    # Verify optimization state preserved
    assert recovered.optimization_state.total_calls == 3
    assert len(recovered.optimization_state.collected_examples) == 3
```

### 5. Version Compatibility Tests

#### 5.1 Forward Compatibility
```python
def test_forward_compatibility():
    """Test loading old checkpoints in new versions."""
    # Create checkpoint with minimal fields
    old_checkpoint = {
        "agent_id": "old_module",
        "module_type": "LogiLLMModule",
        "signature": {"inputs": ["text"], "outputs": ["summary"]},
        "model": "openai:gpt-4",
        "version": "0.1.0"
    }

    checkpoint_path = Path("/tmp/old_checkpoint.json")
    checkpoint_path.write_text(json.dumps(old_checkpoint))

    # Attempt to load in current version
    snapshot = AgentSnapshot.load(checkpoint_path)
    module = snapshot.restore_agent()

    # Verify defaults applied for missing fields
    assert module.n == 1  # Default value
    assert module.max_retries == 1  # Default value
```

#### 5.2 Schema Evolution
```python
def test_schema_evolution():
    """Test handling of schema changes."""
    module = LogiLLMModule("input -> output")
    state = module.capture_state()

    # Simulate schema change by adding new field
    state_dict = state.model_dump()
    state_dict["new_field"] = "new_value"

    # Load with unknown field
    loaded_state = ModuleState.model_validate(state_dict)

    # Verify core fields preserved
    assert loaded_state.signature == state.signature
```

### 6. Concurrent Access Tests

#### 6.1 Concurrent Checkpointing
```python
async def test_concurrent_checkpointing():
    """Test thread-safe checkpoint operations."""
    executor = DurableExecutor(checkpoint_interval=1)

    module = LogiLLMModule("input -> output")

    # Execute concurrently
    tasks = []
    for i in range(10):
        task = executor.execute_with_recovery(
            module, input=f"concurrent_{i}", agent_id=f"concurrent_{i}"
        )
        tasks.append(task)

    results = await asyncio.gather(*tasks)

    # Verify all checkpoints created without corruption
    checkpoints = executor.list_checkpoints()
    assert len(checkpoints) == 10

    for checkpoint_id, _ in checkpoints:
        snapshot = AgentSnapshot.load(
            executor.checkpoint_dir / f"{checkpoint_id}.json"
        )
        assert snapshot.agent_id == checkpoint_id
```

### 7. Cleanup and Maintenance Tests

#### 7.1 Old Checkpoint Cleanup
```python
def test_cleanup_old_checkpoints():
    """Test removing old checkpoint versions."""
    executor = DurableExecutor()

    # Create multiple checkpoints
    module = LogiLLMModule("input -> output")
    for i in range(20):
        await executor.execute_with_recovery(
            module, input=f"test_{i}", agent_id=f"cleanup_{i}"
        )

    # Cleanup old checkpoints
    executor.cleanup_old_checkpoints(keep_last=5)

    # Verify only recent checkpoints remain
    remaining = executor.list_checkpoints()
    assert len(remaining) == 5
```

### 8. Integration Tests with Real Models

#### 8.1 Real Model Checkpoint Recovery
```python
@pytest.mark.integration
async def test_real_model_checkpoint_recovery():
    """Test checkpoint recovery with real model execution."""
    executor = DurableExecutor()

    # Test with each provider
    models = [
        "openai:gpt-5-mini",
        "anthropic:claude-sonnet-4-20250514",
        "google-gla:gemini-2.5-flash"
    ]

    for model in models:
        module = LogiLLMModule(
            signature="text: str -> summary: str",
            model=model,
            enable_optimization=True
        )

        # Execute and checkpoint
        result1, snapshot1 = await executor.execute_with_recovery(
            module,
            text="The quick brown fox jumps over the lazy dog.",
            agent_id=f"real_{model.split(':')[0]}"
        )

        # Recover from checkpoint
        recovered = snapshot1.restore_agent()

        # Execute with recovered module
        result2 = await recovered.acall(
            text="Another test sentence for verification."
        )

        # Verify both executions successful
        assert result1 is not None
        assert result2 is not None
        assert recovered.optimization_state.total_calls > 0
```

#### 8.2 Cross-Provider State Transfer
```python
@pytest.mark.integration
async def test_cross_provider_state_transfer():
    """Test transferring state between different providers."""
    # Create module with OpenAI
    module1 = LogiLLMModule(
        signature="question: str -> answer: str",
        model="openai:gpt-5-mini",
        enable_optimization=True
    )

    # Execute and collect examples
    await module1.acall(question="What is 2+2?")
    await module1.acall(question="What is the capital of France?")

    # Capture state
    state = module1.capture_state()

    # Create new module with Anthropic, preserving state
    module2 = LogiLLMModule.from_state(state)
    module2.model = "anthropic:claude-sonnet-4-20250514"

    # Verify state transferred
    assert module2.optimization_state.total_calls == 2
    assert len(module2.optimization_state.collected_examples) == 2

    # Execute with new provider
    result = await module2.acall(question="What is the speed of light?")
    assert result is not None
```

## Performance Benchmarks

### P1: Checkpoint Size
- Checkpoint files should be < 1MB for typical usage
- Large example collections should be paginated

### P2: Serialization Speed
- State capture should take < 10ms
- JSON serialization should take < 50ms

### P3: Recovery Time
- Module restoration should take < 100ms
- Checkpoint loading should take < 50ms

## Edge Cases

1. **Empty State**: Module with no executions
2. **Corrupted Checkpoint**: Invalid JSON or missing fields
3. **Disk Full**: Checkpoint write failure
4. **Permission Denied**: Cannot write to checkpoint directory
5. **Concurrent Modification**: Multiple processes updating same checkpoint
6. **Large State**: Module with thousands of collected examples
7. **Network Partitions**: Checkpoint in remote storage

## Security Considerations

1. **PII in Checkpoints**: Ensure sensitive data is masked
2. **File Permissions**: Checkpoints should have restricted access
3. **Injection Attacks**: Validate loaded checkpoint data
4. **Path Traversal**: Sanitize checkpoint file paths

## Test Execution Requirements

- All unit tests must pass without API keys
- Integration tests require valid API keys for all providers
- Performance tests should run in < 5 seconds each
- Cleanup after each test to prevent state pollution
- Use temporary directories for checkpoint storage