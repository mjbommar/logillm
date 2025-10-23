---
id: implementation-patterns
name: Implementation Patterns from LogiLLM v5
priority: 85
active: false
---

# Implementation Patterns from LogiLLM v5

Critical patterns and pitfalls discovered during Phase 01 implementation.

## Singleton Pattern Requirements

### ALWAYS Include Reset Method
Every singleton MUST include a reset method for testing:
```python
@classmethod
def _reset_instance(cls) -> None:
    """Reset singleton instance (for testing only)."""
    with cls._lock:
        cls._instance = None
```

### Test Fixture for Auto-Reset
In `tests/conftest.py`:
```python
@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset singleton instances between tests."""
    yield
    from logillm.config.manager import ConfigurationManager
    ConfigurationManager._reset_instance()
```

## Thread-Safe Patterns

### Reader-Writer Locks
For read-heavy shared state:
```python
class ReaderWriterLock:
    """Multiple readers, exclusive writers."""
    # Allows concurrent reads, serialized writes
```

## Pydantic v2 Gotchas

### DateTime Serialization
```python
# ✅ CORRECT for JSON serialization
config_dict = model.model_dump(mode="json")

# ❌ WRONG - datetime not JSON serializable
config_dict = model.model_dump()
```

## Testing Requirements

### Thread Safety Testing
```python
def test_thread_safe_singleton():
    with ThreadPoolExecutor(max_workers=10) as executor:
        instances = [executor.submit(Component) for _ in range(100)]
        results = [f.result() for f in instances]
    assert all(r is results[0] for r in results)
```

## Common Pitfalls

1. **No singleton reset** → Random test failures
2. **Wrong model_dump mode** → Serialization errors
3. **No reader-writer locks** → Poor concurrent performance
4. **Unbounded history** → Memory leaks
5. **Missing thread-local cleanup** → Context leaks