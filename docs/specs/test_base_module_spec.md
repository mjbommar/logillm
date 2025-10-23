# Test Specification: Base Module Pattern

## Objective
Ensure LogiLLMModule properly wraps pydantic-ai Agent with signature-driven I/O and provides the foundation for all LogiLLM modules.

## Background
- LogiLLMModule is the base class for all modules in LogiLLM v5
- It wraps pydantic-ai's Agent architecture
- Uses signatures to define I/O contracts
- Provides both sync and async execution
- Must work with real models (no mocking!)

## Test Requirements

### 1. Module Creation Tests

#### Test: Module Creation from Signature Class
```python
def test_module_creation_from_signature_class():
    """Test creating a module from a signature class."""
    # Given: A signature class defining I/O
    # When: Creating a LogiLLMModule with the signature
    # Then: Module should be created successfully
    # And: Agent should be initialized
    # And: Signature should be stored
```

#### Test: Module Creation from String Signature
```python
def test_module_creation_from_string_signature():
    """Test creating a module from a DSPy-style string."""
    # Given: A string signature like "question -> answer"
    # When: Creating a LogiLLMModule with the string
    # Then: Module should parse and create signature
    # And: Agent should be initialized
```

#### Test: Module with Custom Model
```python
def test_module_with_custom_model():
    """Test module creation with different models."""
    # Given: Various model strings (openai:gpt-4, anthropic:claude-3, etc.)
    # When: Creating modules with different models
    # Then: Each should use the correct provider
    # And: Model settings should be applied
```

#### Test: Module with Dependencies
```python
def test_module_with_dependencies():
    """Test module with dependency injection."""
    # Given: A deps_type class with database connection
    # When: Creating module with deps_type
    # Then: Dependencies should be available in tools
    # And: RunContext should provide deps
```

### 2. Synchronous Execution Tests

#### Test: Basic Sync Call
```python
def test_sync_call_basic():
    """Test synchronous execution of module."""
    # Given: A module with simple signature (text -> summary)
    # When: Calling module with __call__
    # Then: Should return result synchronously
    # And: Output should match signature
```

#### Test: Sync Call with Validation
```python
def test_sync_call_with_validation():
    """Test input/output validation in sync mode."""
    # Given: A signature with constraints
    # When: Calling with invalid inputs
    # Then: Should raise validation error
    # When: Valid inputs but invalid output from model
    # Then: Should handle gracefully
```

#### Test: Sync Call in Async Context
```python
def test_sync_call_in_async_context():
    """Test sync call when async loop exists."""
    # Given: An existing async event loop
    # When: Calling module synchronously
    # Then: Should handle properly without deadlock
    # And: Should return correct result
```

### 3. Asynchronous Execution Tests

#### Test: Basic Async Call
```python
async def test_async_call_basic():
    """Test asynchronous execution of module."""
    # Given: A module with signature
    # When: Calling with acall()
    # Then: Should return result asynchronously
    # And: Should be properly awaitable
```

#### Test: Async Call with Multiple Completions
```python
async def test_async_call_multiple_completions():
    """Test generating multiple completions."""
    # Given: A module configured for n=3 completions
    # When: Calling acall()
    # Then: Should return multiple results
    # And: Each should be valid
```

#### Test: Async Batch Processing
```python
async def test_async_batch_processing():
    """Test batch processing of multiple inputs."""
    # Given: Multiple input sets
    # When: Processing in batch
    # Then: Should handle efficiently
    # And: Results should map to inputs
```

### 4. Tool Integration Tests

#### Test: Tool Registration
```python
def test_tool_registration():
    """Test registering tools with module."""
    # Given: A module with tool registration override
    # When: Creating the module
    # Then: Tools should be registered with agent
    # And: Tools should be callable
```

#### Test: Tool Execution
```python
async def test_tool_execution():
    """Test tool execution during module call."""
    # Given: A module with registered tools
    # When: Agent needs to use tools
    # Then: Tools should execute correctly
    # And: Results should be used by agent
```

### 5. State Management Tests

#### Test: Parameter Tracking
```python
def test_parameter_tracking():
    """Test module parameter management."""
    # Given: A module with parameters
    # When: Accessing/updating parameters
    # Then: Changes should be tracked
    # And: Parameters should be accessible for optimization
```

#### Test: Metrics Collection
```python
def test_metrics_collection():
    """Test metrics tracking during execution."""
    # Given: A module executing requests
    # When: Calls complete
    # Then: Metrics should be updated
    # And: Should include tokens, latency, cost
```

### 6. Streaming Tests

#### Test: Stream Creation
```python
def test_stream_creation():
    """Test creating streaming context."""
    # Given: A module with streaming support
    # When: Calling stream()
    # Then: Should return StreamingContext
    # And: Context should be iterable
```

#### Test: Stream Processing
```python
async def test_stream_processing():
    """Test processing streaming responses."""
    # Given: A streaming context
    # When: Iterating over stream
    # Then: Should yield partial results
    # And: Should validate progressively
```

### 7. Error Handling Tests

#### Test: Invalid Signature
```python
def test_invalid_signature():
    """Test handling invalid signatures."""
    # Given: An invalid signature
    # When: Creating module
    # Then: Should raise appropriate error
    # And: Error should be informative
```

#### Test: Model Errors
```python
async def test_model_errors():
    """Test handling model/provider errors."""
    # Given: A module with real model
    # When: Model returns error
    # Then: Should handle gracefully
    # And: Should attempt retry if configured
```

#### Test: Validation Errors
```python
async def test_validation_errors():
    """Test handling validation failures."""
    # Given: A module with strict output schema
    # When: Model returns invalid output
    # Then: Should attempt correction
    # And: Should fail gracefully if unable
```

### 8. Integration Tests with Real Models

#### Test: OpenAI Integration
```python
async def test_openai_integration():
    """Test with real OpenAI models."""
    # Given: Module with openai:gpt-5-mini
    # When: Making real API call
    # Then: Should work correctly
    # And: Response should be valid
```

#### Test: Anthropic Integration
```python
async def test_anthropic_integration():
    """Test with real Anthropic models."""
    # Given: Module with anthropic:claude-sonnet-4-20250514
    # When: Making real API call
    # Then: Should work correctly
    # And: Response should be valid
```

#### Test: Google Integration
```python
async def test_google_integration():
    """Test with real Google models."""
    # Given: Module with google-genai:gemini-2.5-flash
    # When: Making real API call
    # Then: Should work correctly
    # And: Response should be valid
```

### 9. Performance Tests

#### Test: Module Creation Performance
```python
def test_module_creation_performance():
    """Test module creation is fast."""
    # Given: Signature and model
    # When: Creating many modules
    # Then: Creation should be < 10ms per module
```

#### Test: Execution Overhead
```python
async def test_execution_overhead():
    """Test module adds minimal overhead."""
    # Given: Direct agent call vs module call
    # When: Comparing execution times
    # Then: Module overhead should be < 5%
```

## Acceptance Criteria

1. Module can be created from both signature classes and strings
2. Sync and async execution both work correctly
3. Tools can be registered and executed
4. State (parameters, metrics) is properly tracked
5. Streaming works with progressive validation
6. Error handling is robust
7. Integration with real models (OpenAI, Anthropic, Google) works
8. Performance overhead is minimal
9. All tests pass without mocking models

## Test Data Requirements

- Sample signatures for various use cases
- Valid and invalid input data
- Tool definitions for testing
- Real API keys for model providers (from environment)

## Performance Benchmarks

- Module creation: < 10ms
- Execution overhead: < 5% vs direct agent
- Stream startup: < 100ms
- Validation: < 1ms per call

## Critical Testing Notes

**IMPORTANT**: Given the previous mistakes with providers/adapters:
1. **NEVER mock model responses** - use real API calls
2. **Test with ALL three providers** (OpenAI, Anthropic, Google)
3. **Verify actual response structure** from each provider
4. **Test error cases with real errors** from providers
5. **Use the test models specified in TODO.md**:
   - anthropic: `claude-sonnet-4-20250514`
   - openai: `gpt-5-mini`
   - google-genai: `gemini-2.5-flash`