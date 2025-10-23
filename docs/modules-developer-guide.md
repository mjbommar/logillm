# LogiLLM v5 Module System - Developer Guide

## Overview

The LogiLLM v5 module system provides a comprehensive framework for building LLM-powered applications with structured inputs and outputs. Built on top of pydantic-ai, it adds powerful features like optimization hooks, resilience patterns, observability, and state management.

## Core Architecture

### Module Hierarchy

```
LogiLLMModule (Base)
├── Predict         # Simple prediction
├── ChainOfThought  # Step-by-step reasoning
├── ReAct           # Reasoning + Actions
├── Retry           # Automatic retry on failure
├── Refine          # Iterative refinement
└── Program         # Programmatic execution
```

### Key Components

1. **Signature System**: Type-safe I/O specification
2. **Agent Integration**: pydantic-ai agent wrapping
3. **Tool System**: Function registration and execution
4. **Optimization**: Hooks and parameter management
5. **Resilience**: Error handling and recovery
6. **Observability**: Metrics, events, and tracing
7. **State Management**: Checkpointing and restoration

## Creating Custom Modules

### Basic Module

```python
from logillm.core.modules import LogiLLMModule

class MyModule(LogiLLMModule):
    """Custom module for specific task."""

    def __init__(self, model: str = "openai:gpt-5-mini"):
        super().__init__(
            signature="input: str -> output: str",
            model=model,
            enable_optimization=True,
            enable_resilience=True,
            enable_observability=True
        )

        # Set custom parameters
        self.set_parameter("temperature", 0.7)
        self.set_parameter("instruction", "Be concise and accurate")
```

### Adding Tools

```python
class ToolModule(LogiLLMModule):
    def __init__(self):
        super().__init__(signature="query: str -> result: str")

        # Register synchronous tool
        @self.tool
        def calculate(expression: str) -> float:
            """Calculate mathematical expression."""
            return eval(expression)

        # Register async tool
        @self.tool
        async def fetch_data(url: str) -> dict:
            """Fetch data from URL."""
            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                return response.json()
```

### Using Hooks

```python
class OptimizedModule(LogiLLMModule):
    def __init__(self):
        super().__init__(
            signature="text: str -> analysis: str",
            enable_optimization=True
        )

        # Pre-execution hook
        def preprocess(inputs: dict) -> dict:
            # Clean and normalize inputs
            inputs["text"] = inputs["text"].strip().lower()
            return inputs

        # Post-execution hook
        def postprocess(output: Any, metrics: dict) -> None:
            # Log or modify output
            print(f"Tokens used: {metrics.get('tokens', 0)}")

        self.register_pre_hook(preprocess)
        self.register_post_hook(postprocess)
```

## Execution Modes

### Single Execution

```python
module = LogiLLMModule(signature="text -> summary")
result = await module.acall(text="Long text...")
```

### Multi-Completion (n > 1)

```python
module.n = 3  # Get 3 completions
results = await module.acall(text="Generate ideas")
# Returns list of 3 results
```

### Batch Processing

```python
batch_inputs = [
    {"text": "First document"},
    {"text": "Second document"},
    {"text": "Third document"}
]
results = await module.batch_process(batch_inputs)
```

### Parallel Processing

```python
# Process with concurrency control
results = await module.parallel_process(
    batch_inputs,
    max_concurrency=5  # Max 5 concurrent calls
)
```

### Streaming

```python
async for chunk in module.stream(text="Generate story"):
    print(chunk, end="")
```

## Resilience Features

### Automatic Retry

```python
from logillm.core.modules import Retry, ResilienceConfig

module = Retry(
    signature="input -> output",
    resilience_config=ResilienceConfig(
        max_retries=3,
        retry_base_delay=1.0,
        retry_strategy="exponential"
    )
)
```

### Circuit Breaker

```python
config = ResilienceConfig(
    circuit_breaker_enabled=True,
    circuit_breaker_threshold=5,  # Trip after 5 failures
    circuit_breaker_reset_timeout=60  # Reset after 60 seconds
)

module = LogiLLMModule(
    signature="text -> result",
    enable_resilience=True,
    resilience_config=config
)
```

## Observability

### Metrics Collection

```python
module = LogiLLMModule(
    signature="text -> summary",
    enable_observability=True
)

result = await module.acall(text="...")

# Get metrics
metrics = module.get_observability_metrics()
print(f"Tokens: {metrics['total_tokens']}")
print(f"Cost: ${metrics['total_cost']:.4f}")
print(f"Latency: {metrics['last_latency']:.2f}s")
```

### Event Handling

```python
def handle_event(event):
    if event.type == EventType.MODULE_START:
        print(f"Starting: {event.data}")
    elif event.type == EventType.MODULE_ERROR:
        print(f"Error: {event.data}")

config = ObservabilityConfig(event_handler=handle_event)
module = LogiLLMModule(
    signature="text -> output",
    observability_config=config
)
```

### Tracing

```python
config = ObservabilityConfig(
    enable_tracing=True,
    trace_sample_rate=1.0  # Trace all calls
)

module = LogiLLMModule(
    signature="text -> output",
    observability_config=config
)

await module.acall(text="...")
trace = module.get_last_trace()
print(f"Trace ID: {trace.trace_id}")
print(f"Spans: {len(trace.spans)}")
```

## State Management

### Capture State

```python
# After using module
state = module.capture_state()

# Save to file
import json
with open("module_state.json", "w") as f:
    json.dump(state.model_dump(), f)
```

### Restore State

```python
# Load from file
with open("module_state.json", "r") as f:
    state_data = json.load(f)

from logillm.core.modules.state import ModuleState
state = ModuleState(**state_data)

# Create module from state
module = LogiLLMModule.from_state(state)
```

## Advanced Patterns

### Module Composition

```python
class CompositeModule:
    def __init__(self):
        self.analyzer = LogiLLMModule(
            signature="text -> sentiment: str, entities: list[str]"
        )
        self.summarizer = LogiLLMModule(
            signature="text -> summary: str"
        )

    async def process(self, text: str):
        # Run in parallel
        analysis_task = self.analyzer.acall(text=text)
        summary_task = self.summarizer.acall(text=text)

        analysis, summary = await asyncio.gather(
            analysis_task, summary_task
        )

        return {
            "analysis": analysis,
            "summary": summary
        }
```

### Custom Module Types

```python
from logillm.core.modules.base import LogiLLMModule

class IterativeModule(LogiLLMModule):
    """Module that iterates until condition is met."""

    async def acall(self, **inputs):
        max_iterations = self.get_parameter("max_iterations", 5)

        for i in range(max_iterations):
            result = await super().acall(**inputs)

            # Check termination condition
            if self.is_complete(result):
                return result

            # Use result as next input
            inputs = self.prepare_next_input(result)

        return result

    def is_complete(self, result):
        # Custom logic
        return hasattr(result, "confidence") and result.confidence > 0.9
```

### Performance Optimization

```python
class CachedModule(LogiLLMModule):
    def __init__(self):
        super().__init__(signature="query -> response")
        self.cache = {}

    async def acall(self, **inputs):
        # Generate cache key
        key = self._cache_key(inputs)

        # Check cache
        if key in self.cache:
            return self.cache[key]

        # Call LLM
        result = await super().acall(**inputs)

        # Cache result
        self.cache[key] = result
        return result

    def _cache_key(self, inputs):
        import hashlib
        import json
        data = json.dumps(inputs, sort_keys=True)
        return hashlib.md5(data.encode()).hexdigest()
```

## Testing Modules

### Unit Testing

```python
import pytest
from your_module import CustomModule

@pytest.mark.asyncio
async def test_custom_module():
    module = CustomModule()

    # Test basic functionality
    result = await module.acall(input="test")
    assert result is not None

    # Test tools if present
    if module.tools:
        # Tool execution is handled internally
        result = await module.acall(input="use tool")
        assert result is not None
```

### Integration Testing

```python
@pytest.mark.integration
@pytest.mark.asyncio
async def test_with_real_provider():
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("API key not set")

    module = CustomModule(model="openai:gpt-5-mini")
    result = await module.acall(input="real test")

    # Check metrics
    metrics = module.get_observability_metrics()
    assert metrics["total_tokens"] > 0
    assert metrics["total_cost"] > 0
```

## Best Practices

1. **Always Enable Observability in Production**
   - Track costs and performance
   - Monitor error rates
   - Set up alerts for anomalies

2. **Use Appropriate Module Types**
   - Predict for simple tasks
   - ChainOfThought for complex reasoning
   - ReAct when tools are needed
   - Retry for unreliable operations

3. **Configure Resilience**
   - Set reasonable retry limits
   - Use circuit breakers for external services
   - Handle errors gracefully

4. **Optimize Performance**
   - Use batch/parallel processing for multiple inputs
   - Enable caching where appropriate
   - Monitor token usage and costs

5. **Test Thoroughly**
   - Unit test module logic
   - Integration test with real providers
   - Performance test for overhead
   - Memory test for leaks

## Troubleshooting

### Common Issues

1. **High Latency**
   - Check network connectivity
   - Reduce max_tokens if appropriate
   - Use streaming for long outputs

2. **Token/Cost Overruns**
   - Monitor with observability
   - Set max_tokens limits
   - Use temperature=0 for deterministic outputs

3. **Tool Execution Failures**
   - Ensure tools handle errors gracefully
   - Add timeout to async tools
   - Log tool inputs/outputs for debugging

4. **State Restoration Issues**
   - Check state compatibility
   - Version your state format
   - Handle missing fields gracefully

## API Reference

See the full API documentation for detailed class and method references:
- `logillm.core.modules.base.LogiLLMModule`
- `logillm.core.modules.types` (module type classes)
- `logillm.core.modules.optimization.OptimizationState`
- `logillm.core.modules.resilience.ResilienceManager`
- `logillm.core.modules.observability.ObservabilityManager`
- `logillm.core.modules.state.ModuleState`