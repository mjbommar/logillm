# LogiLLM v5 Core Execution Patterns Design

## Executive Summary

This document defines the requirements and design for LogiLLM v5's core execution patterns. Building on pydantic-ai's graph-based execution infrastructure, we create a comprehensive system that supports synchronous and asynchronous execution, parallel processing, streaming with validation, and advanced reasoning patterns (Chain of Thought, Program of Thought). The design preserves LogiLLM v4's excellent sync-first API philosophy while leveraging pydantic-ai's production-ready foundation.

## Requirements

### Functional Requirements

#### FR-1: Core Execution API
- **FR-1.1**: Provide sync-first API with explicit async (`__call__()` sync, `acall()` async)
- **FR-1.2**: Support single predictions and batch processing
- **FR-1.3**: Enable streaming with progressive validation
- **FR-1.4**: Integrate with all signature types (string, class-based, instances)
- **FR-1.5**: Support all adapter formats (Native, JSON, XML, Markdown, Chat)

#### FR-2: Parallel and Batch Processing
- **FR-2.1**: Execute multiple predictions concurrently with bounded concurrency
- **FR-2.2**: Support majority voting and aggregation strategies
- **FR-2.3**: Enable batch processing with configurable batch sizes
- **FR-2.4**: Provide parallel execution for arbitrary module-input pairs
- **FR-2.5**: Handle partial failures gracefully with error collection

#### FR-3: Streaming Architecture
- **FR-3.1**: Support raw token streaming from providers
- **FR-3.2**: Enable progressive parsing with partial validation
- **FR-3.3**: Implement buffer management and overflow protection
- **FR-3.4**: Track streaming performance metrics
- **FR-3.5**: Recover from incomplete streams gracefully

#### FR-4: Advanced Reasoning Patterns
- **FR-4.1**: Implement Chain of Thought with automatic reasoning fields
- **FR-4.2**: Support Program of Thought with two-stage planning
- **FR-4.3**: Enable program composition for complex workflows
- **FR-4.4**: Support guided reasoning with plan execution
- **FR-4.5**: Preserve reasoning traces in metadata

#### FR-5: Retry and Error Handling
- **FR-5.1**: Implement multi-level retry (provider, output, validation)
- **FR-5.2**: Support provider-specific retry configurations
- **FR-5.3**: Handle rate limits with exponential backoff
- **FR-5.4**: Enable configurable retry strategies and conditions
- **FR-5.5**: Track retry history and statistics

#### FR-6: Aggregation Strategies
- **FR-6.1**: Implement majority voting with normalization
- **FR-6.2**: Support weighted aggregation based on confidence
- **FR-6.3**: Enable custom aggregation functions
- **FR-6.4**: Handle tie-breaking deterministically
- **FR-6.5**: Support field-specific aggregation

#### FR-7: Serialization and Persistence
- **FR-7.1**: Serialize complete execution configurations
- **FR-7.2**: Support version-safe deserialization
- **FR-7.3**: Enable secret-free persistence (no API keys)
- **FR-7.4**: Support tool and provider references
- **FR-7.5**: Enable hot-reload of configurations

### Non-Functional Requirements

#### NFR-1: Performance
- **NFR-1.1**: Minimal overhead for sync wrapper (<1ms)
- **NFR-1.2**: Efficient concurrent execution with semaphore control
- **NFR-1.3**: Streaming latency <100ms for first token
- **NFR-1.4**: Support 100+ concurrent predictions

#### NFR-2: Developer Experience
- **NFR-2.1**: Simple cases are simple (sync by default)
- **NFR-2.2**: Progressive disclosure of advanced features
- **NFR-2.3**: Type-safe throughout with generics
- **NFR-2.4**: Clear error messages with context

#### NFR-3: Reliability
- **NFR-3.1**: Graceful degradation on failures
- **NFR-3.2**: Automatic recovery from transient errors
- **NFR-3.3**: Comprehensive error context preservation
- **NFR-3.4**: Deterministic behavior where possible

#### NFR-4: Observability
- **NFR-4.1**: Full execution tracing with OpenTelemetry
- **NFR-4.2**: Detailed performance metrics
- **NFR-4.3**: Usage tracking and cost attribution
- **NFR-4.4**: Debug mode with request/response capture

#### NFR-5: Extensibility
- **NFR-5.1**: Plugin points for custom execution strategies
- **NFR-5.2**: Hook system for optimization integration
- **NFR-5.3**: Support custom aggregation strategies
- **NFR-5.4**: Enable middleware patterns

## Design

### Architecture Overview

```mermaid
graph TB
    subgraph "User API Layer"
        P[Predict]
        CT[ChainOfThought]
        PT[ProgramOfThought]
        PRG[Program]
    end

    subgraph "Execution Core (pydantic-ai)"
        AG[Agent Graph]
        UPN[UserPromptNode]
        MRN[ModelRequestNode]
        CTN[CallToolsNode]
        RC[RunContext]
    end

    subgraph "Parallel Processing"
        PAR[Parallel Executor]
        MAJ[Majority Voting]
        AGG[Aggregation]
    end

    subgraph "Streaming"
        SH[StreamingHandler]
        PV[Progressive Validator]
        BM[Buffer Manager]
    end

    subgraph "Infrastructure"
        RT[Retry Handler]
        SR[Serializer]
        CB[Callbacks]
    end

    P --> AG
    CT --> P
    PT --> P
    PRG --> P

    AG --> UPN
    UPN --> MRN
    MRN --> CTN
    CTN --> RC

    P --> PAR
    PAR --> MAJ
    MAJ --> AGG

    AG --> SH
    SH --> PV
    PV --> BM

    AG --> RT
    P --> SR
    AG --> CB
```

### Core Components

#### 1. Predict Module

```python
from typing import Any, Generic, TypeVar, overload
from pydantic_ai import Agent
from logillm.core.signatures import Signature
from logillm.core.adapters import AdapterFormat, BaseAdapter

OutputT = TypeVar('OutputT')
DepsT = TypeVar('DepsT')

class Predict(Generic[DepsT, OutputT]):
    """Core prediction module with sync-first API."""

    def __init__(
        self,
        signature: str | type[Signature] | Signature,
        *,
        provider: str | None = None,
        adapter_format: AdapterFormat = AdapterFormat.NATIVE,
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        max_retries: int = 3,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **generation_params,
    ):
        # Create pydantic-ai agent
        self.agent = self._create_agent(
            signature, provider, adapter_format, system_prompt, tools
        )
        self.generation_params = generation_params
        self.max_retries = max_retries

    def __call__(self, **inputs: Any) -> Prediction:
        """Sync execution (default)."""
        # Run in sync mode using pydantic-ai's run_sync
        result = self.agent.run_sync(
            user_prompt=self._format_inputs(inputs),
            deps=self._get_deps(),
        )
        return self._to_prediction(result)

    async def acall(self, **inputs: Any) -> Prediction:
        """Async execution (explicit)."""
        result = await self.agent.run(
            user_prompt=self._format_inputs(inputs),
            deps=self._get_deps(),
        )
        return self._to_prediction(result)

    async def batch(
        self,
        items: list[dict[str, Any]],
        *,
        concurrency: int = 5,
        return_failures: bool = False,
    ) -> list[Prediction]:
        """Batch processing with bounded concurrency."""
        executor = ParallelExecutor(concurrency=concurrency)
        return await executor.batch_predict(
            self, items, return_failures=return_failures
        )

    async def stream(
        self,
        **inputs: Any,
    ) -> AsyncIterator[StreamedPrediction]:
        """Streaming execution with progressive validation."""
        handler = StreamingHandler(self.signature, self.adapter)
        async for chunk in self.agent.run_stream(
            user_prompt=self._format_inputs(inputs),
            deps=self._get_deps(),
        ):
            yield await handler.process_chunk(chunk)
```

#### 2. Parallel Execution

```python
from asyncio import Semaphore, gather
from typing import Callable, Any

class ParallelExecutor:
    """Manages parallel execution with concurrency control."""

    def __init__(self, concurrency: int = 5):
        self.semaphore = Semaphore(concurrency)

    async def batch_predict(
        self,
        predict: Predict,
        items: list[dict[str, Any]],
        return_failures: bool = False,
    ) -> list[Prediction]:
        """Execute predictions in parallel with bounded concurrency."""

        async def bounded_predict(item: dict[str, Any]) -> Prediction:
            async with self.semaphore:
                try:
                    return await predict.acall(**item)
                except Exception as e:
                    if return_failures:
                        return Prediction.failure(error=e, inputs=item)
                    raise

        results = await gather(
            *[bounded_predict(item) for item in items],
            return_exceptions=return_failures,
        )
        return results

    async def majority_of_n(
        self,
        predict: Predict | Callable,
        n: int = 3,
        **inputs: Any,
    ) -> Prediction:
        """Run N predictions and return majority result."""
        # Execute N predictions in parallel
        tasks = [self._execute_one(predict, **inputs) for _ in range(n)]
        predictions = await gather(*tasks, return_exceptions=True)

        # Filter successful predictions
        successful = [p for p in predictions if isinstance(p, Prediction) and p.success]

        if not successful:
            # All failed, return first failure
            return predictions[0] if predictions else Prediction.failure()

        # Aggregate using majority voting
        return MajorityAggregator().aggregate(successful)

    async def parallel_execute(
        self,
        tasks: list[tuple[Callable, dict[str, Any]]],
    ) -> list[Any]:
        """Execute arbitrary callables in parallel."""
        async def execute_task(func: Callable, kwargs: dict) -> Any:
            async with self.semaphore:
                if asyncio.iscoroutinefunction(func):
                    return await func(**kwargs)
                else:
                    return func(**kwargs)

        results = await gather(
            *[execute_task(func, kwargs) for func, kwargs in tasks],
            return_exceptions=True,
        )
        return results
```

#### 3. Streaming Handler

```python
from typing import AsyncIterator, Any
import json

class StreamingHandler:
    """Manages streaming with progressive validation."""

    def __init__(
        self,
        signature: Signature,
        adapter: BaseAdapter,
        buffer_size: int = 10000,
        validation_interval: int = 5,
    ):
        self.signature = signature
        self.adapter = adapter
        self.buffer_size = buffer_size
        self.validation_interval = validation_interval
        self.buffer = []
        self.chunk_count = 0
        self.metrics = StreamingMetrics()

    async def stream_prediction(
        self,
        stream: AsyncIterator[Any],
    ) -> AsyncIterator[StreamedPrediction]:
        """Process streaming response with validation."""

        async for chunk in stream:
            self.chunk_count += 1
            self.buffer.append(chunk)

            # Validate periodically
            if self.chunk_count % self.validation_interval == 0:
                try:
                    partial = await self._validate_partial()
                    yield StreamedPrediction(
                        partial=partial,
                        complete=False,
                        chunk_count=self.chunk_count,
                    )
                except ValidationError:
                    # Continue buffering if validation fails
                    pass

            # Check buffer overflow
            if len(self.buffer) > self.buffer_size:
                self._cleanup_buffer()

        # Final validation
        final = await self._validate_complete()
        yield StreamedPrediction(
            partial=final,
            complete=True,
            chunk_count=self.chunk_count,
            metrics=self.metrics.finalize(),
        )

    async def _validate_partial(self) -> Any:
        """Validate partial buffer content."""
        content = ''.join(self.buffer)

        # Try progressive parsing
        if hasattr(self.adapter, 'parse_partial'):
            return await self.adapter.parse_partial(content)

        # Fallback to JSON recovery
        if self.adapter.format == AdapterFormat.JSON:
            return self._recover_partial_json(content)

        return content

    def _recover_partial_json(self, content: str) -> dict:
        """Attempt to parse incomplete JSON."""
        # Try adding closing brackets
        attempts = [
            content,
            content + '}',
            content + ']}',
            content + '"}',
        ]

        for attempt in attempts:
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue

        raise ValidationError("Cannot parse partial JSON")
```

#### 4. Chain of Thought

```python
class ChainOfThought(Predict):
    """Adds step-by-step reasoning to predictions."""

    def __init__(
        self,
        signature: str | type[Signature] | Signature,
        *,
        reasoning_field: str = "reasoning",
        instruction: str | None = None,
        **kwargs,
    ):
        # Augment signature with reasoning field
        augmented_sig = self._add_reasoning_field(signature, reasoning_field)

        # Default instruction for reasoning
        default_instruction = "Think step by step. Provide detailed reasoning before the answer."

        super().__init__(
            augmented_sig,
            system_prompt=instruction or default_instruction,
            **kwargs,
        )
        self.reasoning_field = reasoning_field

    def _add_reasoning_field(
        self,
        signature: Any,
        field_name: str,
    ) -> Signature:
        """Add reasoning field to signature."""
        sig_obj = self._ensure_signature(signature)

        # Add reasoning as output field
        sig_obj.output_fields[field_name] = Field(
            type=str,
            description="Step-by-step reasoning process",
        )

        # Increase max_tokens for reasoning
        if 'max_tokens' in self.generation_params:
            self.generation_params['max_tokens'] *= 2

        return sig_obj
```

#### 5. Program of Thought

```python
class ProgramOfThought(Predict):
    """Two-stage reasoning: planning then execution."""

    def __init__(
        self,
        signature: str | type[Signature] | Signature,
        **kwargs,
    ):
        self.signature = self._ensure_signature(signature)

        # Stage 1: Create planner
        plan_sig = self._create_planning_signature()
        self.planner = Predict(plan_sig, **kwargs)

        # Stage 2: Create guided executor
        guided_sig = self._create_guided_signature()
        self.executor = ChainOfThought(guided_sig, **kwargs)

    async def acall(self, **inputs: Any) -> Prediction:
        """Execute two-stage reasoning."""
        # Generate plan
        plan_result = await self.planner.acall(**inputs)
        if not plan_result.success:
            return plan_result

        plan_steps = plan_result.get_output('plan_steps', [])

        # Execute with plan guidance
        guided_inputs = {**inputs, 'plan_steps': plan_steps}
        final_result = await self.executor.acall(**guided_inputs)

        # Preserve plan in metadata
        final_result.metadata['plan_steps'] = plan_steps
        final_result.metadata['planning_time'] = plan_result.metadata.get('duration')

        return final_result

    def _create_planning_signature(self) -> Signature:
        """Create signature for planning stage."""
        # Take input fields, output plan_steps
        plan_sig = Signature()
        plan_sig.input_fields = self.signature.input_fields.copy()
        plan_sig.output_fields = {
            'plan_steps': Field(
                type=list[str],
                description="Step-by-step plan to solve the problem",
            )
        }
        return plan_sig
```

#### 6. Aggregation Strategies

```python
from collections import Counter
from typing import Any, Callable

class MajorityAggregator:
    """Implements majority voting with normalization."""

    def __init__(
        self,
        normalize: Callable[[str], str] | None = None,
        field: str | None = None,
    ):
        self.normalize = normalize or self._default_normalize
        self.field = field

    def aggregate(self, predictions: list[Prediction]) -> Prediction:
        """Aggregate predictions using majority voting."""
        if not predictions:
            return Prediction.failure(error="No predictions to aggregate")

        # Extract values to aggregate
        values = []
        for pred in predictions:
            if self.field:
                value = pred.get_output(self.field)
            else:
                # Use last output field by default
                value = pred.get_last_output()

            if value is not None:
                values.append(value)

        if not values:
            return predictions[0]  # Return first if no values

        # Normalize and count
        normalized_map = {}
        counter = Counter()

        for value in values:
            try:
                normalized = self.normalize(str(value))
                normalized_map[normalized] = value  # Keep original
                counter[normalized] += 1
            except Exception:
                # Fallback to raw value
                counter[str(value)] += 1
                normalized_map[str(value)] = value

        # Get majority
        majority_normalized, count = counter.most_common(1)[0]
        majority_value = normalized_map.get(majority_normalized, majority_normalized)

        # Create aggregated prediction
        result = predictions[0].copy()
        if self.field:
            result.outputs[self.field] = majority_value
        else:
            result.set_last_output(majority_value)

        result.metadata['aggregation'] = {
            'method': 'majority',
            'votes': dict(counter),
            'winner_count': count,
            'total_predictions': len(predictions),
        }

        return result

    def _default_normalize(self, text: str) -> str:
        """Default text normalization."""
        import unicodedata
        # NFD normalization
        text = unicodedata.normalize('NFD', text)
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = ''.join(c for c in text if c.isalnum() or c.isspace())
        # Normalize whitespace
        text = ' '.join(text.split())
        return text
```

#### 7. Retry Configuration

```python
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True

    # Provider-specific settings
    rate_limit_multiplier: float = 2.0
    retryable_status_codes: list[int] = None
    retryable_exceptions: list[type[Exception]] = None

    def __post_init__(self):
        if self.retryable_status_codes is None:
            self.retryable_status_codes = [429, 500, 502, 503, 504]
        if self.retryable_exceptions is None:
            from logillm.exceptions import RateLimitError, ModelHTTPError
            self.retryable_exceptions = [RateLimitError, ModelHTTPError]

    def get_retry_decorator(self):
        """Get tenacity retry decorator."""
        return retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(
                multiplier=self.base_delay,
                max=self.max_delay,
                exp_base=self.exponential_base,
            ),
            reraise=True,
        )

# Provider-specific configurations
PROVIDER_RETRY_CONFIGS = {
    'openai': RetryConfig(max_retries=3, max_delay=60.0),
    'anthropic': RetryConfig(base_delay=2.0, max_delay=120.0, rate_limit_multiplier=3.0),
    'google': RetryConfig(max_retries=4, base_delay=1.5),
    'mock': RetryConfig(max_retries=1, base_delay=0.1),
}
```

#### 8. Serialization

```python
from typing import Any, Optional, Literal
from datetime import datetime, UTC
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
import json
import uuid

class ExecutionTrace(BaseModel):
    """Serializable execution trace for debugging, replay, and analysis.

    Note: May contain sensitive data in inputs/outputs. Users must
    explicitly choose what to exclude when saving.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
        }
    )

    # Trace identity
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    correlation_id: Optional[str] = None
    parent_trace_id: Optional[str] = None

    # Execution details
    program_type: str  # e.g., "Predict", "ChainOfThought", "ReAct"
    signature_data: dict[str, Any]
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: Optional[datetime] = None
    status: Literal["pending", "running", "completed", "failed"] = "pending"

    # Provider and configuration
    provider_config: dict[str, Any] = Field(default_factory=dict)
    adapter_type: Optional[str] = None
    system_prompt: Optional[str] = None
    generation_params: dict[str, Any] = Field(default_factory=dict)

    # Inputs and outputs
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: Optional[dict[str, Any]] = None
    error: Optional[str] = None

    # Performance metrics
    latency_ms: Optional[float] = None
    tokens_used: int = 0
    cost: float = 0.0

    # Steps for complex executions
    steps: list[dict[str, Any]] = Field(default_factory=list)

    # Tools used
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)

    # Retry information
    retry_count: int = 0
    retry_config: Optional[dict[str, Any]] = None

    def save(self, path: Path, exclude_fields: Optional[set[str]] = None):
        """Save trace to file.

        Args:
            path: File path to save to
            exclude_fields: Optional set of field names to exclude
                          (e.g., {"inputs", "outputs"} for sensitive data)
        """
        data = self.model_dump(
            mode="json",
            exclude=exclude_fields or set()
        )
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ExecutionTrace":
        """Load trace from file."""
        return cls.model_validate_json(path.read_text())

    def to_jsonl(self) -> str:
        """Export as JSONL for streaming/append."""
        return json.dumps(self.model_dump(mode="json"))

    def add_step(
        self,
        step_type: str,
        data: dict[str, Any],
        timestamp: Optional[datetime] = None
    ):
        """Add a step to the trace."""
        self.steps.append({
            "timestamp": (timestamp or datetime.now(UTC)).isoformat(),
            "type": step_type,
            "data": data
        })

    def complete(self, outputs: dict[str, Any] = None, error: str = None):
        """Mark trace as completed."""
        self.completed_at = datetime.now(UTC)
        self.latency_ms = (
            self.completed_at - self.started_at
        ).total_seconds() * 1000

        if error:
            self.status = "failed"
            self.error = error
        else:
            self.status = "completed"
            self.outputs = outputs

class PersistedProgram(BaseModel):
    """Serializable program configuration."""

    model_config = ConfigDict(
        validate_assignment=True
    )

    version: str = "1.0.0"
    program_type: str = "Predict"
    signature: dict[str, Any]
    provider: Optional[dict[str, str]] = None
    adapter: Optional[dict[str, Any]] = None
    system_prompt: Optional[str] = None
    tools: Optional[list[dict[str, Any]]] = None
    generation_params: dict[str, Any] = Field(default_factory=dict)
    retry_config: Optional[dict[str, Any]] = None

    @classmethod
    def from_predict(cls, predict: Predict) -> 'PersistedProgram':
        """Create from Predict instance."""
        return cls(
            program_type=predict.__class__.__name__,
            signature=predict.signature.to_dict(),
            provider=predict._get_provider_spec(),
            adapter=predict._get_adapter_spec(),
            system_prompt=predict.system_prompt,
            tools=predict._get_tool_specs(),
            generation_params=predict.generation_params,
            retry_config=asdict(predict.retry_config),
        )

    def to_predict(self) -> Predict:
        """Reconstruct Predict instance."""
        from logillm.core.signatures import Signature

        # Reconstruct signature
        sig = Signature.from_dict(self.signature)

        # Create Predict with saved config
        predict = Predict(
            signature=sig,
            provider=self.provider.get('name') if self.provider else None,
            system_prompt=self.system_prompt,
            **self.generation_params or {},
        )

        # Restore tools
        if self.tools:
            predict._restore_tools(self.tools)

        # Restore retry config
        if self.retry_config:
            predict.retry_config = RetryConfig(**self.retry_config)

        return predict
```

### Integration with Other Components

#### Configuration Integration
```python
# Load execution config from ConfigManager
from logillm.config import ConfigManager

config = ConfigManager.get_config("execution")
predict = Predict(
    signature,
    max_retries=config.max_retries,
    temperature=config.default_temperature,
)
```

#### Logging Integration
```python
# Emit execution events
from logillm.logging import CallbackManager, PredictStarted, PredictCompleted

async def execute_with_logging(predict: Predict, **inputs):
    correlation_id = generate_correlation_id()

    # Emit start event
    await CallbackManager.emit(PredictStarted(
        signature=str(predict.signature),
        inputs=inputs,
        correlation_id=correlation_id,
    ))

    try:
        result = await predict.acall(**inputs)

        # Emit completion
        await CallbackManager.emit(PredictCompleted(
            result=result,
            duration_ms=result.metadata['duration'],
            correlation_id=correlation_id,
        ))

        return result
    except Exception as e:
        # Emit failure
        await CallbackManager.emit(PredictFailed(
            error=str(e),
            correlation_id=correlation_id,
        ))
        raise
```

#### Provider Integration
```python
# Execution through provider abstraction
class Predict:
    def _create_agent(self, signature, provider, ...):
        # Use provider from design doc 04
        from logillm.providers import ProviderRegistry

        provider_obj = ProviderRegistry.get(provider)
        model_string = provider_obj.get_model_string()

        # Create pydantic-ai agent with provider
        return Agent(
            model=model_string,
            result_type=signature.get_output_type(),
            system_prompt=self.system_prompt,
        )
```

#### Tool Integration
```python
# Tools flow through to pydantic-ai agent
predict = Predict(
    signature,
    tools=[search_tool, calculator],  # From design doc 08
)

# Tools available in execution context
result = await predict.acall(
    question="Search for Python libraries and calculate stats"
)
```

## Implementation Plan

### Phase 1: Core Predict (Week 1)
1. Implement base `Predict` class with pydantic-ai integration
2. Add sync/async dual API
3. Integrate with signatures and providers
4. Add adapter support

### Phase 2: Parallel Execution (Week 1)
1. Implement `ParallelExecutor` with semaphore control
2. Add `majority_of_n` function
3. Create batch processing support
4. Add aggregation strategies

### Phase 3: Streaming (Week 2)
1. Implement `StreamingHandler`
2. Add progressive validation
3. Create buffer management
4. Add metrics tracking

### Phase 4: Advanced Patterns (Week 2)
1. Implement `ChainOfThought`
2. Create `ProgramOfThought`
3. Add `Program` wrapper
4. Implement composition patterns

### Phase 5: Infrastructure (Week 3)
1. Add retry configuration system
2. Implement serialization
3. Add callback integration
4. Create performance monitoring

### Phase 6: Testing & Documentation (Week 3)
1. Unit tests for all components
2. Integration tests with providers
3. Performance benchmarks

## Testing Strategy

### Unit Tests
- Test sync/async execution paths
- Validate parallel execution with mocking
- Test aggregation strategies
- Verify retry logic

### Integration Tests
- End-to-end execution with real providers
- Streaming validation with different formats
- Parallel execution performance
- Error recovery scenarios
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### Performance Tests
- Benchmark sync wrapper overhead
- Test concurrent execution limits
- Measure streaming latency
- Profile memory usage

## Migration Guide

### From Pydantic-AI

```python
# Pydantic-AI
from pydantic_ai import Agent
agent = Agent(model, result_type=OutputType)
result = await agent.run(prompt)

# LogiLLM v5
from logillm import Predict
predict = Predict("input -> output: OutputType")
result = await predict.acall(input="value")  # Or sync: predict(input="value")
```

## Conclusion

This design provides a comprehensive execution system that:

1. **Leverages pydantic-ai's foundation** while preserving LogiLLM's excellent patterns
2. **Maintains developer ergonomics** with sync-first API and progressive disclosure
3. **Enables advanced patterns** like Chain of Thought and parallel execution
4. **Integrates seamlessly** with all other LogiLLM components
5. **Provides production features** like streaming, retry, and serialization

The execution patterns form the core engine that powers all of LogiLLM's functionality, from simple predictions to complex optimization workflows.
