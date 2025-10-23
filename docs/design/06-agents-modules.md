# LogiLLM v5 Agent/Module System: Requirements & Design

**Version**: 1.0.0
**Date**: 2025-09-23
**Status**: Draft

## Executive Summary

This document outlines the requirements and design for LogiLLM v5's agent/module system, which will leverage **pydantic-ai's Agent architecture** as the execution engine while preserving LogiLLM's signature-based approach and optimization capabilities. The design synthesizes patterns from DSPy's module system, LogiLLM v1-v4's evolution, and pydantic-ai's production-ready agent framework to create a unified execution layer.

### Key Design Decisions

1. **Pydantic-AI Agent Foundation**: Use `Agent[DepsT, OutputT]` as the core execution engine
2. **Signature-Driven Execution**: Signatures define I/O contracts for all agents/modules
3. **Module as Agent Pattern**: LogiLLM modules are specialized pydantic-ai agents
4. **Sync-by-Default API**: Simple synchronous interface with async available
5. **Optimization-First Design**: Built-in hooks for LogiLLM's hybrid optimization

## 1. Functional Requirements

### FR-1: Core Agent/Module System

#### FR-1.1: Base Agent Architecture
- **Must** use pydantic-ai's `Agent[DepsT, OutputT]` as foundation
- **Must** support both sync and async execution
- **Must** integrate with LogiLLM signatures from 05-signatures.md
- **Must** work with BaseProvider from 04-providers.md
- **Must** support dependency injection via RunContext

#### FR-1.2: Module Types
- **Must support** Predict module for basic LLM calls
- **Must support** ChainOfThought for reasoning enhancement
- **Must support** ReAct for tool-using agents
- **Must support** Retry with intelligent backoff
- **Must support** Refine for iterative improvement
- **Should support** Program for multi-step workflows
- **Should support** custom module creation

#### FR-1.3: Execution Modes
- **Must support** single predictions
- **Must support** multiple completions (n > 1)
- **Must support** batch processing
- **Must support** processing responses
- **Must support** tool/function calling

### FR-2: Signature Integration

#### FR-2.1: Signature as Contract
- **Must** use signatures to define agent I/O
- **Must** validate inputs against signature
- **Must** validate outputs against signature
- **Must** support signature transformation (e.g., ChainOfThought)
- **Must** generate prompts from signatures

#### FR-2.2: Dynamic Agent Creation
- **Must** create agents from string signatures
- **Must** create agents from signature classes
- **Must** support signature-based routing
- **Must** enable signature composition

### FR-3: Tool and Function Support

#### FR-3.1: Tool Registration
- **Must** support tool registration via decorators
- **Must** support tool registration via configuration
- **Must** validate tool parameters
- **Must** handle tool errors gracefully

#### FR-3.2: Tool Execution
- **Must** support synchronous tools
- **Must** support asynchronous tools
- **Must** support parallel tool execution
- **Must** track tool usage and costs

#### FR-3.3: Tool Integration
- **Must** work with pydantic-ai's tool system
- **Must** support MCP (Model Context Protocol)
- **Must** enable tool discovery
- **Should** support tool versioning

### FR-4: processing and Real-Time

#### FR-4.1: processing Execution
- **Must** support processing text generation
- **Must** support processing with validation
- **Must** support partial result access
- **Must** handle process interruptions

#### FR-4.2: Progressive Validation
- **Must** validate partial JSON/XML
- **Must** attempt recovery from malformed processs
- **Must** provide early error detection
- **Should** support custom process processors

### FR-5: Optimization Integration

#### FR-5.1: Parameter Exposure
- **Must** expose learnable parameters
- **Must** support parameter updates
- **Must** track parameter history
- **Must** enable parameter freezing

#### FR-5.2: Optimization Hooks
- **Must** provide pre/post execution hooks
- **Must** support metric collection
- **Must** enable example collection
- **Must** support instruction modification

#### FR-5.3: State Management
- **Must** support state serialization
- **Must** support state restoration
- **Must** track optimization state
- **Must** support checkpointing

### FR-6: Error Handling and Resilience

#### FR-6.1: Retry Mechanisms
- **Must** support exponential backoff
- **Must** support circuit breakers
- **Must** classify errors (retryable vs fatal)
- **Must** provide retry context to LLM

#### FR-6.2: Error Recovery
- **Must** handle provider failures
- **Must** handle validation errors
- **Must** handle tool failures
- **Must** provide detailed error context

### FR-7: Observability

#### FR-7.1: Execution Tracking
- **Must** track token usage
- **Must** track execution time
- **Must** track costs
- **Must** provide execution traces

#### FR-7.2: Logging and Monitoring
- **Must** support structured logging
- **Must** integrate with OpenTelemetry
- **Must** provide callback hooks
- **Must** support custom metrics

## 2. Non-Functional Requirements

### NFR-1: Performance
- **Must** execute simple predictions in <100ms overhead
- **Must** support concurrent execution of multiple agents
- **Must** efficiently handle processing responses
- **Should** cache agent instances for reuse

### NFR-2: Developer Experience
- **Must** provide simple API for common cases
- **Must** offer progressive disclosure of complexity
- **Must** support IDE autocomplete
- **Must** provide clear error messages

### NFR-3: Compatibility
 - **Must** work with all pydantic-ai features
 - **Must** support Python 3.10+

### NFR-4: Extensibility
- **Must** allow custom module creation
- **Must** support module composition
- **Must** enable custom tools
- **Must** allow adapter plugins

### NFR-5: Production Readiness
- **Must** handle high concurrency
- **Must** prevent resource leaks
- **Must** support graceful shutdown
- **Must** enable health checks

## 3. Architecture Design

### 3.1 Core Agent/Module Pattern

```python
from pydantic_ai import Agent
from typing import Generic, TypeVar, Any
from logillm.core.signatures import Signature

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')

class LogiLLMModule(Generic[DepsT, OutputT]):
    """Base class for LogiLLM modules using pydantic-ai agents."""

    def __init__(
        self,
        signature: type[Signature] | str,
        model: str = "openai:gpt-4o-mini",
        deps_type: type[DepsT] = None,
        **kwargs
    ):
        # Parse signature if string
        if isinstance(signature, str):
            from logillm.core.signatures import create_signature
            signature = create_signature(signature)

        self.signature = signature
        self.model = model

        # Create pydantic-ai agent
        self.agent = self._create_agent(deps_type, **kwargs)

        # Module state
        self.parameters = {}  # For optimization
        self.metrics = {}     # For tracking

    def _create_agent(self, deps_type: type[DepsT], **kwargs) -> Agent:
        """Create pydantic-ai agent from signature."""
        from pydantic_ai import Agent
        from logillm.core.signatures import SignatureAdapter

        # Convert signature to agent
        agent = SignatureAdapter.to_agent(
            self.signature,
            self.model,
            deps_type=deps_type,
            **kwargs
        )

        # Add module-specific tools if any
        self._register_tools(agent)

        return agent

    def _register_tools(self, agent: Agent) -> None:
        """Override to register module-specific tools."""
        pass

    # Sync API (default)
    def __call__(self, **inputs: Any) -> OutputT:
        """Synchronous execution - simple API."""
        import asyncio

        # Get or create event loop
        try:
            loop = asyncio.get_running_loop()
            # We're in an async context, use sync wrapper
            return asyncio.run_coroutine_threadsafe(
                self.acall(**inputs), loop
            ).result()
        except RuntimeError:
            # No event loop, create one
            return asyncio.run(self.acall(**inputs))

    # Async API
    async def acall(self, **inputs: Any) -> OutputT:
        """Asynchronous execution."""
        # Validate inputs against signature
        self._validate_inputs(inputs)

        # Execute with agent
        result = await self.agent.run(
            user_prompt=self._build_prompt(inputs),
            deps=self._get_deps(),
            **self._get_agent_kwargs()
        )

        # Extract and validate output
        output = self._extract_output(result)
        self._validate_output(output)

        # Track metrics
        self._update_metrics(result)

        return output

    def process(self, **inputs: Any):
        """processing execution."""
        # Validate inputs
        self._validate_inputs(inputs)

        # Return processing context
        return processingContext(self, inputs)
```

### 3.2 Core Module Implementations

```python
class Predict(LogiLLMModule):
    """Basic prediction module."""

    def __init__(
        self,
        signature: type[Signature] | str,
        model: str = "openai:gpt-4o-mini",
        examples: list[Example] = None,
        **kwargs
    ):
        super().__init__(signature, model, **kwargs)

        # Add examples as few-shot demonstrations
        if examples:
            self._add_examples_to_agent(examples)

    def _add_examples_to_agent(self, examples: list[Example]):
        """Add few-shot examples to agent."""
        # Convert examples to agent format
        for ex in examples:
            self.agent.add_example(
                user=ex.input,
                assistant=ex.output
            )

class ChainOfThought(LogiLLMModule):
    """Enhanced reasoning with step-by-step thinking."""

    def __init__(
        self,
        signature: type[Signature] | str,
        reasoning_field: str = "reasoning",
        **kwargs
    ):
        # Transform signature to add reasoning field
        if isinstance(signature, str):
            from logillm.core.signatures import create_signature
            signature = create_signature(signature)

        # Add reasoning field
        enhanced_signature = self._add_reasoning_field(
            signature, reasoning_field
        )

        super().__init__(enhanced_signature, **kwargs)
        self.reasoning_field = reasoning_field

    def _add_reasoning_field(self, signature, field_name):
        """Add reasoning field to signature."""
        from logillm.core.signatures import Output

        class EnhancedSignature(signature):
            # Add reasoning as first output field
            pass

        # Dynamically add field
        setattr(
            EnhancedSignature,
            field_name,
            Output(description="Step-by-step reasoning")
        )

        return EnhancedSignature

class ReAct(LogiLLMModule):
    """Tool-using agent with reasoning and acting."""

    def __init__(
        self,
        signature: type[Signature] | str,
        tools: list[Callable] = None,
        max_iterations: int = 5,
        **kwargs
    ):
        super().__init__(signature, **kwargs)
        self.tools = tools or []
        self.max_iterations = max_iterations

    def _register_tools(self, agent: Agent):
        """Register tools with the agent."""
        for tool in self.tools:
            agent.tool(tool)

        # Add finish tool
        @agent.tool
        def finish(final_answer: str) -> str:
            """Finish with final answer."""
            return final_answer

    async def acall(self, **inputs: Any) -> OutputT:
        """Execute ReAct loop."""
        # Use pydantic-ai's built-in tool execution
        result = await self.agent.run(
            user_prompt=self._build_react_prompt(inputs),
            deps=self._get_deps()
        )

        # Extract final answer from tool calls
        return self._extract_react_output(result)
```

### 3.3 Module Composition

```python
class ModuleComposer:
    """Compose multiple modules into workflows."""

    def __init__(self):
        self.modules = []
        self.connections = {}

    def add(self, module: LogiLLMModule, name: str = None):
        """Add module to composition."""
        if name is None:
            name = f"module_{len(self.modules)}"
        self.modules.append((name, module))
        return self

    def connect(self, from_module: str, to_module: str, mapping: dict = None):
        """Connect module outputs to inputs."""
        self.connections[(from_module, to_module)] = mapping or {}
        return self

    async def execute(self, **inputs):
        """Execute composed workflow."""
        results = {}

        for name, module in self.modules:
            # Get inputs for this module
            module_inputs = self._get_module_inputs(
                name, inputs, results
            )

            # Execute module
            result = await module.acall(**module_inputs)
            results[name] = result

        return results

# Usage example
composer = ModuleComposer()
composer.add(Predict("text -> summary"), "summarizer")
composer.add(ChainOfThought("summary -> key_points: list[str]"), "analyzer")
composer.connect("summarizer", "analyzer", {"summary": "summary"})

results = await composer.execute(text="Long article...")
```

### 3.4 processing Support

```python
class processingContext:
    """Context manager for processing execution."""

    def __init__(self, module: LogiLLMModule, inputs: dict):
        self.module = module
        self.inputs = inputs
        self.process = None

    async def __aenter__(self):
        """Start processing."""
        self.process = self.module.agent.run_process(
            user_prompt=self.module._build_prompt(self.inputs),
            deps=self.module._get_deps()
        )
        return self

    async def __aexit__(self, *args):
        """Clean up processing."""
        if self.process:
            await self.process.close()

    async def chunks(self):
        """Iterate over processed chunks."""
        async for chunk in self.process:
            # Validate and yield partial results
            if chunk.is_valid:
                yield self.module._parse_chunk(chunk)

    async def complete(self):
        """Get complete result from process."""
        result = await self.process.get_complete()
        return self.module._extract_output(result)
```

### 3.5 Optimization Integration

**Note**: This section defines how modules track optimization state. For the actual
optimization process including proposal generation, mutation strategies, and
optimization algorithms, see:
- [10-optimizers.md](10-optimizers.md) - Core optimizer architecture
- [10.4-optimizer-proposals.md](10.4-optimizer-proposals.md) - Proposal generation system

```python
class OptimizableModule(LogiLLMModule):
    """Module with optimization support."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.optimization_state = OptimizationState()

    def get_parameters(self) -> dict[str, Any]:
        """Get learnable parameters."""
        return {
            "instructions": self.agent.system_prompt,
            "examples": self.agent.examples,
            "temperature": self.agent.model_settings.get("temperature", 1.0),
            "max_tokens": self.agent.model_settings.get("max_tokens", 1000)
        }

    def set_parameters(self, **params):
        """Update parameters."""
        if "instructions" in params:
            self.agent.system_prompt = params["instructions"]
        if "examples" in params:
            self.agent.examples = params["examples"]
        if "temperature" in params:
            self.agent.model_settings["temperature"] = params["temperature"]

        self.optimization_state.record_update(params)

    def freeze(self):
        """Freeze parameters for inference."""
        self.optimization_state.frozen = True

    def unfreeze(self):
        """Unfreeze for optimization."""
        self.optimization_state.frozen = False

    @property
    def metrics(self) -> dict[str, float]:
        """Get optimization metrics."""
        return {
            "accuracy": self.optimization_state.accuracy,
            "avg_latency": self.optimization_state.avg_latency,
            "total_cost": self.optimization_state.total_cost,
            "total_tokens": self.optimization_state.total_tokens
        }

class OptimizationState(BaseModel):
    """Track optimization state with full serialization support."""

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
        }
    )

    frozen: bool = False
    updates: list[dict] = Field(default_factory=list)
    accuracy: float = 0.0
    avg_latency: float = 0.0
    total_cost: float = 0.0
    total_tokens: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_updated: Optional[datetime] = None

    def record_update(self, params: dict):
        """Record parameter update."""
        if not self.frozen:
            self.updates.append({
                "timestamp": datetime.now(UTC),
                "params": params
            })
            self.last_updated = datetime.now(UTC)
```

### 3.6 Error Handling and Retry

```python
class RetryModule(LogiLLMModule):
    """Module with intelligent retry logic."""

    def __init__(
        self,
        base_module: LogiLLMModule,
        max_retries: int = 3,
        backoff_strategy: str = "exponential",
        **kwargs
    ):
        # Wrap base module
        self.base_module = base_module
        self.max_retries = max_retries
        self.backoff_strategy = backoff_strategy

        # Use base module's signature
        super().__init__(
            base_module.signature,
            base_module.model,
            **kwargs
        )

    async def acall(self, **inputs: Any) -> OutputT:
        """Execute with retry logic."""
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                # Add retry context if not first attempt
                if attempt > 0:
                    inputs = self._add_retry_context(
                        inputs, last_error, attempt
                    )

                # Try execution
                result = await self.base_module.acall(**inputs)

                # Success - return result
                return result

            except Exception as e:
                last_error = e

                # Check if retryable
                if not self._is_retryable(e):
                    raise

                # Wait before retry
                if attempt < self.max_retries:
                    await self._wait_backoff(attempt)

        # All retries exhausted
        raise MaxRetriesError(
            f"Failed after {self.max_retries + 1} attempts",
            last_error
        )

    def _is_retryable(self, error: Exception) -> bool:
        """Check if error is retryable."""
        retryable_types = [
            TimeoutError,
            ConnectionError,
            ValidationError  # Retry with better prompt
        ]
        return any(isinstance(error, t) for t in retryable_types)

    async def _wait_backoff(self, attempt: int):
        """Wait with backoff strategy."""
        if self.backoff_strategy == "exponential":
            wait_time = 2 ** attempt
        elif self.backoff_strategy == "linear":
            wait_time = attempt + 1
        else:
            wait_time = 1

        # Add jitter
        import random
        wait_time *= (0.5 + random.random())

        await asyncio.sleep(wait_time)
```

### 3.7 Integration with Providers

```python
class ProviderIntegratedModule(LogiLLMModule):
    """Module that integrates with LogiLLM providers."""

    def __init__(
        self,
        signature: type[Signature] | str,
        provider: BaseProvider = None,
        **kwargs
    ):
        # Use provider if specified, otherwise auto-detect
        if provider is None:
            from logillm.providers import ProviderFactory
            provider = ProviderFactory.create_default()

        self.provider = provider

        # Get model string from provider
        model = provider.model

        super().__init__(signature, model, **kwargs)

    def _create_agent(self, deps_type, **kwargs):
        """Create agent using provider's pydantic-ai model."""
        # Provider already wraps pydantic-ai, so get the underlying model
        pydantic_model = self.provider._pydantic_ai_model

        from pydantic_ai import Agent

        # Create agent with provider's model
        agent = Agent(
            model=pydantic_model,
            result_type=self.signature.to_agent_output_type(),
            system_prompt=self._build_system_prompt(),
            deps_type=deps_type,
            **kwargs
        )

        return agent
```

### 3.8 State Persistence and Durable Execution

```python
class AgentSnapshot(BaseModel):
    """Complete snapshot of agent state for durable execution and recovery."""

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
            Path: str,
            bytes: lambda v: base64.b64encode(v).decode("utf-8"),
        }
    )

    # Identity
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    module_type: str  # e.g., "Predict", "ChainOfThought", "ReAct"
    version: str = "1.0"

    # Signature and configuration
    signature_data: dict  # Serialized signature
    model_name: str
    model_settings: dict[str, Any] = Field(default_factory=dict)
    provider_config: Optional[dict] = None

    # Conversation and state
    conversation_history: list[dict] = Field(default_factory=list)
    current_input: Optional[dict] = None
    partial_output: Optional[dict] = None

    # Tools and dependencies
    tool_names: list[str] = Field(default_factory=list)
    tool_states: dict[str, dict] = Field(default_factory=dict)  # Tool-specific state
    dependencies: dict[str, Any] = Field(default_factory=dict)

    # Optimization state
    optimization_state: Optional[OptimizationState] = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    # Execution context
    execution_count: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    error_count: int = 0
    last_error: Optional[str] = None

    # Timestamps
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_executed_at: Optional[datetime] = None
    checkpoint_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Metadata
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    def save(self, path: Path, exclude_fields: Optional[set[str]] = None):
        """Save snapshot to file for persistence.

        Args:
            path: File path to save to
            exclude_fields: Optional set of field names to exclude from serialization.
                           Use this to explicitly exclude sensitive data like API keys.
                           Example: exclude_fields={"provider_config", "api_keys"}
        """
        # Ensure directory exists
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save with timestamp in filename for versioning
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        versioned_path = path.with_suffix(f".{timestamp}.json")

        # Write main file and versioned backup
        data = self.model_dump(
            mode="json",
            exclude_none=True,
            exclude=exclude_fields or set()
        )
        path.write_text(json.dumps(data, indent=2))
        versioned_path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "AgentSnapshot":
        """Load snapshot from file."""
        data = json.loads(path.read_text())
        return cls.model_validate(data)

    def restore_agent(self, provider: Optional[BaseProvider] = None) -> LogiLLMModule:
        """Restore a working agent from snapshot."""
        from logillm.core.signatures import Signature

        # Reconstruct signature
        signature = Signature.model_validate_signature(self.signature_data)

        # Determine module class
        module_classes = {
            "Predict": Predict,
            "ChainOfThought": ChainOfThought,
            "ReAct": ReAct,
            "Retry": Retry,
            "Refine": Refine,
        }

        module_class = module_classes.get(self.module_type, LogiLLMModule)

        # Create module instance
        module = module_class(
            signature=signature,
            model=self.model_name,
            **self.model_settings
        )

        # Restore state
        module.parameters = self.parameters
        if self.optimization_state:
            module.optimization_state = self.optimization_state

        # Restore conversation history (for supported modules)
        if hasattr(module, "conversation_history"):
            module.conversation_history = self.conversation_history

        # Restore tools
        if self.tool_names:
            from logillm.core.tools import ToolRegistry
            for tool_name in self.tool_names:
                tool = ToolRegistry.resolve(tool_name)
                module.add_tool(tool)

        return module

    def update_from_execution(
        self,
        input_data: dict,
        output_data: dict,
        tokens_used: int,
        cost: float,
        error: Optional[str] = None
    ):
        """Update snapshot after an execution."""
        self.execution_count += 1
        self.total_tokens += tokens_used
        self.total_cost += cost
        self.last_executed_at = datetime.now(UTC)

        # Update conversation history
        self.conversation_history.append({
            "timestamp": datetime.now(UTC).isoformat(),
            "input": input_data,
            "output": output_data,
            "tokens": tokens_used,
            "cost": cost
        })

        # Track errors
        if error:
            self.error_count += 1
            self.last_error = error

        # Keep history bounded
        if len(self.conversation_history) > 100:
            self.conversation_history = self.conversation_history[-100:]

class DurableExecutor:
    """Manages durable execution with automatic checkpointing and recovery."""

    def __init__(
        self,
        checkpoint_dir: Path = Path(".checkpoints"),
        checkpoint_interval: int = 10,  # Checkpoint every N executions
        auto_recover: bool = True
    ):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_interval = checkpoint_interval
        self.auto_recover = auto_recover
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    async def execute_with_recovery(
        self,
        module: LogiLLMModule,
        inputs: dict,
        agent_id: Optional[str] = None
    ) -> tuple[Any, AgentSnapshot]:
        """Execute module with automatic checkpointing and recovery."""

        # Try to load existing snapshot
        snapshot = None
        if agent_id:
            snapshot_path = self.checkpoint_dir / f"{agent_id}.json"
            if snapshot_path.exists() and self.auto_recover:
                try:
                    snapshot = AgentSnapshot.load(snapshot_path)
                    # Restore module state
                    module = snapshot.restore_agent()
                except Exception as e:
                    logger.warning(f"Failed to restore from checkpoint: {e}")

        # Create new snapshot if needed
        if snapshot is None:
            snapshot = self.create_snapshot(module, agent_id)

        try:
            # Execute the module
            result = await module.run(inputs)

            # Update snapshot
            snapshot.update_from_execution(
                input_data=inputs,
                output_data=result.model_dump() if hasattr(result, "model_dump") else str(result),
                tokens_used=module.last_token_count,
                cost=module.last_cost
            )

            # Checkpoint if needed
            if snapshot.execution_count % self.checkpoint_interval == 0:
                snapshot.save(self.checkpoint_dir / f"{snapshot.agent_id}.json")

            return result, snapshot

        except Exception as e:
            # Save error state
            snapshot.update_from_execution(
                input_data=inputs,
                output_data={},
                tokens_used=0,
                cost=0,
                error=str(e)
            )
            snapshot.save(self.checkpoint_dir / f"{snapshot.agent_id}.json")
            raise

    def create_snapshot(
        self,
        module: LogiLLMModule,
        agent_id: Optional[str] = None
    ) -> AgentSnapshot:
        """Create a new snapshot from module."""
        return AgentSnapshot(
            agent_id=agent_id or str(uuid.uuid4()),
            module_type=module.__class__.__name__,
            signature_data=module.signature.model_dump_signature(),
            model_name=module.model,
            model_settings=getattr(module, "model_settings", {}),
            parameters=getattr(module, "parameters", {}),
            optimization_state=getattr(module, "optimization_state", None)
        )

    def list_checkpoints(self) -> list[tuple[str, datetime]]:
        """List all available checkpoints."""
        checkpoints = []
        for path in self.checkpoint_dir.glob("*.json"):
            if not path.name.endswith(".json"):
                continue
            try:
                data = json.loads(path.read_text())
                agent_id = data.get("agent_id", path.stem)
                checkpoint_at = datetime.fromisoformat(data.get("checkpoint_at"))
                checkpoints.append((agent_id, checkpoint_at))
            except Exception:
                continue
        return sorted(checkpoints, key=lambda x: x[1], reverse=True)

    def cleanup_old_checkpoints(self, keep_last: int = 10):
        """Remove old checkpoint versions, keeping only the most recent."""
        for agent_id, _ in self.list_checkpoints()[keep_last:]:
            checkpoint_path = self.checkpoint_dir / f"{agent_id}.json"
            if checkpoint_path.exists():
                checkpoint_path.unlink()
            # Also cleanup versioned files
            for versioned in self.checkpoint_dir.glob(f"{agent_id}.*.json"):
                versioned.unlink()
```

## 4. Implementation Plan

### Phase 1: Core Foundation (Week 1-2)
1. Implement LogiLLMModule base class
2. Create Predict module
3. Integrate with signatures from 05-signatures.md
4. Integrate with providers from 04-providers.md
5. Write comprehensive tests

### Phase 2: Core Modules (Week 3)
1. Implement ChainOfThought module
2. Implement ReAct module
3. Implement Retry module
4. Add processing support
5. Test with real providers

### Phase 3: Advanced Features (Week 4)
1. Add module composition
2. Implement optimization integration
3. Add tool management
4. Create Program module
5. Add batch processing

### Phase 4: Production Features (Week 5-6)
1. Add comprehensive error handling
2. Implement circuit breakers
3. Add observability hooks
4. Create performance optimizations
5. Finalize documentation

## 5. Testing Strategy

### Unit Testing
- Test each module type independently
- Test signature integration
- Test parameter management
- Test error handling
- Mock pydantic-ai agents

### Integration Testing
- Test with real providers
- Test tool execution
- Test processing
- Test module composition
- Test optimization
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### Performance Testing
- Benchmark execution overhead
- Test concurrent execution
- Measure memory usage
- Profile hot paths

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

### Pydantic-AI Integration
```python
# Direct pydantic-ai usage
from pydantic_ai import Agent

agent = Agent(
    model="openai:gpt-4o",
    result_type=OutputModel,
    system_prompt="You are a helpful assistant"
)

# LogiLLM wrapper with signatures
from logillm import Predict

predict = Predict("question -> answer: str, confidence: float")
result = predict(question="What is 2+2?")
# result.answer = "4"
# result.confidence = 0.99
```

## 7. Example Usage

### Basic Prediction
```python
# String signature
qa = Predict("question -> answer")
result = qa(question="What is the capital of France?")
print(result.answer)  # "Paris"

# Class signature
class QASignature(Signature):
    question: str = Input(description="Question to answer")
    answer: str = Output(description="Answer to question")
    sources: list[str] = Output(description="Information sources")

qa = Predict(QASignature)
result = qa(question="What is the capital of France?")
print(result.sources)  # ["https://..."]
```

### Chain of Thought
```python
# Automatic reasoning enhancement
solver = ChainOfThought("problem -> solution: str, answer: float")
result = solver(problem="If a train travels 120 miles in 2 hours, what is its speed?")
print(result.reasoning)  # Step-by-step work
print(result.answer)     # 60.0
```

### ReAct Agent
```python
# Tool-using agent
@tool
def calculator(expression: str) -> float:
    """Evaluate mathematical expression."""
    return eval(expression)

@tool
def search(query: str) -> str:
    """Search for information."""
    # Implementation
    return "search results"

agent = ReAct(
    "query -> answer",
    tools=[calculator, search]
)

result = await agent.acall(
    query="What is the population of Paris multiplied by 2?"
)
```

### Module Composition
```python
# Pipeline of modules
pipeline = ModuleComposer()

# Add summarization
pipeline.add(
    Predict("article -> summary: str, key_points: list[str]"),
    "summarizer"
)

# Add sentiment analysis
pipeline.add(
    ChainOfThought("text -> sentiment: str, confidence: float"),
    "analyzer"
)

# Connect outputs to inputs
pipeline.connect(
    "summarizer",
    "analyzer",
    {"summary": "text"}  # Map summary output to text input
)

# Execute pipeline
results = await pipeline.execute(article="Long article text...")
print(results["analyzer"].sentiment)
```

### processing
```python
# process responses
predictor = Predict("prompt -> story: str")

async with predictor.process(prompt="Write a short story") as process:
    async for chunk in process.chunks():
        print(chunk.story, end="", flush=True)

    # Get complete result
    final = await process.complete()
    print(f"\n\nTotal tokens: {final.usage.total_tokens}")
```

## 8. Open Questions

1. **Agent Lifecycle**: Should we cache agent instances or create fresh?
2. **Tool Permissions**: How to handle tool permission/sandboxing?
3. **Distributed Execution**: Support for distributed agent execution?
4. **State Persistence**: How to persist agent state across sessions?
5. **Multi-Model Support**: Running same module across multiple models?

## 9. Success Metrics

- **Adoption**: Positive developer feedback and usage growth
- **Performance**: <50ms overhead for simple predictions
- **Reliability**: 99.9% success rate for basic operations
- **Developer Satisfaction**: 4.5+ developer experience rating
- **Feature Completeness**: All planned v5 module features delivered

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Pydantic-AI API changes | Breaking changes | Pin version, abstract interface |
| Performance overhead | Slow execution | Caching, optimization, profiling |
| Stability of public APIs | Developer trust | Clear versioning and change logs |
| Tool execution security | Security vulnerabilities | Sandboxing, permission system |
| processing complexity | Bugs in production | Extensive testing, fallback modes |

## Conclusion

The LogiLLM v5 agent/module system leverages the production-ready pydantic-ai Agent architecture while preserving LogiLLM's signature-based approach and optimization capabilities. By using pydantic-ai as the execution engine, we gain robust processing, tool management, and error handling while maintaining the simplicity and power of LogiLLM's signature system. The design enables both simple synchronous usage and advanced async patterns, supporting everything from basic predictions to complex multi-agent workflows.

## 11. Performance SLAs

### Component-Specific Performance Requirements

Module execution includes provider calls but adds minimal overhead:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| Module initialization | < 5ms (p50), < 20ms (p95) | < 50ms | Agent creation |
| Execution overhead | < 10ms (p50), < 50ms (p95) | < 100ms | Beyond provider call |
| process setup | < 5ms (p50), < 20ms (p95) | < 50ms | process initialization |
| Context injection | < 1ms (p50), < 5ms (p95) | < 10ms | Dependency injection |
| **Throughput** |
| Concurrent executions | > 100 | > 50 | Per module instance |
| Executions/sec | > 1,000 | > 100 | Lightweight modules |
| **Resource Usage** |
| Memory per module | < 10MB | < 50MB | Including agent state |
| Memory per execution | < 5MB | < 20MB | Execution context |
| CPU overhead | < 2% | < 5% | Module orchestration |
| **Reliability** |
| Success rate | > 99% | > 95% | Excluding provider errors |
| State consistency | 100% | 99.9% | Correct state management |

### Performance Optimizations

1. **Agent Caching**: Reuse pydantic-ai agents across calls
2. **Async Execution**: Full async support for concurrency
3. **Lazy Initialization**: Defer expensive setup until needed
4. **Context Pooling**: Reuse execution contexts
5. **Fast Sync Wrapper**: Minimal overhead for sync calls
6. **Batch Processing**: Process multiple inputs efficiently

## 12. process Processing

### Unified processing Protocol

Coordination between modules and adapters for processing:

```python
# logillm/core/processing.py
from typing import Protocol, AsyncIterator, TypeVar, Generic
from dataclasses import dataclass, field
import asyncio

T = TypeVar('T')

@dataclass
class processChunk(Generic[T]):
    """A chunk of processed data"""
    data: T
    is_final: bool = False
    metadata: dict = field(default_factory=dict)

class processProtocol(Protocol[T]):
    """Protocol for processing components"""

    async def process(self) -> AsyncIterator[processChunk[T]]:
        """Yield process chunks"""
        ...

    async def validate_chunk(self, chunk: processChunk[T]) -> bool:
        """Validate a chunk during processing"""
        ...

    async def accumulate(self, chunks: list[processChunk[T]]) -> T:
        """Accumulate chunks into final result"""
        ...

class processCoordinator:
    """Coordinates processing between modules and adapters"""

    def __init__(self):
        self.active_processs: dict[str, asyncio.Queue] = {}

    async def create_process(self, process_id: str) -> asyncio.Queue:
        """Create a new process channel"""
        queue = asyncio.Queue()
        self.active_processs[process_id] = queue
        return queue

    async def pipe(
        self,
        source: AsyncIterator[processChunk],
        transform: Callable[[processChunk], processChunk],
        sink: asyncio.Queue
    ) -> None:
        """Pipe data from source through transform to sink"""
        async for chunk in source:
            transformed = await transform(chunk)
            await sink.put(transformed)

        # Signal end of process
        await sink.put(processChunk(data=None, is_final=True))

    async def multiplex(
        self,
        source: AsyncIterator[processChunk],
        sinks: list[asyncio.Queue]
    ) -> None:
        """Multiplex process to multiple sinks"""
        async for chunk in source:
            for sink in sinks:
                await sink.put(chunk)

        # Signal end to all sinks
        for sink in sinks:
            await sink.put(processChunk(data=None, is_final=True))
```
