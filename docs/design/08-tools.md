# LogiLLM v5 Tools and Function Calling Design

## Executive Summary

This document defines the requirements and design for LogiLLM v5's tools and function calling system. Building on pydantic-ai's exceptional tool infrastructure, we will create a comprehensive system that supports simple function calling, complex multi-step reasoning (ReAct), and external tool integration through MCP (Model Context Protocol). The design preserves LogiLLM's unique patterns while leveraging pydantic-ai's production-ready foundation.

## Requirements

### Functional Requirements

#### FR-1: Core Tool System
- **FR-1.1**: Support automatic tool creation from Python functions with type hints
- **FR-1.2**: Generate JSON schemas from function signatures automatically
- **FR-1.3**: Support both synchronous and asynchronous tool functions
- **FR-1.4**: Validate tool arguments against schemas before execution
- **FR-1.5**: Handle tool execution errors gracefully with retry mechanisms

#### FR-2: Tool Registration and Discovery
- **FR-2.1**: Register tools with agents using decorators or explicit registration
- **FR-2.2**: Support tool categorization with tags and metadata
- **FR-2.3**: Enable dynamic tool discovery from modules and packages
- **FR-2.4**: Support tool namespacing to prevent name collisions
- **FR-2.5**: Provide tool search and filtering capabilities

#### FR-3: Dependency Injection
- **FR-3.1**: Inject dependencies through RunContext to tool functions
- **FR-3.2**: Support both context-aware and plain tool functions
- **FR-3.3**: Enable tool customization through prepare functions
- **FR-3.4**: Support tool-specific dependency requirements
- **FR-3.5**: Maintain type safety for injected dependencies

#### FR-4: ReAct Pattern
- **FR-4.1**: Implement iterative reasoning-and-action cycles
- **FR-4.2**: Maintain trajectory of thoughts, actions, and observations
- **FR-4.3**: Support automatic trajectory truncation for context limits
- **FR-4.4**: Include built-in "finish" tool for completion signaling
- **FR-4.5**: Extract final outputs from complete trajectories

#### FR-5: Tool Execution Modes
- **FR-5.1**: Support direct tool calling in Predict/Agent workflows
- **FR-5.2**: Enable multi-step reasoning with ReAct pattern
- **FR-5.3**: Support deferred execution for long-running operations
- **FR-5.4**: Enable human-in-the-loop approval workflows
- **FR-5.5**: Support parallel and sequential tool execution

#### FR-6: External Tool Integration
- **FR-6.1**: Support MCP (Model Context Protocol) for external tools
- **FR-6.2**: Enable integration with LangChain tools
- **FR-6.3**: Support provider-native tools (web search, code execution)
- **FR-6.4**: Enable custom toolset implementations
- **FR-6.5**: Support tool composition and transformation

#### FR-7: Act Module
- **FR-7.1**: Provide structured action execution with result tracking
- **FR-7.2**: Support action categorization (API, File, Data, etc.)
- **FR-7.3**: Enable action permissions and timeout controls
- **FR-7.4**: Track execution metadata and performance
- **FR-7.5**: Support action planning and sequencing

### Non-Functional Requirements

#### NFR-1: Performance
- **NFR-1.1**: Tool registration must be near-instantaneous (<1ms)
- **NFR-1.2**: Schema generation must be cached for repeated use
- **NFR-1.3**: Support concurrent tool execution where safe
- **NFR-1.4**: Minimize overhead for tool function wrapping

#### NFR-2: Developer Experience
- **NFR-2.1**: Simple decorator-based tool registration
- **NFR-2.2**: Clear error messages for schema violations
- **NFR-2.3**: Type-safe throughout with proper generics
- **NFR-2.4**: Intuitive API matching Python conventions

#### NFR-3: Reliability
- **NFR-3.1**: Graceful error handling with structured feedback
- **NFR-3.2**: Automatic retry with exponential backoff
- **NFR-3.3**: Tool execution timeout controls
- **NFR-3.4**: Proper async context management

#### NFR-4: Observability
- **NFR-4.1**: OpenTelemetry tracing for tool calls
- **NFR-4.2**: Detailed logging of tool execution
- **NFR-4.3**: Usage tracking and cost attribution
- **NFR-4.4**: Performance metrics per tool

#### NFR-5: Extensibility
- **NFR-5.1**: Plugin architecture for custom toolsets
- **NFR-5.2**: Hook points for tool execution lifecycle
- **NFR-5.3**: Support custom schema generation
- **NFR-5.4**: Enable tool middleware patterns

## Design

### Architecture Overview

```mermaid
graph TB
    subgraph "Tool Definition Layer"
        TF[Tool Functions]
        TD[Tool Decorators]
        TS[Tool Schemas]
    end

    subgraph "Tool Infrastructure (pydantic-ai)"
        TM[Tool Manager]
        RC[RunContext]
        FS[Function Schema]
        TV[Tool Validation]
    end

    subgraph "Toolset System"
        FT[FunctionToolset]
        ET[ExternalToolset]
        MT[MCPToolset]
        CT[CombinedToolset]
    end

    subgraph "Execution Patterns"
        DC[Direct Call]
        RP[ReAct Pattern]
        AM[Act Module]
        DE[Deferred Execution]
    end

    subgraph "Integration"
        PA[Pydantic AI Agent]
        LM[LogiLLM Module]
        PR[Provider]
    end

    TF --> TD
    TD --> TS
    TS --> TM
    TM --> RC
    RC --> TV

    FT --> TM
    ET --> TM
    MT --> TM
    CT --> TM

    TM --> DC
    TM --> RP
    TM --> AM
    TM --> DE

    DC --> PA
    RP --> LM
    AM --> LM
    DE --> PA

    PA --> PR
    LM --> PR
```

### Core Components

#### 1. Tool Base Classes

```python
from typing import Any, Callable, Generic, TypeVar
from pydantic import BaseModel
from pydantic_ai import RunContext, Tool as PydanticTool
from logillm.core.types import AgentDepsT
from logillm.config import ConfigManager, ToolConfig

class LogiLLMTool(Generic[AgentDepsT]):
    """Enhanced tool wrapper for LogiLLM."""

    def __init__(
        self,
        func: Callable,
        *,
        name: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        category: str | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
        requires_approval: bool | None = None,
        config: ToolConfig | None = None,
    ):
        # Load configuration
        self.config = config or ConfigManager.get_tool_config(name or func.__name__)

        # Apply config with explicit overrides
        self.max_retries = max_retries if max_retries is not None else self.config.max_retries
        self.timeout = timeout if timeout is not None else self.config.timeout
        self.requires_approval = requires_approval if requires_approval is not None else self.config.requires_approval

        # Wrap with pydantic-ai Tool
        self.pydantic_tool = PydanticTool(
            func=func,
            name=name,
            description=description,
            max_retries=self.max_retries,
        )

        # LogiLLM-specific metadata
        self.tags = tags or []
        self.category = category
        self.circuit_breaker = self.config.circuit_breaker_enabled

    def to_pydantic_tool(self) -> PydanticTool:
        """Get underlying pydantic-ai tool."""
        return self.pydantic_tool
```

#### 2. Configuration Integration

```python
from pydantic import BaseModel
from logillm.config import BaseConfig, ConfigManager

class ToolConfig(BaseConfig):
    """Tool-specific configuration."""

    # Basic settings
    max_retries: int = 3
    timeout: float | None = None
    requires_approval: bool = False

    # Circuit breaker settings
    circuit_breaker_enabled: bool = True
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    half_open_attempts: int = 3

    # Performance settings
    cache_schema: bool = True
    concurrent_execution: bool = True
    max_concurrent: int = 10

    # Observability
    trace_enabled: bool = True
    log_level: str = "INFO"
    emit_events: bool = True

class ToolProfileConfig(BaseModel):
    """Environment-specific tool configurations."""

    development: ToolConfig = ToolConfig(
        max_retries=5,
        timeout=None,
        requires_approval=False,
        circuit_breaker_enabled=False,
    )

    production: ToolConfig = ToolConfig(
        max_retries=3,
        timeout=30.0,
        requires_approval=True,
        circuit_breaker_enabled=True,
    )

    testing: ToolConfig = ToolConfig(
        max_retries=1,
        timeout=5.0,
        requires_approval=False,
        circuit_breaker_enabled=False,
    )

# Integration with ConfigManager
ConfigManager.register_component(
    "tools",
    ToolProfileConfig,
    env_var_prefix="LOGILLM_TOOLS_",
)

# Usage
tool_config = ConfigManager.get_config("tools", environment="production")
```

#### 3. Tool Registration Patterns

```python
from logillm import Agent

# Pattern 1: Decorator registration
agent = Agent("openai:gpt-4", deps_type=MyDeps)

@agent.tool
async def search(ctx: RunContext[MyDeps], query: str) -> str:
    """Search the web for information."""
    return await ctx.deps.search_engine.search(query)

@agent.tool_plain
def calculate(expression: str) -> float:
    """Evaluate a mathematical expression."""
    return eval_safe(expression)

# Pattern 2: Explicit registration
from logillm.tools import Tool

tool = Tool(
    search_function,
    name="web_search",
    description="Search the web",
    category="research",
    tags=["web", "search"],
)
agent.register_tool(tool)

# Pattern 3: Toolset registration
from logillm.tools.toolsets import FunctionToolset

toolset = FunctionToolset([search, calculate, lookup])
agent.register_toolset(toolset)
```

#### 3. RunContext and Dependency Injection

```python
from dataclasses import dataclass
from typing import Generic
from logillm.core.types import AgentDepsT

@dataclass
class LogiLLMRunContext(Generic[AgentDepsT]):
    """Extended RunContext with LogiLLM features."""

    # Core pydantic-ai context
    deps: AgentDepsT
    model: Model
    usage: RunUsage
    messages: list[ModelMessage]

    # LogiLLM extensions
    signature: Signature
    trajectory: dict[str, Any]
    tool_history: list[ToolCall]
    optimization_params: dict[str, Any]

    @property
    def pydantic_context(self) -> RunContext[AgentDepsT]:
        """Get pydantic-ai RunContext for compatibility."""
        return RunContext(
            deps=self.deps,
            model=self.model,
            usage=self.usage,
            messages=self.messages,
        )
```

#### 4. Logging Events and Callbacks

```python
from dataclasses import dataclass
from typing import Any
from logillm.logging import LogiLLMEvent, EventCallback, CallbackManager

# Tool-specific events
@dataclass
class ToolCallStarted(LogiLLMEvent):
    """Emitted when a tool call begins."""
    tool_name: str
    arguments: dict[str, Any]
    correlation_id: str
    parent_correlation_id: str | None = None

@dataclass
class ToolCallCompleted(LogiLLMEvent):
    """Emitted when a tool call completes successfully."""
    tool_name: str
    result: Any
    duration_ms: float
    correlation_id: str
    usage: dict[str, Any] | None = None

@dataclass
class ToolCallFailed(LogiLLMEvent):
    """Emitted when a tool call fails."""
    tool_name: str
    error: str
    error_type: str
    duration_ms: float
    correlation_id: str
    retry_count: int
    will_retry: bool

@dataclass
class ToolValidationFailed(LogiLLMEvent):
    """Emitted when tool argument validation fails."""
    tool_name: str
    validation_errors: dict[str, Any]
    provided_args: dict[str, Any]
    correlation_id: str

@dataclass
class ToolCircuitBreakerTripped(LogiLLMEvent):
    """Emitted when circuit breaker opens for a tool."""
    tool_name: str
    failure_count: int
    recovery_timeout: float

# Tool execution with event emission
class ToolExecutor:
    """Manages tool execution with logging integration."""

    def __init__(self, callback_manager: CallbackManager):
        self.callbacks = callback_manager

    async def execute_tool(
        self,
        tool: LogiLLMTool,
        args: dict[str, Any],
        ctx: RunContext,
    ) -> Any:
        """Execute tool with full event lifecycle."""
        correlation_id = ctx.correlation_id
        start_time = time.time()

        # Emit start event
        await self.callbacks.emit(ToolCallStarted(
            tool_name=tool.name,
            arguments=args,
            correlation_id=correlation_id,
            parent_correlation_id=ctx.parent_correlation_id,
        ))

        try:
            # Validate arguments
            validated_args = await self._validate_args(tool, args)

            # Execute with timeout
            result = await asyncio.wait_for(
                tool.execute(validated_args, ctx),
                timeout=tool.timeout,
            )

            # Emit success event
            duration_ms = (time.time() - start_time) * 1000
            await self.callbacks.emit(ToolCallCompleted(
                tool_name=tool.name,
                result=result,
                duration_ms=duration_ms,
                correlation_id=correlation_id,
                usage=ctx.usage.dict() if ctx.usage else None,
            ))

            return result

        except ValidationError as e:
            # Emit validation failure
            await self.callbacks.emit(ToolValidationFailed(
                tool_name=tool.name,
                validation_errors=e.errors(),
                provided_args=args,
                correlation_id=correlation_id,
            ))
            raise

        except Exception as e:
            # Emit failure event
            duration_ms = (time.time() - start_time) * 1000
            will_retry = ctx.retries.get(tool.name, 0) < tool.max_retries

            await self.callbacks.emit(ToolCallFailed(
                tool_name=tool.name,
                error=str(e),
                error_type=type(e).__name__,
                duration_ms=duration_ms,
                correlation_id=correlation_id,
                retry_count=ctx.retries.get(tool.name, 0),
                will_retry=will_retry,
            ))
            raise

# Integration with callback system
class ToolCallbackIntegration:
    """Bridges tool events with the logging system."""

    @staticmethod
    def register_default_handlers(manager: CallbackManager):
        """Register default tool event handlers."""

        # Log all tool calls
        @manager.register(ToolCallStarted)
        async def log_tool_start(event: ToolCallStarted):
            logger.info(f"Tool {event.tool_name} started", extra=event.dict())

        # Track metrics
        @manager.register(ToolCallCompleted)
        async def track_metrics(event: ToolCallCompleted):
            metrics.record_tool_duration(event.tool_name, event.duration_ms)
            if event.usage:
                metrics.record_tool_usage(event.tool_name, event.usage)

        # Alert on failures
        @manager.register(ToolCallFailed)
        async def alert_on_failure(event: ToolCallFailed):
            if not event.will_retry:
                logger.error(f"Tool {event.tool_name} failed permanently", extra=event.dict())

        # Monitor circuit breakers
        @manager.register(ToolCircuitBreakerTripped)
        async def monitor_circuit_breaker(event: ToolCircuitBreakerTripped):
            logger.warning(f"Circuit breaker opened for {event.tool_name}", extra=event.dict())
            alerts.send_tool_down_alert(event.tool_name)
```

#### 5. ReAct Pattern Implementation

```python
class ReAct(LogiLLMModule[AgentDepsT, OutputT]):
    """Reasoning and Acting pattern implementation."""

    def __init__(
        self,
        signature: str | type[Signature],
        tools: list[Any],
        model: str = "openai:gpt-4",
        max_iters: int = 10,
    ):
        # Create specialized ReAct agent
        self.agent = self._create_react_agent(signature, tools, model)
        self.max_iters = max_iters
        self.trajectory = {}

    async def acall(self, **inputs) -> OutputT:
        """Execute ReAct loop."""
        # Add finish tool
        tools = list(self.tools) + [self._finish_tool()]

        for i in range(self.max_iters):
            # Generate next step
            thought, tool_name, tool_args = await self._think_step(i, inputs)

            # Update trajectory
            self.trajectory[f"thought_{i}"] = thought
            self.trajectory[f"tool_name_{i}"] = tool_name
            self.trajectory[f"tool_args_{i}"] = tool_args

            # Execute tool
            if tool_name == "finish":
                break

            observation = await self._execute_tool(tool_name, tool_args)
            self.trajectory[f"observation_{i}"] = observation

            # Truncate if needed
            if self._should_truncate():
                self._truncate_trajectory()

        # Extract final output
        return await self._extract_output()

    def _think_step(self, step: int, inputs: dict) -> tuple[str, str, dict]:
        """Generate next thought and tool selection."""
        # Use pydantic-ai agent with custom prompt
        prompt = self._format_trajectory_prompt()
        result = await self.agent.run(prompt, deps=self.deps)
        return result.thought, result.tool_name, result.tool_args
```

#### 5. Act Module Integration

```python
from enum import Enum
from typing import Any, Callable

class ActionType(Enum):
    """Types of actions that can be executed."""
    API_CALL = "api_call"
    FILE_OPERATION = "file_operation"
    DATA_PROCESSING = "data_processing"
    EXTERNAL_COMMAND = "external_command"
    WEB_SCRAPING = "web_scraping"
    DATABASE_OPERATION = "database_operation"

class Act(LogiLLMModule[AgentDepsT, ActionResult]):
    """Structured action execution module."""

    def __init__(self, model: str = "openai:gpt-4"):
        super().__init__(model=model)
        self.tools = {}

    def register_action(
        self,
        func: Callable,
        *,
        action_type: ActionType,
        permissions: list[str] | None = None,
        timeout: float | None = None,
        **kwargs,
    ):
        """Register an action with metadata."""
        tool = LogiLLMTool(
            func=func,
            category=action_type.value,
            timeout=timeout,
            **kwargs,
        )
        tool.permissions = permissions or []
        self.agent.register_tool(tool)
        self.tools[tool.name] = tool

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
    ) -> ActionResult:
        """Execute a named action with parameters."""
        # Select tool based on action description
        tool_name = await self._select_tool(action)

        # Check permissions
        if not self._check_permissions(tool_name):
            raise PermissionError(f"Insufficient permissions for {tool_name}")

        # Execute with timeout
        result = await self._execute_with_timeout(
            self.tools[tool_name],
            params,
        )

        return ActionResult(
            action_type=self.tools[tool_name].category,
            tool_name=tool_name,
            parameters=params,
            result=result,
            metadata=self._collect_metadata(),
        )
```

#### 6. Toolset System

```python
from abc import ABC, abstractmethod
from logillm.tools.toolsets import AbstractToolset

class LogiLLMToolset(AbstractToolset[AgentDepsT], ABC):
    """Base toolset with LogiLLM enhancements."""

    @abstractmethod
    async def get_tools(
        self,
        ctx: LogiLLMRunContext[AgentDepsT],
    ) -> dict[str, LogiLLMTool[AgentDepsT]]:
        """Get available tools for this context."""

    async def filter_by_tags(
        self,
        tags: list[str],
        ctx: LogiLLMRunContext[AgentDepsT],
    ) -> dict[str, LogiLLMTool[AgentDepsT]]:
        """Filter tools by tags."""
        all_tools = await self.get_tools(ctx)
        return {
            name: tool
            for name, tool in all_tools.items()
            if any(tag in tool.tags for tag in tags)
        }

# Specialized toolsets
class ResearchToolset(LogiLLMToolset[AgentDepsT]):
    """Tools for research tasks."""

    async def get_tools(self, ctx):
        return {
            "web_search": self._web_search_tool(),
            "arxiv_search": self._arxiv_search_tool(),
            "wikipedia": self._wikipedia_tool(),
        }

class DataToolset(LogiLLMToolset[AgentDepsT]):
    """Tools for data processing."""

    async def get_tools(self, ctx):
        return {
            "sql_query": self._sql_query_tool(ctx.deps.database),
            "data_transform": self._transform_tool(),
            "visualize": self._visualization_tool(),
        }
```

#### 7. Tool Output Adapter Pipeline

```python
from typing import Any, Generic, TypeVar
from logillm.adapters import AdapterFormat, BaseAdapter, JSONAdapter, XMLAdapter
from logillm.core.types import OutputT

class ToolOutputProcessor(Generic[OutputT]):
    """Processes tool outputs through adapter pipeline."""

    def __init__(
        self,
        adapter_format: AdapterFormat = AdapterFormat.NATIVE,
        signature: type[Signature] | None = None,
    ):
        self.adapter_format = adapter_format
        self.signature = signature
        self.adapter = self._create_adapter()

    def _create_adapter(self) -> BaseAdapter:
        """Create appropriate adapter for output format."""
        if self.adapter_format == AdapterFormat.JSON:
            return JSONAdapter(signature=self.signature)
        elif self.adapter_format == AdapterFormat.XML:
            return XMLAdapter(signature=self.signature)
        elif self.adapter_format == AdapterFormat.MARKDOWN:
            from logillm.adapters import MarkdownAdapter
            return MarkdownAdapter(signature=self.signature)
        else:
            # Native format - no adaptation needed
            return None

    async def process_tool_output(
        self,
        tool_name: str,
        raw_output: Any,
        expected_type: type[OutputT] | None = None,
    ) -> OutputT:
        """Process tool output through adapter pipeline."""

        # Step 1: Validate raw output type
        if expected_type and not isinstance(raw_output, expected_type):
            # Attempt type coercion through adapter
            if self.adapter:
                raw_output = await self.adapter.coerce_type(raw_output, expected_type)

        # Step 2: Apply format adaptation
        if self.adapter:
            formatted_output = await self.adapter.format_output(raw_output)
        else:
            formatted_output = raw_output

        # Step 3: Apply signature validation if available
        if self.signature and hasattr(self.signature, "validate_output"):
            validated_output = self.signature.validate_output(formatted_output)
        else:
            validated_output = formatted_output

        # Step 4: Post-process for specific tool types
        final_output = await self._post_process_for_tool(
            tool_name,
            validated_output,
        )

        return final_output

    async def _post_process_for_tool(
        self,
        tool_name: str,
        output: Any,
    ) -> Any:
        """Apply tool-specific post-processing."""
        # Example: Convert search results to structured format
        if "search" in tool_name.lower():
            return await self._format_search_results(output)
        # Example: Format data query results
        elif "query" in tool_name.lower() or "sql" in tool_name.lower():
            return await self._format_query_results(output)
        # Default: pass through
        return output

    async def _format_search_results(self, results: Any) -> dict:
        """Format search tool results."""
        if isinstance(results, str):
            # Plain text results
            return {"results": [{"text": results}]}
        elif isinstance(results, list):
            # List of results
            return {"results": results}
        return results

    async def _format_query_results(self, results: Any) -> dict:
        """Format database query results."""
        if hasattr(results, "to_dict"):
            # Pandas DataFrame or similar
            return results.to_dict(orient="records")
        elif isinstance(results, list) and all(isinstance(r, tuple) for r in results):
            # List of tuples from SQL query
            return {"rows": [list(r) for r in results]}
        return results

# Integration with tool execution
class AdapterIntegratedTool(LogiLLMTool):
    """Tool with integrated output adaptation."""

    def __init__(
        self,
        *args,
        output_adapter: AdapterFormat = AdapterFormat.NATIVE,
        output_signature: type[Signature] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.output_processor = ToolOutputProcessor(
            adapter_format=output_adapter,
            signature=output_signature,
        )

    async def execute(
        self,
        args: dict[str, Any],
        ctx: RunContext,
    ) -> Any:
        """Execute tool and process output through adapter."""
        # Execute base tool
        raw_output = await super().execute(args, ctx)

        # Process through adapter pipeline
        processed_output = await self.output_processor.process_tool_output(
            tool_name=self.name,
            raw_output=raw_output,
            expected_type=self._get_expected_type(),
        )

        return processed_output

    def _get_expected_type(self) -> type | None:
        """Get expected output type from function signature."""
        import inspect
        sig = inspect.signature(self.func)
        if sig.return_annotation != inspect.Parameter.empty:
            return sig.return_annotation
        return None

# Tool output chaining with adapters
class ToolChain:
    """Chain multiple tools with adapter transformations."""

    def __init__(self):
        self.steps: list[tuple[LogiLLMTool, AdapterFormat]] = []

    def add_step(
        self,
        tool: LogiLLMTool,
        output_format: AdapterFormat = AdapterFormat.NATIVE,
    ):
        """Add a tool step with output format."""
        self.steps.append((tool, output_format))
        return self

    async def execute(
        self,
        initial_input: Any,
        ctx: RunContext,
    ) -> Any:
        """Execute tool chain with format transformations."""
        current_input = initial_input

        for tool, output_format in self.steps:
            # Create processor for this step
            processor = ToolOutputProcessor(adapter_format=output_format)

            # Execute tool
            raw_output = await tool.execute({"input": current_input}, ctx)

            # Process output
            current_input = await processor.process_tool_output(
                tool_name=tool.name,
                raw_output=raw_output,
            )

        return current_input

# Example: Tool with structured output
@tool(
    name="structured_search",
    output_adapter=AdapterFormat.JSON,
    output_signature=SearchResultSignature,
)
async def search_with_structure(query: str) -> list[dict]:
    """Search and return structured results."""
    raw_results = await perform_search(query)
    # Output will be automatically processed through JSON adapter
    # and validated against SearchResultSignature
    return raw_results
```

#### 8. MCP Integration

```python
from logillm.tools.mcp import MCPToolset
from mcp import ClientSession

class LogiLLMMCPToolset(MCPToolset):
    """MCP integration for external tools."""

    def __init__(
        self,
        server_command: list[str],
        *,
        tool_prefix: str | None = None,
        auto_approve: bool = False,
    ):
        super().__init__(
            server_command=server_command,
            tool_prefix=tool_prefix,
        )
        self.auto_approve = auto_approve

    async def call_tool(
        self,
        name: str,
        args: dict,
        ctx: RunContext,
        tool_def,
    ) -> Any:
        """Execute MCP tool with approval check."""
        # Check if approval needed
        if not self.auto_approve and tool_def.requires_approval:
            approved = await self._request_approval(name, args)
            if not approved:
                raise ApprovalDenied(f"Tool {name} execution denied")

        # Execute through MCP
        return await super().call_tool(name, args, ctx, tool_def)
```

#### 8. Tool Resolution and Persistence

```python
from typing import Any, Callable, Literal
from pydantic import BaseModel, Field, ConfigDict
from datetime import datetime, UTC
import hashlib
import json

class ToolReference(BaseModel):
    """Serializable tool reference for persistence and registry."""

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
        }
    )

    # Tool identity
    name: str
    version: str = "1.0"
    source: Literal["registry", "dotted", "mcp", "inline"] = "registry"

    # Tool specification
    spec: dict[str, Any] = Field(default_factory=dict)
    signature_hash: Optional[str] = None  # Hash of tool signature

    # Metadata
    description: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Runtime configuration
    requires_approval: bool = False
    timeout: Optional[int] = None
    retry_config: dict[str, Any] = Field(default_factory=dict)

    def resolve(self) -> Callable:
        """Resolve to actual tool function."""
        return ToolRegistry.resolve(self)

    def to_dict(self) -> dict:
        """Export as dict for serialization."""
        return self.model_dump(mode="json", exclude_none=True)

    @classmethod
    def from_callable(cls, func: Callable, source: str = "dotted") -> "ToolReference":
        """Create reference from callable function."""
        import inspect

        # Generate signature hash
        sig_str = str(inspect.signature(func))
        sig_hash = hashlib.sha256(sig_str.encode()).hexdigest()[:16]

        return cls(
            name=func.__name__,
            source=source,
            spec={
                "module": func.__module__,
                "qualname": func.__qualname__,
                "signature": sig_str
            },
            signature_hash=sig_hash,
            description=func.__doc__
        )

    def validate_compatibility(self, other: "ToolReference") -> bool:
        """Check if this reference is compatible with another."""
        # Same name and version
        if self.name != other.name:
            return False

        # Check signature compatibility if available
        if self.signature_hash and other.signature_hash:
            return self.signature_hash == other.signature_hash

        return True

    def save(self, path: Path):
        """Save tool reference to file."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "ToolReference":
        """Load tool reference from file."""
        return cls.model_validate_json(path.read_text())

class ToolRegistry:
    """Global tool registry with enhanced persistence support."""

    _registry: dict[str, ToolReference] = {}
    _factories: dict[str, Callable[[], Any]] = {}
    _instances: dict[str, Any] = {}  # Cached tool instances

    @classmethod
    def register(
        cls,
        name: str,
        factory: Callable[[], Any] = None,
        reference: ToolReference = None
    ):
        """Register a tool with optional factory and reference."""
        if reference:
            cls._registry[name] = reference

        if factory:
            cls._factories[name] = factory

        # If no reference provided, create one
        if not reference and factory:
            func = factory() if callable(factory) else factory
            cls._registry[name] = ToolReference.from_callable(func)

    @classmethod
    def resolve(cls, spec: str | dict | ToolReference) -> Any:
        """Resolve tool from various specification formats."""
        if isinstance(spec, ToolReference):
            return cls._resolve_reference(spec)

        if isinstance(spec, str):
            # Check registry first
            if spec in cls._registry:
                return cls._resolve_reference(cls._registry[spec])

            # Try factory
            if spec in cls._factories:
                # Cache instance
                if spec not in cls._instances:
                    cls._instances[spec] = cls._factories[spec]()
                return cls._instances[spec]

            # Try dotted path import
            return import_string(spec)

        elif isinstance(spec, dict):
            # Convert to ToolReference
            ref = ToolReference.model_validate(spec)
            return cls._resolve_reference(ref)

        raise ValueError(f"Cannot resolve tool spec: {spec}")

    @classmethod
    def _resolve_reference(cls, ref: ToolReference) -> Any:
        """Resolve a ToolReference to actual tool."""
        if ref.source == "registry":
            if ref.name in cls._factories:
                return cls._factories[ref.name]()
            raise ValueError(f"Tool {ref.name} not in registry")

        elif ref.source == "dotted":
            path = ref.spec.get("dotted") or f"{ref.spec['module']}.{ref.spec['qualname']}"
            return import_string(path)

        elif ref.source == "mcp":
            return MCPToolset(**ref.spec)

        elif ref.source == "inline":
            # For inline/lambda tools stored in spec
            import pickle
            import base64
            tool_bytes = base64.b64decode(ref.spec["data"])
            return pickle.loads(tool_bytes)

        raise ValueError(f"Unknown source: {ref.source}")

    @classmethod
    def serialize_tool(cls, tool: Any) -> ToolReference:
        """Serialize tool to reference for persistence."""
        # Check if already registered
        for name, ref in cls._registry.items():
            if name in cls._factories and cls._factories[name]() == tool:
                return ref

        # Create new reference
        if hasattr(tool, "__module__") and hasattr(tool, "__name__"):
            return ToolReference.from_callable(tool)

        # For unserializable tools, store inline (with warning)
        import pickle
        import base64
        tool_bytes = pickle.dumps(tool)
        return ToolReference(
            name=getattr(tool, "__name__", "anonymous"),
            source="inline",
            spec={"data": base64.b64encode(tool_bytes).decode("utf-8")}
        )

    @classmethod
    def export_registry(cls, path: Path):
        """Export entire registry to file."""
        data = {
            name: ref.to_dict()
            for name, ref in cls._registry.items()
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def import_registry(cls, path: Path):
        """Import registry from file."""
        data = json.loads(path.read_text())
        for name, ref_dict in data.items():
            ref = ToolReference.model_validate(ref_dict)
            cls._registry[name] = ref
```

### API Design

#### Core Tool API

```python
from logillm.tools import Tool, tool

# Function decorator
@tool(name="calculator", tags=["math"], category="computation")
def calculate(expression: str) -> float:
    """Evaluate a mathematical expression."""
    return eval_safe(expression)

# Class-based tool
class WebSearchTool(Tool):
    def __init__(self, api_key: str):
        super().__init__(
            func=self.search,
            name="web_search",
            description="Search the web",
        )
        self.api_key = api_key

    async def search(self, query: str) -> str:
        # Implementation
        pass
```

#### Agent Integration API

```python
from logillm import Agent
from logillm.tools import Tool, ResearchToolset

# Create agent with tools
agent = Agent(
    "openai:gpt-4",
    tools=[calculate, web_search],
    deps_type=MyDeps,
)

# Register toolset
agent.register_toolset(ResearchToolset())

# Use in module
from logillm.modules import Predict

predict = Predict(
    "question: str -> answer: str",
    tools=agent.tools,
)
```

#### ReAct API

```python
from logillm.modules import ReAct

react = ReAct(
    "question: str -> answer: str",
    tools=[search_tool, calculator, database],
    max_iters=10,
)

result = await react(question="What is the population of Tokyo?")
print(result.answer)  # Extracted from trajectory
print(react.trajectory)  # Full reasoning trace
```

#### Act Module API

```python
from logillm.modules import Act
from logillm.tools import ActionType

act = Act()

# Register actions
act.register_action(
    send_email,
    action_type=ActionType.EXTERNAL_COMMAND,
    permissions=["email:send"],
    timeout=30.0,
)

act.register_action(
    query_database,
    action_type=ActionType.DATABASE_OPERATION,
    permissions=["db:read"],
)

# Execute action
result = await act.execute_action(
    "Send an email to john@example.com",
    {"to": "john@example.com", "subject": "Hello", "body": "..."},
)
```

### Integration Examples

#### Example 1: Research Agent with Tools

```python
from logillm import Agent
from logillm.tools import ResearchToolset, DataToolset
from logillm.modules import ReAct

class ResearchAgent(Agent):
    def __init__(self):
        super().__init__(
            "openai:gpt-4",
            deps_type=ResearchDeps,
        )

        # Add research tools
        self.register_toolset(ResearchToolset())
        self.register_toolset(DataToolset())

        # Create ReAct module
        self.reactor = ReAct(
            "topic: str -> report: str",
            tools=self.tools,
            max_iters=15,
        )

    async def research(self, topic: str) -> str:
        """Research a topic using tools."""
        result = await self.reactor(topic=topic)
        return result.report
```

#### Example 2: API Integration with Act

```python
from logillm.modules import Act
from logillm.tools import ActionType

class APIClient(Act):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url

        # Register API actions
        self.register_action(
            self._get_request,
            action_type=ActionType.API_CALL,
            name="api_get",
        )

        self.register_action(
            self._post_request,
            action_type=ActionType.API_CALL,
            name="api_post",
        )

    async def call_api(self, description: str, data: dict = None):
        """Call API based on natural language description."""
        return await self.execute_action(description, data or {})
```

#### Example 3: MCP Server Integration

```python
from logillm.tools.mcp import MCPToolset
from logillm import Agent

# Connect to MCP server
mcp_tools = MCPToolset(
    server_command=["python", "-m", "my_mcp_server"],
    tool_prefix="mcp_",
    auto_approve=False,
)

# Create agent with MCP tools
agent = Agent(
    "anthropic:claude-3",
    tools=[mcp_tools],
)

# Tools are dynamically loaded from MCP server
result = await agent.run("Use the MCP tools to analyze this data")
```

### Error Handling and Circuit Breakers

#### Circuit Breaker Pattern

```python
from enum import Enum
from typing import Any, Callable
from datetime import datetime, timedelta
from logillm.exceptions.tools import ToolCircuitOpenError

class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject calls
    HALF_OPEN = "half_open"  # Testing recovery

class ToolCircuitBreaker:
    """Circuit breaker for tool reliability."""

    def __init__(
        self,
        tool_name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        half_open_attempts: int = 3,
    ):
        self.tool_name = tool_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_attempts = half_open_attempts

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time: datetime | None = None
        self.half_open_successes = 0

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function through circuit breaker."""
        if self.state == CircuitState.OPEN:
            # Check if recovery timeout has passed
            if self._should_attempt_recovery():
                self.state = CircuitState.HALF_OPEN
                self.half_open_successes = 0
            else:
                raise ToolCircuitOpenError(
                    f"Circuit breaker is open for {self.tool_name}",
                    recovery_time=self._time_until_recovery(),
                )

        try:
            # Execute the tool
            result = func(*args, **kwargs)

            # Handle success
            if self.state == CircuitState.HALF_OPEN:
                self.half_open_successes += 1
                if self.half_open_successes >= self.half_open_attempts:
                    self._close_circuit()
            elif self.state == CircuitState.CLOSED:
                self.failure_count = max(0, self.failure_count - 1)

            return result

        except Exception as e:
            self._record_failure()
            raise

    def _record_failure(self):
        """Record a failure and potentially open circuit."""
        self.failure_count += 1
        self.last_failure_time = datetime.now()

        if self.state == CircuitState.HALF_OPEN:
            # Failure in half-open state reopens immediately
            self._open_circuit()
        elif self.failure_count >= self.failure_threshold:
            self._open_circuit()

    def _open_circuit(self):
        """Open the circuit breaker."""
        self.state = CircuitState.OPEN
        logger.warning(f"Circuit breaker opened for {self.tool_name}")
        # Emit event for monitoring
        CallbackManager.emit(ToolCircuitBreakerTripped(
            tool_name=self.tool_name,
            failure_count=self.failure_count,
            recovery_timeout=self.recovery_timeout,
        ))

    def _close_circuit(self):
        """Close the circuit breaker."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        logger.info(f"Circuit breaker closed for {self.tool_name}")

    def _should_attempt_recovery(self) -> bool:
        """Check if enough time has passed to attempt recovery."""
        if not self.last_failure_time:
            return True
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return elapsed >= self.recovery_timeout

    def _time_until_recovery(self) -> float:
        """Time remaining until recovery attempt."""
        if not self.last_failure_time:
            return 0.0
        elapsed = (datetime.now() - self.last_failure_time).total_seconds()
        return max(0.0, self.recovery_timeout - elapsed)
```

#### Enhanced Exception Integration

```python
from logillm.exceptions.base import LogiLLMError
from logillm.exceptions.runtime import RetryableError, NonRetryableError
from logillm.exceptions.validation import ProgressiveValidationError

class ToolException(LogiLLMError):
    """Base exception for tool-related errors."""
    tool_name: str
    correlation_id: str | None = None

class ToolValidationError(ToolException, ProgressiveValidationError):
    """Tool argument validation failed."""
    validation_errors: dict[str, Any]
    provided_args: dict[str, Any]

    def get_retry_prompt(self) -> str:
        """Generate retry prompt for the model."""
        return f"""Tool argument validation failed for {self.tool_name}.
Errors: {self.validation_errors}
Please provide valid arguments matching the schema."""

class ToolExecutionError(ToolException, RetryableError):
    """Tool execution failed but can be retried."""
    error_type: str
    retry_count: int = 0
    max_retries: int = 3

    def should_retry(self) -> bool:
        """Check if tool should be retried."""
        return self.retry_count < self.max_retries

class ToolTimeout(ToolException, RetryableError):
    """Tool execution timed out."""
    timeout: float
    execution_time: float

class ToolCircuitOpenError(ToolException, NonRetryableError):
    """Circuit breaker is open for this tool."""
    recovery_time: float

    def get_fallback_message(self) -> str:
        """Provide fallback guidance."""
        return f"Tool {self.tool_name} is temporarily unavailable. Recovery in {self.recovery_time:.0f}s."

class ToolNotFoundError(ToolException, NonRetryableError):
    """Requested tool doesn't exist."""
    available_tools: list[str]

    def get_suggestion(self) -> str:
        """Suggest alternative tools."""
        if not self.available_tools:
            return "No tools are currently available."
        similar = self._find_similar_tools()
        return f"Did you mean: {', '.join(similar[:3])}?"

class ApprovalRequired(ToolException):
    """Tool requires human approval."""
    args: dict[str, Any]
    reason: str | None = None

class ApprovalDenied(ToolException, NonRetryableError):
    """Tool execution was denied by user."""
    pass

# Integration with retry mechanisms
class ToolRetryHandler:
    """Handles tool retry logic with progressive backoff."""

    def __init__(self, config: ToolConfig):
        self.config = config
        self.retry_delays = [1.0, 2.0, 4.0, 8.0, 16.0]  # Exponential backoff

    async def execute_with_retry(
        self,
        tool: LogiLLMTool,
        args: dict[str, Any],
        ctx: RunContext,
    ) -> Any:
        """Execute tool with retry logic."""
        last_error = None
        retry_count = 0

        while retry_count <= tool.max_retries:
            try:
                # Check circuit breaker
                if tool.circuit_breaker:
                    return await tool.circuit_breaker.call(
                        tool.execute, args, ctx
                    )
                else:
                    return await tool.execute(args, ctx)

            except ToolValidationError as e:
                # Validation errors don't retry
                raise

            except ToolCircuitOpenError as e:
                # Circuit open, don't retry
                raise

            except ToolTimeout as e:
                # Timeout can retry with adjusted timeout
                e.retry_count = retry_count
                if not e.should_retry():
                    raise
                last_error = e
                retry_count += 1
                await self._wait_before_retry(retry_count)
                # Adjust timeout for retry
                tool.timeout = tool.timeout * 1.5 if tool.timeout else None

            except ToolExecutionError as e:
                # Execution errors can retry
                e.retry_count = retry_count
                if not e.should_retry():
                    raise
                last_error = e
                retry_count += 1
                await self._wait_before_retry(retry_count)

            except Exception as e:
                # Unexpected errors - wrap and retry if allowed
                wrapped = ToolExecutionError(
                    tool_name=tool.name,
                    error_type=type(e).__name__,
                    retry_count=retry_count,
                    max_retries=tool.max_retries,
                    message=str(e),
                )
                if not wrapped.should_retry():
                    raise wrapped from e
                last_error = wrapped
                retry_count += 1
                await self._wait_before_retry(retry_count)

        # Max retries exceeded
        if last_error:
            raise last_error

    async def _wait_before_retry(self, retry_count: int):
        """Wait with exponential backoff."""
        delay = self.retry_delays[min(retry_count - 1, len(self.retry_delays) - 1)]
        await asyncio.sleep(delay)
```

### Error Handling Usage

```python
from logillm.exceptions.tools import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
    ApprovalRequired,
    ToolTimeout,
)

try:
    result = await agent.run_with_tools(prompt)
except ToolNotFoundError as e:
    # Tool doesn't exist
    logger.error(f"Tool not found: {e.tool_name}")
except ToolValidationError as e:
    # Invalid arguments
    logger.error(f"Invalid args for {e.tool_name}: {e.validation_errors}")
except ToolTimeout as e:
    # Tool execution timeout
    logger.error(f"Tool {e.tool_name} timed out after {e.timeout}s")
except ApprovalRequired as e:
    # Human approval needed
    approval = await request_human_approval(e.tool_name, e.args)
    if approval:
        result = await agent.retry_with_approval(e.tool_name)
```

## Component Integration Summary

### Integration Matrix

| Component | Integration Points | Key Classes/Methods |
|-----------|-------------------|-------------------|
| **Configuration (01)** | ToolConfig, environment profiles, ConfigManager | `ConfigManager.get_tool_config()` |
| **Logging (02)** | Tool events, callbacks, correlation IDs | `ToolCallStarted`, `ToolCallCompleted`, `ToolCallFailed` |
| **Exceptions (03)** | Tool exceptions, retry logic, circuit breakers | `ToolExecutionError`, `ToolCircuitOpenError` |
| **Providers (04)** | Tool execution through providers, function calling | Provider's `predict()` with tools parameter |
| **Signatures (05)** | Tool parameter/output validation | `Signature.validate_output()` |
| **Agents/Modules (06)** | Tool registration, RunContext injection | `Agent.tool`, `LogiLLMModule` base |
| **Adapters (07)** | Tool output processing, format conversion | `ToolOutputProcessor`, `AdapterIntegratedTool` |

### Critical Integration Flows

#### 1. Tool Registration Flow
```python
# Configuration loads defaults
config = ConfigManager.get_tool_config("my_tool")
# Tool created with config
tool = LogiLLMTool(func, config=config)
# Registered with agent
agent.register_tool(tool)
# Events emitted on registration
CallbackManager.emit(ToolRegistered(tool.name))
```

#### 2. Tool Execution Flow
```python
# Start: Agent receives request
# 1. Emit ToolCallStarted event
# 2. Validate through Signature system
# 3. Check circuit breaker state
# 4. Execute via Provider with RunContext
# 5. Process output through Adapter pipeline
# 6. Emit ToolCallCompleted or ToolCallFailed
# 7. Update circuit breaker state
# 8. Return processed output
```

#### 3. Error Handling Flow
```python
try:
    # Tool execution with circuit breaker
    result = await circuit_breaker.call(tool.execute, args)
except ToolValidationError as e:
    # Progressive validation from Signature
    retry_prompt = e.get_retry_prompt()
except ToolCircuitOpenError as e:
    # Circuit breaker tripped
    fallback = e.get_fallback_message()
except ToolExecutionError as e:
    # Retryable error with backoff
    if e.should_retry():
        await retry_handler.execute_with_retry(tool, args, ctx)
```

#### 4. Tool Output Processing Flow
```python
# Raw output from tool
raw = await tool.execute(args)
# Process through adapter based on format
if tool.output_adapter == AdapterFormat.JSON:
    processed = await JSONAdapter.format_output(raw)
# Validate against signature
validated = signature.validate_output(processed)
# Return to agent/module
return validated
```

### Implementation Dependencies

1. **Must implement first**: Configuration, Exceptions base
2. **Core tool system**: LogiLLMTool, ToolRegistry, base toolsets
3. **Integration layers**: Events, Circuit breakers, Output processors
4. **Advanced features**: MCP, Tool chains, Approval workflows

## Implementation Plan

### Phase 1: Core Infrastructure (Week 1)
1. Implement `LogiLLMTool` wrapper around pydantic-ai Tool
2. Set up `ToolRegistry` for persistence and resolution
3. Create base `LogiLLMToolset` abstraction
4. Integrate with `LogiLLMRunContext`

### Phase 2: Registration Patterns (Week 1)
1. Implement decorator-based registration
2. Add explicit registration methods
3. Support toolset composition
4. Add tool categorization and tagging

### Phase 3: ReAct Pattern (Week 2)
1. Port ReAct implementation from v4
2. Integrate with pydantic-ai agents
3. Add trajectory management
4. Implement extraction patterns

### Phase 4: Act Module (Week 2)
1. Create Act module with action types
2. Implement permission system
3. Add timeout controls
4. Build result tracking

### Phase 5: External Integration (Week 3)
1. Implement MCP toolset
2. Add LangChain tool converter
3. Support provider-native tools
4. Create example toolsets

### Phase 6: Advanced Features (Week 3)
1. Add deferred execution support
2. Implement approval workflows
3. Add tool middleware
4. Create tool discovery utilities

## Testing Strategy

### Unit Tests
- Tool creation and schema generation
- Argument validation and type coercion
- Registry operations and resolution
- Toolset filtering and composition

### Integration Tests
- End-to-end tool execution
- ReAct pattern workflows
- Act module action execution
- MCP server communication
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### Performance Tests
- Tool registration speed
- Schema generation caching
- Concurrent tool execution
- Large trajectory handling

## Migration Guide

### From Pydantic-AI

```python
# Pydantic-AI
from pydantic_ai import Agent

agent = Agent(model)
@agent.tool
def my_tool(ctx, arg: str): ...

# LogiLLM v5
from logillm import Agent

agent = Agent(model)
@agent.tool
def my_tool(ctx, arg: str): ...  # Same decorator API!
```

## Conclusion

This enhanced design provides a comprehensive tools and function calling system for LogiLLM v5 that:

1. **Leverages pydantic-ai's foundation** while preserving LogiLLM's unique patterns (ReAct, Act module)
2. **Integrates seamlessly** with all other LogiLLM components:
   - Configuration management for environment-specific tool settings
   - Event-driven logging with tool-specific callbacks
   - Progressive validation and circuit breaker patterns from the exception system
   - Provider abstraction for tool execution
   - Signature validation for parameters and outputs
   - Agent/module registration with dependency injection
   - Adapter pipeline for output format processing

3. **Provides production-ready features**:
   - Circuit breakers for reliability
   - Exponential backoff retry logic
   - Comprehensive error handling
   - OpenTelemetry tracing
   - Tool output adaptation

4. **Maintains excellent developer experience**:
   - Multiple registration patterns (decorators, explicit, toolsets)
   - Type-safe throughout with generics
   - Clear migration path from pydantic-ai (where applicable)
   - Intuitive Pythonic API

The design is now implementation-ready with all integration points clearly specified. The component interactions are well-defined, ensuring smooth development and maintainability.
