"""
LogiLLM v3 Core Types

Core type definitions, enums, and data classes for LogiLLM v3.
Designed for forward-compatibility with pydantic-ai while maintaining
LogiLLM's signature-based approach.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, TypeVar, Union

# Python 3.10+ type alias support
if sys.version_info >= (3, 10):
    from typing import TypeAlias
else:
    from typing_extensions import TypeAlias

# Forward compatibility - pydantic-ai types will be imported later
# from pydantic_ai import Agent as PydanticAgent, RunContext
# from pydantic import BaseModel

# ============================================================================
# Type Aliases
# ============================================================================

FieldValue: TypeAlias = Union[str, int, float, bool, list[Any], dict[str, Any], None]
"""Type alias for field values in signatures."""

Configuration: TypeAlias = dict[str, Any]
"""Type alias for configuration dictionaries."""

Metadata: TypeAlias = dict[str, Any]
"""Type alias for metadata dictionaries."""

# Type variables
T = TypeVar("T")
"""Generic type variable."""

# Forward compatibility type variables (will be properly typed later)
AgentType = TypeVar("AgentType")
"""Type variable for pydantic-ai Agent types."""

# ============================================================================
# Core Enums
# ============================================================================


class FieldType(Enum):
    """Types of fields in signatures."""

    INPUT = "input"
    OUTPUT = "output"
    CONTEXT = "context"  # For dependency injection/context
    TOOL_RESULT = "tool_result"  # For tool call results


class ModuleState(Enum):
    """States of module execution."""

    IDLE = "idle"
    INITIALIZING = "initializing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    OPTIMIZING = "optimizing"


class OptimizationStrategy(Enum):
    """Available optimization strategies with clear, descriptive names.

    LogiLLM avoids academic jargon in favor of clear descriptions of what
    each optimization strategy actually does.
    """

    NONE = "none"  # No optimization

    # Example/Demo Selection
    FEW_SHOT_SELECTION = "few_shot_selection"  # Select best few-shot examples
    EXAMPLE_BOOTSTRAPPING = "example_bootstrapping"  # Bootstrap examples from data

    # Prompt Optimization
    INSTRUCTION_TUNING = "instruction_tuning"  # Optimize instruction text
    PROMPT_TEMPLATE = "prompt_template"  # Optimize prompt template structure
    OUTPUT_FORMAT = "output_format"  # Optimize output format/structure

    # Search Strategies
    RANDOM_SEARCH = "random_search"  # Random exploration of prompt space
    GRID_SEARCH = "grid_search"  # Systematic grid search
    BAYESIAN_SEARCH = "bayesian_search"  # Bayesian optimization

    # Advanced Strategies
    SELF_REFLECTION = "self_reflection"  # Use self-critique to improve
    CO_OPTIMIZATION = "co_optimization"  # Optimize multiple components together
    ENSEMBLE = "ensemble"  # Combine multiple optimization strategies

    # Parameter Tuning
    HYPERPARAMETER_TUNING = "hyperparameter_tuning"  # Tune model hyperparameters


class MutationKind(Enum):
    """Types of mutations during optimization."""

    PARAMETER = "parameter"  # Change hyperparameters (temperature, etc.)
    PROMPT = "prompt"  # Change prompt text/template
    DEMO = "demo"  # Change few-shot examples
    FORMAT = "format"  # Change output format


class ProviderType(Enum):
    """Types of LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    GROQ = "groq"
    MOCK = "mock"
    CUSTOM = "custom"


class AdapterFormat(Enum):
    """Format types for adapters."""

    JSON = "json"
    XML = "xml"
    CHAT = "chat"
    TEXT = "text"
    MARKDOWN = "markdown"
    YAML = "yaml"


class ExecutionMode(Enum):
    """Execution modes for modules."""

    SYNC = "sync"
    ASYNC = "async"
    BATCH = "batch"
    STREAM = "stream"


class StructuredOutputMode(Enum):
    """Modes for generating structured output."""

    TOOL = "tool"  # Use pydantic-ai tools for structured output
    NATIVE = "native"  # Use provider's native structured output (e.g., OpenAI response_format)
    PROMPTED = "prompted"  # Use prompt-based structured output instructions


# ============================================================================
# Core Data Classes
# ============================================================================


@dataclass
class Usage:
    """Token usage and cost tracking."""

    # Token counts
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    # Cost tracking (in USD)
    prompt_cost: float = 0.0
    completion_cost: float = 0.0
    total_cost: float = 0.0

    # Timing
    latency_ms: int | None = None

    # Model info
    model: str | None = None
    provider: str | None = None

    def __add__(self, other: Usage) -> Usage:
        """Add two Usage instances together."""
        if not isinstance(other, Usage):
            return NotImplemented

        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            prompt_cost=self.prompt_cost + other.prompt_cost,
            completion_cost=self.completion_cost + other.completion_cost,
            total_cost=self.total_cost + other.total_cost,
            latency_ms=None,  # Don't sum latency
            model=self.model or other.model,
            provider=self.provider or other.provider,
        )


@dataclass
class ExecutionTrace:
    """Execution trace information for debugging and optimization."""

    # Basic execution info
    module_name: str
    signature_name: str
    start_time: datetime
    end_time: datetime | None = None

    # Execution state
    state: ModuleState = ModuleState.IDLE
    success: bool = False
    error: str | None = None

    # I/O tracking
    inputs: dict[str, FieldValue] = field(default_factory=dict)
    outputs: dict[str, FieldValue] = field(default_factory=dict)

    # Performance metrics
    usage: Usage = field(default_factory=Usage)

    # Additional metadata
    metadata: Metadata = field(default_factory=dict)

    @property
    def duration_ms(self) -> int | None:
        """Calculate execution duration in milliseconds."""
        if self.end_time and self.start_time:
            delta = self.end_time - self.start_time
            return int(delta.total_seconds() * 1000)
        return None


@dataclass
class ModelInfo:
    """Information about a model and its capabilities."""

    # Basic model info
    provider: ProviderType
    model_name: str
    model_family: str | None = None

    # Capabilities
    supports_tools: bool = False
    supports_streaming: bool = False
    supports_vision: bool = False
    supports_system_message: bool = True

    # Limits
    max_tokens: int | None = None
    max_context_length: int | None = None

    # Pricing (per 1M tokens)
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None

    # Additional metadata
    metadata: Metadata = field(default_factory=dict)


@dataclass
class FieldSpec:
    """Specification for a field in a signature."""

    # Basic field info
    name: str
    field_type: FieldType
    python_type: type = str

    # Validation and constraints
    description: str | None = None
    required: bool = True
    default: FieldValue | None = None

    # Examples and hints
    example: str | None = None
    format_hint: str | None = None

    # Additional constraints
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None

    # Metadata
    metadata: Metadata = field(default_factory=dict)


@dataclass
class SignatureInfo:
    """Information about a signature's structure and behavior."""

    # Basic info
    name: str
    description: str | None = None
    instructions: str | None = None

    # Fields
    input_fields: dict[str, FieldSpec] = field(default_factory=dict)
    output_fields: dict[str, FieldSpec] = field(default_factory=dict)
    context_fields: dict[str, FieldSpec] = field(default_factory=dict)

    # Behavior configuration
    adapter_format: AdapterFormat = AdapterFormat.JSON
    execution_mode: ExecutionMode = ExecutionMode.ASYNC

    # Optimization settings
    optimization_strategy: OptimizationStrategy = OptimizationStrategy.NONE
    cache_enabled: bool = True

    # Additional metadata
    metadata: Metadata = field(default_factory=dict)

    @property
    def all_fields(self) -> dict[str, FieldSpec]:
        """Get all fields combined."""
        return {
            **self.input_fields,
            **self.output_fields,
            **self.context_fields,
        }


@dataclass
class Prediction:
    """Result of a module execution, integrated with pydantic-ai."""

    # Core outputs
    outputs: dict[str, FieldValue] = field(default_factory=dict)

    # Execution metadata
    success: bool = True
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    trace: ExecutionTrace | None = None

    # Additional context
    metadata: Metadata = field(default_factory=dict)
    # Optional list of completions when multiple samples are produced
    completions: list[dict[str, FieldValue]] | None = None

    # Forward compatibility with pydantic-ai (will be properly typed later)
    agent_result: Any | None = None  # Will be pydantic-ai result
    run_context: Any | None = None  # Will be pydantic-ai RunContext
    messages: list[dict[str, Any]] | None = None

    def get_output(self, field_name: str, default: Any = None) -> Any:
        """Get a specific output field value."""
        return self.outputs.get(field_name, default)

    def set_output(self, field_name: str, value: FieldValue) -> None:
        """Set a specific output field value."""
        self.outputs[field_name] = value

    def update_outputs(self, outputs: dict[str, FieldValue]) -> None:
        """Update multiple output fields at once."""
        self.outputs.update(outputs)

    def __getattr__(self, name: str) -> Any:
        """Allow attribute access to output fields for convenience."""
        if name in self.outputs:
            return self.outputs[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def with_error(self, error_message: str) -> Prediction:
        """Create a failed prediction with error message."""
        return Prediction(
            success=False,
            error=error_message,
            usage=self.usage,
            trace=self.trace,
            metadata=self.metadata,
            completions=self.completions,
        )


# ============================================================================
# Streaming Support Types
# ============================================================================


@dataclass
class StreamedPrediction:
    """
    Wrapper for streaming predictions with incremental result accumulation.

    Provides an AsyncIterator interface over Prediction objects with
    real-time validation, usage tracking, and error recovery.
    """

    # Core streaming data
    stream_id: str
    signature_name: str
    total_predictions: int = 0
    is_complete: bool = False

    # Accumulation state
    latest_prediction: Prediction | None = None
    accumulated_outputs: dict[str, FieldValue] = field(default_factory=dict)
    accumulated_usage: Usage = field(default_factory=Usage)

    # Streaming metadata
    start_time: datetime | None = None
    completion_time: datetime | None = None
    chunk_count: int = 0
    validation_failures: int = 0

    # Error tracking
    errors: list[str] = field(default_factory=list)
    last_error: str | None = None
    recovery_attempts: int = 0

    # Performance stats
    bytes_processed: int = 0
    average_chunk_size: float = 0.0
    processing_rate_chunks_per_sec: float = 0.0

    # Configuration
    enable_validation: bool = True
    buffer_partial_results: bool = True

    def add_prediction(self, prediction: Prediction) -> None:
        """Add a new prediction to the stream."""
        self.total_predictions += 1
        self.latest_prediction = prediction

        # Update accumulation
        if prediction.success and prediction.outputs:
            self.accumulated_outputs.update(prediction.outputs)

        # Add usage
        self.accumulated_usage += prediction.usage

        # Update metadata
        if prediction.metadata:
            chunk_size = prediction.metadata.get("chunk_size", 0)
            if chunk_size:
                self.bytes_processed += chunk_size
                self.chunk_count += 1
                self._update_processing_stats()

        # Track errors
        if not prediction.success and prediction.error:
            self.errors.append(prediction.error)
            self.last_error = prediction.error

        # Check completion
        is_final = prediction.metadata.get("is_final", False) if prediction.metadata else False
        if is_final:
            self.is_complete = True
            self.completion_time = datetime.now(timezone.utc)

    def get_final_prediction(self) -> Prediction:
        """Get the final consolidated prediction."""
        if not self.is_complete and self.latest_prediction:
            # Use latest prediction if not explicitly complete
            final = self.latest_prediction
        elif self.latest_prediction:
            final = self.latest_prediction
        else:
            # Create empty prediction
            final = Prediction()

        # Update with accumulated data
        final.outputs = self.accumulated_outputs.copy()
        final.usage = self.accumulated_usage

        # Add streaming metadata
        final.metadata = final.metadata or {}
        final.metadata.update(
            {
                "streamed_prediction": True,
                "stream_id": self.stream_id,
                "total_predictions": self.total_predictions,
                "chunk_count": self.chunk_count,
                "bytes_processed": self.bytes_processed,
                "validation_failures": self.validation_failures,
                "recovery_attempts": self.recovery_attempts,
                "processing_stats": self.get_processing_stats(),
            }
        )

        return final

    def get_processing_stats(self) -> dict[str, Any]:
        """Get processing performance statistics."""
        now = datetime.now(timezone.utc)
        duration = 0.0

        if self.start_time:
            duration = (now - self.start_time).total_seconds()

        return {
            "duration_seconds": duration,
            "total_predictions": self.total_predictions,
            "chunk_count": self.chunk_count,
            "bytes_processed": self.bytes_processed,
            "average_chunk_size": self.average_chunk_size,
            "chunks_per_second": self.processing_rate_chunks_per_sec,
            "bytes_per_second": self.bytes_processed / duration if duration > 0 else 0,
            "error_rate": len(self.errors) / max(self.total_predictions, 1),
            "is_complete": self.is_complete,
        }

    def _update_processing_stats(self) -> None:
        """Update processing rate statistics."""
        if self.chunk_count > 0:
            self.average_chunk_size = self.bytes_processed / self.chunk_count

        if self.start_time:
            duration = (datetime.now(timezone.utc) - self.start_time).total_seconds()
            if duration > 0:
                self.processing_rate_chunks_per_sec = self.chunk_count / duration

    def has_errors(self) -> bool:
        """Check if the stream has encountered errors."""
        return len(self.errors) > 0

    def get_completion_percentage(self) -> float:
        """Estimate completion percentage (heuristic)."""
        if self.is_complete:
            return 100.0

        # Heuristic based on accumulated outputs vs expected
        # This is approximate and could be improved with signature field analysis
        if self.accumulated_outputs:
            return min(
                95.0, len(self.accumulated_outputs) * 25.0
            )  # Cap at 95% until truly complete
        elif self.total_predictions > 0:
            return min(50.0, self.total_predictions * 10.0)  # Some progress
        else:
            return 0.0


# ============================================================================
# Integration Support Classes
# ============================================================================


@dataclass
class PydanticAIIntegration:
    """Configuration for pydantic-ai integration (forward compatibility)."""

    # Agent configuration
    agent_model: str | None = None
    system_prompt: str | None = None
    result_type: type | None = None

    # Tool configuration
    tools: list[Any] = field(default_factory=list)  # Will be List[Tool]
    tool_choice: str | None = None

    # Execution configuration
    retries: int = 3
    timeout: float | None = None
    temperature: float | None = None
    max_tokens: int | None = None

    # Context and dependencies
    deps: Any | None = None  # Will be dependency injection context

    # Additional configuration
    metadata: Metadata = field(default_factory=dict)


@dataclass
class OptimizationConfig:
    """Configuration for optimization strategies.

    Provides clear, jargon-free configuration options for each
    optimization strategy.
    """

    # Strategy selection
    strategy: OptimizationStrategy = OptimizationStrategy.NONE

    # Common parameters
    max_iterations: int = 10
    convergence_threshold: float = 0.01
    early_stopping: bool = True
    patience: int = 3  # Rounds without improvement before stopping

    # Evaluation configuration
    eval_metric: str = "accuracy"
    eval_dataset_size: int | None = None
    cross_validation_folds: int = 3

    # Strategy-specific parameters (clear names!)
    # For FEW_SHOT_SELECTION / EXAMPLE_BOOTSTRAPPING
    n_examples: int = 5  # Number of examples to select
    example_selection_method: str = "similarity"  # similarity, diversity, random

    # For INSTRUCTION_TUNING / PROMPT_TEMPLATE
    n_prompt_variations: int = 5  # Number of variations to try
    prompt_mutation_rate: float = 0.3  # How much to change prompts

    # For OUTPUT_FORMAT
    format_options: list[str] = field(default_factory=lambda: ["json", "text", "markdown"])

    # For search strategies (RANDOM_SEARCH, GRID_SEARCH, BAYESIAN_SEARCH)
    search_space_size: int = 20  # Number of candidates to explore
    search_budget: float | None = None  # Max cost/time for search

    # For SELF_REFLECTION
    reflection_rounds: int = 3  # Number of self-critique rounds
    reflection_temperature: float = 0.7  # Temperature for reflection

    # For CO_OPTIMIZATION / ENSEMBLE
    n_parallel_optimizers: int = 3  # Number of optimizers to run
    combination_method: str = "weighted"  # weighted, voting, best

    # Budget constraints
    max_cost: float | None = None
    max_time_minutes: int | None = None

    # Strategy-specific configuration
    strategy_config: Configuration = field(default_factory=dict)

    # Results tracking
    track_intermediate: bool = True
    save_checkpoints: bool = False

    # Additional metadata
    metadata: Metadata = field(default_factory=dict)


# ============================================================================
# Utility Functions
# ============================================================================


def create_field_spec(
    name: str,
    field_type: FieldType,
    python_type: type = str,
    *,
    description: str | None = None,
    required: bool = True,
    default: FieldValue | None = None,
    example: str | None = None,
    **kwargs: Any,
) -> FieldSpec:
    """Create a FieldSpec with convenient defaults."""
    return FieldSpec(
        name=name,
        field_type=field_type,
        python_type=python_type,
        description=description,
        required=required,
        default=default,
        example=example,
        metadata=kwargs,
    )


def create_model_info(provider: str | ProviderType, model_name: str, **kwargs: Any) -> ModelInfo:
    """Create a ModelInfo with convenient defaults."""
    if isinstance(provider, str):
        provider = ProviderType(provider.lower())

    return ModelInfo(
        provider=provider,
        model_name=model_name,
        **kwargs,
    )


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    # Type aliases
    "FieldValue",
    "Configuration",
    "Metadata",
    "T",
    "AgentType",
    # Enums
    "FieldType",
    "ModuleState",
    "OptimizationStrategy",
    "MutationKind",
    "ProviderType",
    "AdapterFormat",
    "ExecutionMode",
    # Data classes
    "Usage",
    "ExecutionTrace",
    "ModelInfo",
    "FieldSpec",
    "SignatureInfo",
    "Prediction",
    "StreamedPrediction",
    "PydanticAIIntegration",
    "OptimizationConfig",
    # Factory functions
    "create_field_spec",
    "create_model_info",
]
