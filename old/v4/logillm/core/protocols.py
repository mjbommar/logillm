"""
LogiLLM v3 Runtime Protocols

Runtime protocols for type checking and component compatibility.
These protocols define the interfaces that LogiLLM v3 components must implement
for proper integration with pydantic-ai and other system components.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Protocol, runtime_checkable

from .types import (
    AdapterFormat,
    Configuration,
    ExecutionTrace,
    FieldValue,
    ModuleState,
    Prediction,
    SignatureInfo,
    Usage,
)

# Forward compatibility - these will be properly typed when pydantic-ai is integrated
PydanticAgentResult = Any  # Will be pydantic_ai result type
PydanticRunContext = Any  # Will be pydantic_ai RunContext
PydanticBaseModel = Any  # Will be pydantic BaseModel


# ============================================================================
# Core Component Protocols
# ============================================================================


@runtime_checkable
class ExecutableComponent(Protocol):
    """Protocol for components that can be executed."""

    @abstractmethod
    async def __call__(self, **inputs: Any) -> Prediction:
        """Execute the component with given inputs."""
        ...

    @abstractmethod
    def get_signature_info(self) -> SignatureInfo:
        """Get information about this component's signature."""
        ...

    @property
    @abstractmethod
    def state(self) -> ModuleState:
        """Current execution state of the component."""
        ...


@runtime_checkable
class Optimizable(Protocol):
    """Protocol for components that can be optimized."""

    @abstractmethod
    async def optimize(
        self,
        examples: list[dict[str, Any]],
        *,
        metric: str = "accuracy",
        config: Configuration | None = None,
    ) -> ExecutableComponent:
        """Optimize this component using provided examples."""
        ...

    @abstractmethod
    def get_optimization_history(self) -> list[dict[str, Any]]:
        """Get history of optimization attempts."""
        ...

    @abstractmethod
    def can_optimize(self) -> bool:
        """Check if this component supports optimization."""
        ...


@runtime_checkable
class Serializable(Protocol):
    """Protocol for components that can be serialized/deserialized."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize component to dictionary."""
        ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, Any]) -> Serializable:
        """Deserialize component from dictionary."""
        ...

    @abstractmethod
    def get_state_hash(self) -> str:
        """Get hash representing current component state."""
        ...


@runtime_checkable
class Batchable(Protocol):
    """Protocol for components that support batch execution."""

    @abstractmethod
    async def batch_execute(
        self,
        inputs_list: list[dict[str, Any]],
        *,
        batch_size: int = 10,
        max_concurrency: int = 5,
    ) -> list[Prediction]:
        """Execute component on a batch of inputs."""
        ...

    @abstractmethod
    def estimate_batch_cost(self, inputs_list: list[dict[str, Any]]) -> float:
        """Estimate cost of batch execution in USD."""
        ...

    @abstractmethod
    def supports_batch_execution(self) -> bool:
        """Check if component supports efficient batch execution."""
        ...


# ============================================================================
# Integration Protocols
# ============================================================================


@runtime_checkable
class SignatureCompatible(Protocol):
    """Protocol for signature compatibility with pydantic-ai."""

    @abstractmethod
    def to_pydantic_model(self) -> type[PydanticBaseModel]:
        """Convert signature to pydantic model for pydantic-ai."""
        ...

    @abstractmethod
    def from_pydantic_result(self, result: PydanticBaseModel) -> dict[str, FieldValue]:
        """Convert pydantic-ai result back to LogiLLM outputs."""
        ...

    @abstractmethod
    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, FieldValue]:
        """Validate inputs against signature specification."""
        ...

    @abstractmethod
    def validate_outputs(self, outputs: dict[str, Any]) -> dict[str, FieldValue]:
        """Validate outputs against signature specification."""
        ...


@runtime_checkable
class AdapterCompatible(Protocol):
    """Protocol for adapter compatibility with various formats."""

    @abstractmethod
    def format_system_prompt(self, instructions: str) -> str:
        """Format system prompt for this adapter."""
        ...

    @abstractmethod
    def format_user_prompt(self, inputs: dict[str, Any]) -> str:
        """Format user inputs into a prompt."""
        ...

    @abstractmethod
    def create_tools(self) -> list[Any]:  # Will be List[Tool]
        """Create pydantic-ai tools for structured output."""
        ...

    @abstractmethod
    def parse_result(self, result: Any) -> dict[str, Any]:
        """Parse pydantic-ai result into LogiLLM outputs."""
        ...

    @property
    @abstractmethod
    def adapter_format(self) -> AdapterFormat:
        """Get the format type of this adapter."""
        ...


@runtime_checkable
class ProviderCompatible(Protocol):
    """Protocol for provider compatibility with pydantic-ai."""

    @abstractmethod
    async def complete(
        self,
        signature: SignatureCompatible,
        inputs: dict[str, Any],
        *,
        instructions: str | None = None,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> Prediction:
        """Execute completion using pydantic-ai agent."""
        ...

    @abstractmethod
    def get_agent(
        self,
        signature: SignatureCompatible,
        instructions: str | None = None,
    ) -> Any:  # Will be PydanticAgent
        """Get or create pydantic-ai agent for signature."""
        ...

    @abstractmethod
    def estimate_cost(
        self,
        inputs: dict[str, Any],
        signature: SignatureCompatible,
    ) -> float:
        """Estimate cost of completion in USD."""
        ...

    @abstractmethod
    def supports_streaming(self) -> bool:
        """Check if provider supports streaming responses."""
        ...


# ============================================================================
# Specialized Protocols
# ============================================================================


@runtime_checkable
class CacheableComponent(Protocol):
    """Protocol for components that support caching."""

    @abstractmethod
    def get_cache_key(
        self,
        inputs: dict[str, Any],
        signature: SignatureCompatible,
    ) -> str:
        """Generate cache key for given inputs and signature."""
        ...

    @abstractmethod
    async def cache_get(self, cache_key: str) -> Prediction | None:
        """Retrieve cached result."""
        ...

    @abstractmethod
    async def cache_set(
        self,
        cache_key: str,
        prediction: Prediction,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store result in cache."""
        ...

    @abstractmethod
    def cache_enabled(self) -> bool:
        """Check if caching is enabled for this component."""
        ...


@runtime_checkable
class StreamableComponent(Protocol):
    """Protocol for components that support streaming execution."""

    @abstractmethod
    async def stream_execute(
        self,
        inputs: dict[str, Any],
        **kwargs: Any,
    ) -> Any:  # Will be AsyncIterator[Prediction]
        """Execute component with streaming response."""
        ...

    @abstractmethod
    def supports_streaming(self) -> bool:
        """Check if component supports streaming."""
        ...


@runtime_checkable
class MonitorableComponent(Protocol):
    """Protocol for components that support monitoring and observability."""

    @abstractmethod
    def get_execution_trace(self) -> ExecutionTrace | None:
        """Get current execution trace."""
        ...

    @abstractmethod
    def get_usage_stats(self) -> Usage:
        """Get cumulative usage statistics."""
        ...

    @abstractmethod
    def add_callback(self, callback: Any) -> None:  # Will be proper callback type
        """Add execution callback for monitoring."""
        ...

    @abstractmethod
    def remove_callback(self, callback: Any) -> None:
        """Remove execution callback."""
        ...


@runtime_checkable
class ConfigurableComponent(Protocol):
    """Protocol for components with runtime configuration."""

    @abstractmethod
    def update_config(self, config: Configuration) -> None:
        """Update component configuration."""
        ...

    @abstractmethod
    def get_config(self) -> Configuration:
        """Get current component configuration."""
        ...

    @abstractmethod
    def validate_config(self, config: Configuration) -> bool:
        """Validate configuration before applying."""
        ...

    @abstractmethod
    def reset_config(self) -> None:
        """Reset configuration to defaults."""
        ...


# ============================================================================
# Composite Protocols
# ============================================================================


@runtime_checkable
class FullyFeaturedComponent(
    ExecutableComponent, Serializable, ConfigurableComponent, MonitorableComponent, Protocol
):
    """Protocol for components with full LogiLLM features."""

    pass


@runtime_checkable
class OptimizableModule(
    ExecutableComponent, Optimizable, Serializable, CacheableComponent, Protocol
):
    """Protocol for modules that support optimization and caching."""

    pass


@runtime_checkable
class StreamingModule(ExecutableComponent, StreamableComponent, MonitorableComponent, Protocol):
    """Protocol for modules that support streaming and monitoring."""

    pass


# ============================================================================
# Legacy Compatibility Protocols
# ============================================================================


@runtime_checkable
class LogiLLMV2Compatible(Protocol):
    """Protocol for backward compatibility with LogiLLM v2."""

    @abstractmethod
    def to_v2_module(self) -> Any:  # Will be v2 Module type
        """Convert to LogiLLM v2 module."""
        ...

    @abstractmethod
    def from_v2_module(self, v2_module: Any) -> ExecutableComponent:
        """Create v3 component from v2 module."""
        ...

    @abstractmethod
    def migrate_v2_signature(self, v2_signature: Any) -> SignatureCompatible:
        """Migrate v2 signature to v3 format."""
        ...


# ============================================================================
# Type Guards and Utility Functions
# ============================================================================


def is_executable(obj: Any) -> bool:
    """Type guard for ExecutableComponent."""
    return isinstance(obj, ExecutableComponent)


def is_optimizable(obj: Any) -> bool:
    """Type guard for Optimizable."""
    return isinstance(obj, Optimizable)


def is_serializable(obj: Any) -> bool:
    """Type guard for Serializable."""
    return isinstance(obj, Serializable)


def is_batchable(obj: Any) -> bool:
    """Type guard for Batchable."""
    return isinstance(obj, Batchable)


def is_signature_compatible(obj: Any) -> bool:
    """Type guard for SignatureCompatible."""
    return isinstance(obj, SignatureCompatible)


def is_adapter_compatible(obj: Any) -> bool:
    """Type guard for AdapterCompatible."""
    return isinstance(obj, AdapterCompatible)


def is_provider_compatible(obj: Any) -> bool:
    """Type guard for ProviderCompatible."""
    return isinstance(obj, ProviderCompatible)


def supports_streaming(obj: Any) -> bool:
    """Check if object supports streaming execution."""
    return isinstance(obj, StreamableComponent) and obj.supports_streaming()


def supports_batching(obj: Any) -> bool:
    """Check if object supports batch execution."""
    return isinstance(obj, Batchable) and obj.supports_batch_execution()


def supports_optimization(obj: Any) -> bool:
    """Check if object supports optimization."""
    return isinstance(obj, Optimizable) and obj.can_optimize()


def get_protocol_compliance(obj: Any) -> dict[str, bool]:
    """Get dictionary of protocol compliance for debugging."""
    return {
        "ExecutableComponent": is_executable(obj),
        "Optimizable": is_optimizable(obj),
        "Serializable": is_serializable(obj),
        "Batchable": is_batchable(obj),
        "SignatureCompatible": is_signature_compatible(obj),
        "AdapterCompatible": is_adapter_compatible(obj),
        "ProviderCompatible": is_provider_compatible(obj),
        "StreamableComponent": isinstance(obj, StreamableComponent),
        "CacheableComponent": isinstance(obj, CacheableComponent),
        "MonitorableComponent": isinstance(obj, MonitorableComponent),
        "ConfigurableComponent": isinstance(obj, ConfigurableComponent),
    }
