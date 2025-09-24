# LogiLLM v5 Provider System: Requirements & Design

**Version**: 1.0.0
**Date**: 2025-09-23
**Status**: Draft

## Executive Summary

This document outlines the requirements and design for LogiLLM v5's provider system, which will leverage **pydantic-ai** as the primary interface for all LLM provider interactions. The design synthesizes patterns from DSPy, previous LogiLLM versions (v1-v4), and pydantic-ai's production-ready architecture to create a robust, extensible, and type-safe provider layer.

### Key Design Decisions

1. **Pydantic-AI as Core**: All low-level LLM provider interactions will be handled by pydantic-ai
2. **Optional Dependencies**: Provider SDKs will be optional dependencies, installed on demand
3. **Registry Pattern**: Centralized model registry with capabilities and pricing metadata
4. **Adapter Bridge**: LogiLLM signatures will be transparently converted to pydantic-ai agents
5. **Production Focus**: Built-in caching, retries, observability, and error handling

## 1. Functional Requirements

### FR-1: Core Provider Support

#### FR-1.1: Primary Providers
- **Must support** OpenAI (including Azure OpenAI)
- **Must support** Anthropic (Claude models)
- **Must support** Google (Gemini models via google-genai and Vertex AI)
- **Must support** Generic OpenAI-compatible models (local servers, custom endpoints)

#### FR-1.2: Extended Provider Support
- **Should support** Groq, Mistral, Cohere, Bedrock via pydantic-ai
- **Should support** HuggingFace, Together, Fireworks via pydantic-ai
- **May support** Additional providers through pydantic-ai's extensibility

#### FR-1.3: Model String Format
- **Must** use pydantic-ai's model string format: `"provider:model"` (e.g., `"openai:gpt-4o"`)
- **Must** support model aliases for common models
- **Must** validate model strings against registry

### FR-2: Configuration Management

#### FR-2.1: API Key Handling
- **Must** support environment variable configuration (`OPENAI_API_KEY`, etc.)
- **Must** support explicit API key passing
- **Must** support service account authentication (Google)
- **Must** never log or cache API keys

#### FR-2.2: Provider Configuration
- **Must** support provider-specific configurations (base URLs, Azure endpoints, etc.)
- **Must** support runtime configuration updates
- **Must** validate configurations against provider requirements

#### FR-2.3: Default Provider Selection
- **Must** auto-detect available providers from environment
- **Must** support explicit default provider setting
- **Should** recommend providers based on task requirements

### FR-3: Message and Content Support

#### FR-3.1: Chat Completions
- **Must** support multi-turn conversations with role-based messages
- **Must** maintain message history across interactions
- **Must** support system prompts

#### FR-3.2: Multimodal Content
- **Must** support image inputs (JPEG, PNG, GIF, WebP)
- **Must** support audio inputs (WAV, MP3, OGG, FLAC)
- **Should** support video inputs where provider allows
- **Should** support document inputs (PDF, DOCX, etc.)

#### FR-3.3: Tool/Function Calling
- **Must** support OpenAI-style function calling
- **Must** support Anthropic-style tool use
- **Must** handle tool results and multi-step tool interactions
- **Must** validate tool schemas and arguments

### FR-4: Hyperparameter Management

#### FR-4.1: Core Parameters
- **Must** support temperature (0.0-2.0)
- **Must** support max_tokens/max_output_tokens
- **Must** support top_p, frequency_penalty, presence_penalty
- **Must** support seed for reproducibility

#### FR-4.2: Provider-Specific Parameters
- **Must** pass through provider-specific parameters
- **Must** validate parameters against model capabilities
- **Must** handle parameter conflicts gracefully

#### FR-4.3: Model-Specific Constraints
- **Must** enforce model-specific constraints (e.g., o1 models require temperature=1)
- **Must** warn on incompatible parameter combinations
- **Should** suggest optimal parameters for specific models

### FR-5: Output Modes

#### FR-5.1: Text Output
- **Must** support plain text generation
- **Must** support streaming text generation

#### FR-5.2: Structured Output
- **Must** support JSON mode where available
- **Must** support native structured output (OpenAI, Gemini)
- **Must** support tool-based structured output
- **Must** support prompt-based extraction as fallback

#### FR-5.3: Reasoning/Thinking
- **Must** support Anthropic's thinking/reasoning blocks
- **Should** support OpenAI's reasoning models (o1, o3)

### FR-6: Performance Features

#### FR-6.1: Caching
- **Must** implement prediction caching with configurable keys
- **Must** respect temperature=0 for deterministic caching
- **Should** support distributed caching

#### FR-6.2: Streaming
- **Must** support async streaming with progressive validation
- **Must** handle stream interruption gracefully
- **Must** accumulate streaming responses for final validation

#### FR-6.3: Batching
- **Should** support batch processing for cost optimization
- **Should** leverage OpenAI batch API where available

### FR-7: Error Handling

#### FR-7.1: Retry Logic
- **Must** implement exponential backoff with jitter
- **Must** respect rate limit headers
- **Must** handle provider-specific error codes

#### FR-7.2: Fallback Mechanisms
- **Should** support fallback providers on failure
- **Should** support degraded modes (e.g., smaller models on quota exceeded)

#### FR-7.3: Error Reporting
- **Must** provide clear, actionable error messages
- **Must** preserve provider error details
- **Must** track error patterns for debugging

### FR-8: Observability

#### FR-8.1: Usage Tracking
- **Must** track token usage per request
- **Must** calculate costs based on current pricing
- **Must** aggregate usage across requests

#### FR-8.2: Performance Monitoring
- **Must** track request latencies
- **Must** monitor cache hit rates
- **Should** track provider availability

#### FR-8.3: Debugging Support
- **Must** support detailed debug logging
- **Must** capture full request/response pairs
- **Should** support trace export for analysis

## 2. Non-Functional Requirements

### NFR-1: Performance
- **Must** handle 100+ concurrent requests
- **Must** maintain sub-100ms overhead for cached responses
- **Should** optimize for minimal memory usage in streaming

### NFR-2: Reliability
- **Must** achieve 99.9% success rate with retries
- **Must** handle provider outages gracefully
- **Must** prevent cascading failures

### NFR-3: Security
- **Must** never expose API keys in logs or errors
- **Must** sanitize sensitive data from caches
- **Must** support secure credential storage

### NFR-4: Extensibility
- **Must** allow easy addition of new providers
- **Must** support custom provider implementations
- **Must** enable provider-specific extensions

### NFR-5: Developer Experience
- **Must** provide type-safe interfaces
- **Must** offer clear documentation and examples
- **Must** give helpful error messages

## 3. Architecture Design

### 3.1 System Architecture

```mermaid
graph TB
    subgraph "LogiLLM Application Layer"
        A[LogiLLM Signatures] --> B[Provider Facade]
        B --> C[Adapter Bridge]
    end

    subgraph "Provider Abstraction Layer"
        C --> D[BaseProvider]
        D --> E[Registry System]
        D --> F[Configuration Manager]
        D --> G[Cache System]
    end

    subgraph "Pydantic-AI Integration"
        D --> H[Pydantic-AI Agent]
        H --> I[Model Interface]
        I --> J[Provider Models]
    end

    subgraph "External Providers"
        J --> K[OpenAI SDK]
        J --> L[Anthropic SDK]
        J --> M[Google SDK]
        J --> N[Generic OpenAI]
    end
```

### 3.2 Component Design

#### 3.2.1 BaseProvider Class

```python
from abc import ABC, abstractmethod
from typing import AsyncIterator, Generic, TypeVar, Optional
from pydantic import BaseModel, Field, ConfigDict
from pydantic_ai import Agent, RunContext
from logillm.core.signatures import Signature
from logillm.core.types import Prediction

OutputT = TypeVar('OutputT')
DepsT = TypeVar('DepsT')

class ProviderConfig(BaseModel):
    """Serializable provider configuration.

    Note: Contains sensitive data (api_key). Users must explicitly
    specify what to exclude when serializing.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
        }
    )

    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model_settings: dict[str, Any] = Field(default_factory=dict)

    def save(self, path: Path, exclude_sensitive: bool = False):
        """Save provider config to file.

        Args:
            path: File path to save to
            exclude_sensitive: If True, excludes api_key from saved data.
                             User must explicitly choose to exclude sensitive data.
        """
        exclude_fields = {"api_key"} if exclude_sensitive else set()
        data = self.model_dump(exclude=exclude_fields)
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ProviderConfig":
        """Load provider config from file."""
        return cls.model_validate_json(path.read_text())

class BaseProvider(ABC, Generic[DepsT]):
    """Base provider using pydantic-ai as the underlying engine."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.model_settings = kwargs
        self._agents_cache: dict[str, Agent] = {}
        self._setup_pydantic_ai_model()

    def get_config(self) -> ProviderConfig:
        """Get serializable configuration."""
        return ProviderConfig(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            model_settings=self.model_settings
        )

    @abstractmethod
    def _setup_pydantic_ai_model(self) -> None:
        """Initialize the pydantic-ai model instance."""
        pass

    async def predict(
        self,
        signature: Signature,
        inputs: dict,
        **kwargs
    ) -> Prediction:
        """Execute a prediction using pydantic-ai."""
        agent = self._get_or_create_agent(signature, **kwargs)
        result = await agent.run(inputs, deps=self._get_deps())
        return self._convert_to_prediction(result, signature)

    async def stream(
        self,
        signature: Signature,
        inputs: dict,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream a response using pydantic-ai."""
        agent = self._get_or_create_agent(signature, **kwargs)
        async for chunk in agent.run_stream(inputs, deps=self._get_deps()):
            yield chunk
```

#### 3.2.2 Provider Implementations

```python
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel

class OpenAIProvider(BaseProvider):
    """OpenAI provider implementation."""

    def _setup_pydantic_ai_model(self) -> None:
        """Initialize OpenAI model via pydantic-ai."""
        from openai import AsyncOpenAI

        client_kwargs = {}
        if self.api_key:
            client_kwargs['api_key'] = self.api_key
        if self.base_url:
            client_kwargs['base_url'] = self.base_url

        self._model = OpenAIModel(
            self.model.split(':')[1] if ':' in self.model else self.model,
            client=AsyncOpenAI(**client_kwargs)
        )

class AnthropicProvider(BaseProvider):
    """Anthropic provider implementation."""

    def _setup_pydantic_ai_model(self) -> None:
        """Initialize Anthropic model via pydantic-ai."""
        from anthropic import AsyncAnthropic

        client_kwargs = {}
        if self.api_key:
            client_kwargs['api_key'] = self.api_key

        self._model = AnthropicModel(
            self.model.split(':')[1] if ':' in self.model else self.model,
            client=AsyncAnthropic(**client_kwargs)
        )

class GoogleProvider(BaseProvider):
    """Google Gemini provider implementation."""

    def _setup_pydantic_ai_model(self) -> None:
        """Initialize Google model via pydantic-ai."""
        from google import genai

        if self.api_key:
            genai.configure(api_key=self.api_key)

        self._model = GoogleModel(
            self.model.split(':')[1] if ':' in self.model else self.model
        )
```

#### 3.2.3 Registry System

```python
from dataclasses import dataclass
from enum import Enum
from typing import Optional

class ProviderType(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    GROQ = "groq"
    MISTRAL = "mistral"

@dataclass
class ModelCapabilities:
    """Model capability metadata."""
    supports_tools: bool = False
    supports_streaming: bool = True
    supports_vision: bool = False
    supports_audio: bool = False
    supports_json_mode: bool = False
    supports_native_structured: bool = False
    max_context_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None

@dataclass
class ModelPricing:
    """Model pricing information."""
    input_price_per_1m: float
    output_price_per_1m: float
    cached_input_price_per_1m: Optional[float] = None
    batch_input_price_per_1m: Optional[float] = None
    batch_output_price_per_1m: Optional[float] = None

@dataclass
class ModelEntry:
    """Registry entry for a model."""
    provider: ProviderType
    model_name: str
    display_name: str
    capabilities: ModelCapabilities
    pricing: ModelPricing
    tier: str  # nano, mini, standard, large, ultra
    deprecated: bool = False

class ModelRegistry:
    """Central registry of model metadata."""

    _models: dict[str, ModelEntry] = {}

    @classmethod
    def register(cls, entry: ModelEntry) -> None:
        """Register a model."""
        key = f"{entry.provider.value}:{entry.model_name}"
        cls._models[key] = entry

    @classmethod
    def get(cls, model_string: str) -> Optional[ModelEntry]:
        """Get model metadata."""
        return cls._models.get(model_string)

    @classmethod
    def list_models(
        cls,
        provider: Optional[ProviderType] = None,
        capability: Optional[str] = None
    ) -> list[ModelEntry]:
        """List models with optional filtering."""
        models = cls._models.values()

        if provider:
            models = [m for m in models if m.provider == provider]

        if capability:
            models = [m for m in models
                     if getattr(m.capabilities, capability, False)]

        return list(models)
```

#### 3.2.4 Provider Factory

```python
from typing import Optional, Type
from logillm.config.providers import ProviderConfig

class ProviderFactory:
    """Factory for creating provider instances."""

    _provider_classes: dict[str, Type[BaseProvider]] = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "google": GoogleProvider,
    }

    @classmethod
    def create(
        cls,
        model: str,
        config: Optional[ProviderConfig] = None,
        **kwargs
    ) -> BaseProvider:
        """Create a provider instance."""
        provider_name = model.split(':')[0] if ':' in model else "openai"

        if provider_name not in cls._provider_classes:
            raise ValueError(f"Unknown provider: {provider_name}")

        provider_class = cls._provider_classes[provider_name]

        # Merge configuration sources
        final_config = cls._merge_configs(provider_name, config, kwargs)

        return provider_class(model=model, **final_config)

    @classmethod
    def from_environment(cls) -> BaseProvider:
        """Create provider from environment variables."""
        # Check for API keys in order of preference
        if api_key := os.getenv("OPENAI_API_KEY"):
            model = os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini")
            return cls.create(f"openai:{model}", api_key=api_key)

        if api_key := os.getenv("ANTHROPIC_API_KEY"):
            model = os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
            return cls.create(f"anthropic:{model}", api_key=api_key)

        if api_key := os.getenv("GOOGLE_API_KEY"):
            model = os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.0-flash-exp")
            return cls.create(f"google:{model}", api_key=api_key)

        raise ValueError("No provider API key found in environment")
```

### 3.3 Integration Design

#### 3.3.1 Signature to Agent Conversion

```python
from pydantic_ai import Agent
from pydantic_ai.tools import Tool
from logillm.core.signatures import Signature
from logillm.core.adapters import BaseAdapter

class SignatureAgentBridge:
    """Bridge between LogiLLM signatures and pydantic-ai agents."""

    @staticmethod
    def create_agent(
        signature: Signature,
        model: Any,
        adapter: BaseAdapter,
        tools: Optional[list[Tool]] = None
    ) -> Agent:
        """Convert a signature to a pydantic-ai agent."""
        # Generate pydantic model from signature outputs
        output_model = signature.to_pydantic_model()

        # Create agent with appropriate configuration
        agent = Agent(
            model=model,
            output_type=output_model,
            system_prompt=adapter.get_system_prompt(signature),
            tools=tools or []
        )

        return agent

    @staticmethod
    def convert_inputs(
        signature: Signature,
        inputs: dict
    ) -> dict:
        """Convert LogiLLM inputs to pydantic-ai format."""
        # Handle multimodal content
        converted = {}
        for key, value in inputs.items():
            if hasattr(value, '__pydantic_ai_content__'):
                # Custom content type
                converted[key] = value.__pydantic_ai_content__()
            else:
                converted[key] = value
        return converted
```

#### 3.3.2 Adapter Integration

```python
from enum import Enum

class OutputMode(Enum):
    """Output generation mode."""
    TEXT = "text"
    NATIVE = "native"  # Provider's native structured output
    TOOL = "tool"      # Tool-based structured output
    PROMPTED = "prompted"  # Prompt-based extraction

class AdapterSelector:
    """Selects optimal adapter and output mode."""

    @staticmethod
    def select(
        signature: Signature,
        provider: BaseProvider,
        prefer_native: bool = True
    ) -> tuple[BaseAdapter, OutputMode]:
        """Select optimal adapter and output mode."""
        model_entry = ModelRegistry.get(provider.model)

        if not model_entry:
            # Default to prompted mode for unknown models
            from logillm.core.adapters import ChatAdapter
            return ChatAdapter(), OutputMode.PROMPTED

        # Complex signatures require structured output
        if signature.has_complex_outputs():
            if prefer_native and model_entry.capabilities.supports_native_structured:
                from logillm.core.adapters import JSONAdapter
                return JSONAdapter(), OutputMode.NATIVE
            elif model_entry.capabilities.supports_tools:
                from logillm.core.adapters import JSONAdapter
                return JSONAdapter(), OutputMode.TOOL
            else:
                from logillm.core.adapters import JSONAdapter
                return JSONAdapter(), OutputMode.PROMPTED

        # Simple text output
        from logillm.core.adapters import ChatAdapter
        return ChatAdapter(), OutputMode.TEXT
```

### 3.4 Optional Dependencies

#### pyproject.toml Structure

```toml
[project]
name = "logillm"
version = "5.0.0"
dependencies = [
    "pydantic>=2.10",
    "pydantic-ai-slim>=1.0.0",  # Core pydantic-ai without providers
    "httpx>=0.27",
    "typing-extensions>=4.12",
]

[project.optional-dependencies]
# Provider SDKs (installed on demand)
openai = ["openai>=1.107.2"]
anthropic = ["anthropic>=0.61.0"]
google = ["google-genai>=1.31.0"]
groq = ["groq>=0.25.0"]
mistral = ["mistralai>=1.9.10"]
bedrock = ["boto3>=1.39.0"]
vertexai = ["google-auth>=2.36.0", "requests>=2.32.2"]

# Provider bundles
all-providers = [
    "logillm[openai,anthropic,google,groq,mistral,bedrock]"
]
common-providers = [
    "logillm[openai,anthropic,google]"
]

# Advanced features
streaming = ["httpx[http2]>=0.27"]
caching = ["redis>=5.0", "diskcache>=5.6"]
observability = ["opentelemetry-api>=1.28.0", "logfire>=3.14.1"]

# Development
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.23",
    "pytest-cov>=5.0",
]
```

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## 4. Testing Strategy

### 4.1 Unit Tests
- Mock pydantic-ai models for isolated testing
- Test each provider implementation
- Validate registry and factory patterns
- Test configuration management

### 4.2 Integration Tests
- Test with real providers (using test API keys)
- Validate multimodal content handling
- Test streaming and error recovery
- Verify tool calling workflows
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### 4.3 Performance Tests
- Benchmark provider initialization
- Measure streaming latency
- Test cache performance
- Validate concurrent request handling

### 4.4 Compatibility Tests
- Test with different pydantic-ai versions
- Validate optional dependency handling
- Test provider SDK version compatibility
- Verify environment variable configuration

## 5. Documentation Requirements

### 5.1 API Documentation
 - Complete provider API reference
 - Configuration guide for each provider
 - Model capability matrix

### 5.2 Usage Examples
- Basic completion examples
- Multimodal content examples
- Streaming examples
- Tool calling examples

### 5.3 Best Practices
- Provider selection guide
- Cost optimization strategies
- Error handling patterns
- Performance tuning

## 6. Success Metrics

### 6.1 Technical Metrics
- 100% test coverage for provider code
- < 100ms provider initialization time
- < 10ms overhead for cached predictions
- Zero provider SDK dependencies in core

### 6.2 User Experience Metrics
- Single-line provider initialization
- Automatic provider detection from environment
- Clear error messages with solutions
- Comprehensive documentation

### 6.3 Production Metrics
 - 99.9% success rate with retries
 - Support for all major providers

## 7. Risk Analysis

### 7.1 Technical Risks
- **Risk**: Pydantic-ai API changes
 - **Mitigation**: Pin version; adapt to upstream changes quickly

- **Risk**: Provider SDK version conflicts
- **Mitigation**: Optional dependencies, version ranges

- **Risk**: Performance overhead from abstraction
- **Mitigation**: Caching, lazy initialization, profiling

### 7.2 Operational Risks
- **Risk**: Provider outages affecting users
- **Mitigation**: Fallback providers, retry logic

- **Risk**: Cost overruns from usage
- **Mitigation**: Usage tracking, budget limits

## 8. Conclusion

This design provides a robust, extensible provider system that leverages pydantic-ai's proven architecture while maintaining LogiLLM's philosophy of structured I/O and minimal dependencies. The system supports all major providers with comprehensive features including multimodal content, streaming, tool calling, and production-ready error handling.

The use of optional dependencies ensures users only install what they need, while the registry pattern provides rich metadata for intelligent provider selection. The architecture is designed for extensibility, allowing easy addition of new providers and features without breaking existing functionality.

---

## Appendix A: Model Registry Data

### OpenAI Models (Latest as of Sept 2025)
- **GPT-5**: Ultra-tier, 256k context, native structured output
- **GPT-5-mini**: Standard-tier, 128k context, native structured output
- **GPT-5-nano**: Mini-tier, 64k context, native structured output
- **GPT-4o**: Large-tier, 128k context, vision + audio
- **GPT-4o-mini**: Standard-tier, 128k context, vision

### Anthropic Models (Latest as of Sept 2025)
- **Claude 4.1 Opus**: Ultra-tier, 200k context, tools + vision
- **Claude Sonnet 4**: Large-tier, 200k context, tools + vision
- **Claude 3.5 Haiku**: Mini-tier, 200k context, tools + vision

### Google Models (Latest as of Sept 2025)
- **Gemini 2.5 Pro**: Ultra-tier, 2M context, native JSON
- **Gemini 2.5 Flash**: Standard-tier, 1M context, native JSON
- **Gemini 2.0 Flash Exp**: Mini-tier, 1M context, experimental

## Appendix B: Environment Variables

### Provider API Keys
- `OPENAI_API_KEY`: OpenAI API key
- `ANTHROPIC_API_KEY`: Anthropic API key
- `GOOGLE_API_KEY`: Google AI API key
- `GROQ_API_KEY`: Groq API key
- `MISTRAL_API_KEY`: Mistral API key

### Configuration Overrides
- `LOGILLM_DEFAULT_PROVIDER`: Default provider name
- `LOGILLM_DEFAULT_MODEL`: Default model name
- `LOGILLM_CACHE_DIR`: Cache directory path
- `LOGILLM_DEBUG`: Enable debug logging

### Provider-Specific
- `OPENAI_BASE_URL`: Custom OpenAI endpoint
- `AZURE_OPENAI_API_KEY`: Azure OpenAI key
- `AZURE_OPENAI_ENDPOINT`: Azure endpoint
- `GOOGLE_SERVICE_ACCOUNT`: Path to service account JSON

## 9. Performance SLAs

### Component-Specific Performance Requirements

Provider operations are I/O bound with external API dependencies:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| Provider initialization | < 10ms (p50), < 50ms (p95) | < 200ms | One-time cost |
| Request preparation | < 5ms (p50), < 20ms (p95) | < 50ms | Message formatting |
| API call (excluding network) | < 10ms (p50), < 50ms (p95) | < 100ms | Client overhead |
| Response parsing | < 5ms (p50), < 20ms (p95) | < 50ms | Result extraction |
| **Throughput** |
| Concurrent requests | > 100 | > 50 | Per provider instance |
| Requests per second | > 500 | > 100 | With connection pooling |
| **Resource Usage** |
| Memory per provider | < 50MB | < 200MB | Including connection pool |
| Connection pool size | 10-50 | 5-100 | Configurable |
| CPU usage | < 5% | < 10% | During active requests |
| **Reliability** |
| Success rate | > 99% | > 95% | Excluding provider errors |
| Timeout compliance | 100% | 99.9% | Respect timeout settings |

### Performance Optimizations

1. **Connection Pooling**: Reuse HTTP connections across requests
2. **Request Batching**: Batch multiple completions when possible
3. **Response Streaming**: Stream responses to reduce memory usage
4. **Cache Provider Instances**: Avoid recreation overhead
5. **Async Everything**: Full async/await support for concurrency
6. **Smart Retries**: Exponential backoff with jitter

## 10. Memory Management and Resource Lifecycle

### Resource Lifecycle Management

```python
# logillm/providers/lifecycle.py
from typing import Protocol
import weakref
import gc

class ManagedResource(Protocol):
    """Protocol for managed resources"""

    async def acquire(self) -> None:
        """Acquire resource"""
        ...

    async def release(self) -> None:
        """Release resource"""
        ...

    def is_acquired(self) -> bool:
        """Check if resource is acquired"""
        ...

class ResourceManager:
    """Manages provider resource lifecycles"""

    def __init__(self):
        self._resources: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._pools: dict[type, ResourcePool] = {}

    def register(self, resource: ManagedResource, name: str) -> None:
        """Register a managed resource"""
        self._resources[name] = resource

    async def acquire_all(self) -> None:
        """Acquire all registered resources"""
        for name, resource in self._resources.items():
            if not resource.is_acquired():
                await resource.acquire()

    async def release_all(self) -> None:
        """Release all resources"""
        for name, resource in list(self._resources.items()):
            if resource and resource.is_acquired():
                await resource.release()

    def create_pool(self, resource_type: type, max_size: int = 10) -> 'ResourcePool':
        """Create a resource pool"""
        pool = ResourcePool(resource_type, max_size)
        self._pools[resource_type] = pool
        return pool

    def get_memory_usage(self) -> dict:
        """Get memory usage statistics"""
        return {
            'managed_resources': len(self._resources),
            'pools': {
                str(typ): pool.get_stats()
                for typ, pool in self._pools.items()
            },
            'gc_stats': gc.get_stats(),
        }

class ConnectionPool:
    """Pool for HTTP connections to providers"""

    def __init__(self, provider_type: str, max_size: int = 10):
        self.provider_type = provider_type
        self.max_size = max_size
        self._available: list = []
        self._in_use: set = set()

    async def acquire(self) -> Any:
        """Acquire connection from pool"""
        if self._available:
            connection = self._available.pop()
        elif len(self._in_use) < self.max_size:
            connection = await self._create_connection()
        else:
            raise ResourceExhausted(f"Pool limit {self.max_size} reached")

        self._in_use.add(connection)
        return connection

    async def release(self, connection: Any) -> None:
        """Return connection to pool"""
        if connection in self._in_use:
            self._in_use.remove(connection)
            if len(self._available) < self.max_size:
                await self._reset_connection(connection)
                self._available.append(connection)
            else:
                await self._close_connection(connection)

    async def _create_connection(self):
        """Create new HTTP connection"""
        # Provider-specific connection creation
        pass

    async def _reset_connection(self, connection):
        """Reset connection for reuse"""
        pass

    async def _close_connection(self, connection):
        """Close and cleanup connection"""
        pass
```
