# LogiLLM v5 Provider System: Requirements & Design

**Version**: 1.0.0
**Date**: 2025-09-23
**Status**: Draft

## Executive Summary

This document outlines the requirements for LogiLLM v5's provider integration, which uses **pydantic-ai** directly for all LLM provider interactions. LogiLLM is built ON TOP of pydantic-ai, providing only a thin adapter layer for signature conversion while leveraging pydantic-ai's production-ready provider system.

### Key Design Decisions

1. **Direct Pydantic-AI Usage**: LogiLLM uses pydantic-ai's Agent class directly without abstraction
2. **No Custom Provider System**: No BaseProvider classes, registry, or factory patterns
3. **Thin Adapter Layer**: Only minimal signature-to-agent conversion
4. **Pass-Through Model Strings**: Model strings passed directly to pydantic-ai
5. **Delegate to Pydantic-AI**: All provider features handled by pydantic-ai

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
- **Must** auto-detect available providers from environment (delegated to pydantic-ai)
- **Must** support explicit model string specification
- **Should** provide environment helpers for common configurations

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
- **Must** support tool calling (handled by pydantic-ai)
- **Must** pass through tool definitions to pydantic-ai agents
- **Must** support tool results in signatures (delegated to pydantic-ai)
- **Must** validate tool schemas through pydantic-ai

### FR-4: Hyperparameter Management

#### FR-4.1: Core Parameters
- **Must** support temperature (0.0-2.0)
- **Must** support max_tokens/max_output_tokens
- **Must** support top_p, frequency_penalty, presence_penalty
- **Must** support seed for reproducibility

#### FR-4.2: Provider-Specific Parameters
- **Must** pass through provider-specific parameters to pydantic-ai
- **Must** delegate parameter validation to pydantic-ai
- **Must** let pydantic-ai handle parameter conflicts

#### FR-4.3: Model-Specific Constraints
- **Must** delegate model-specific constraints to pydantic-ai
- **Must** pass through warnings from pydantic-ai
- **Should** document pydantic-ai's parameter optimization features

### FR-5: Output Modes

#### FR-5.1: Text Output
- **Must** support plain text generation
- **Must** support processing text generation (via pydantic-ai, text-only)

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
- **Must** support pydantic-ai's caching mechanisms
- **Must** cache created agents for signature reuse
- **Should** provide caching configuration options to pydantic-ai

#### FR-6.2: processing
- **Must** delegate processing to pydantic-ai's native implementation
- **Must** document that processing works only with text outputs, not structured data
- **Should** provide access to pydantic-ai's run_process() for users who need processing
- **Note**: processing structured outputs is not supported by pydantic-ai; LogiLLM focuses on structured I/O without processing

#### FR-6.3: Batching
- **Should** support batch processing for cost optimization
- **Should** leverage OpenAI batch API where available

### FR-7: Error Handling

#### FR-7.1: Retry Logic
- **Must** implement exponential backoff with jitter
- **Must** respect rate limit headers
- **Must** handle provider-specific error codes

#### FR-7.2: Fallback Mechanisms
- **Should** support fallback through pydantic-ai's mechanisms
- **Should** delegate provider switching to application logic

#### FR-7.3: Error Reporting
- **Must** provide clear, actionable error messages
- **Must** preserve provider error details
- **Must** track error patterns for debugging

### FR-8: Observability

#### FR-8.1: Usage Tracking
- **Must** support pydantic-ai's usage tracking
- **Must** provide access to pydantic-ai's cost calculation
- **Must** aggregate usage through pydantic-ai's mechanisms

#### FR-8.2: Performance Monitoring
- **Must** track signature conversion latencies
- **Must** monitor agent cache hit rates
- **Should** delegate provider monitoring to pydantic-ai

#### FR-8.3: Debugging Support
- **Must** support pydantic-ai's debug logging
- **Must** pass through pydantic-ai's request/response capture
- **Should** integrate with pydantic-ai's trace export

## 2. Non-Functional Requirements

### NFR-1: Performance
- **Must** handle 100+ concurrent requests
- **Must** maintain sub-100ms overhead for cached responses
- **Should** optimize for minimal memory usage in processing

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
        A[LogiLLM Signatures] --> B[Signature Converter]
    end

    subgraph "Pydantic-AI Direct Usage"
        B --> C[Pydantic-AI Agent]
        C --> D[Model Interface]
        D --> E[Provider Models]
    end

    subgraph "External Providers"
        E --> F[OpenAI SDK]
        E --> G[Anthropic SDK]
        E --> H[Google SDK]
        E --> I[Generic OpenAI]
    end
```

### 3.2 Direct Pydantic-AI Usage

#### 3.2.1 Signature to Agent Conversion

```python
from pydantic_ai import Agent
from logillm.core.signatures import Signature
from logillm.core.adapters import BaseAdapter

class SignatureConverter:
    """Convert LogiLLM signatures to pydantic-ai agents."""

    @staticmethod
    def create_agent(
        signature: Signature,
        model: str,  # Direct pydantic-ai model string
        adapter: BaseAdapter,
        **kwargs
    ) -> Agent:
        """Convert a signature to a pydantic-ai agent."""
        # Generate pydantic model from signature outputs
        output_model = signature.to_pydantic_model()

        # Create agent directly using pydantic-ai
        agent = Agent(
            model=model,  # Pass model string directly to pydantic-ai
            output_type=output_model,
            system_prompt=adapter.get_system_prompt(signature),
            **kwargs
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

#### 3.2.2 Usage Example

```python
from pydantic_ai import Agent
from logillm.core.signatures import Signature
from logillm.core.adapters import ChatAdapter

# LogiLLM signature
signature = Signature.parse("text: str -> sentiment: str")

# Convert to pydantic-ai agent directly
converter = SignatureConverter()
adapter = ChatAdapter()

# No custom provider classes - use pydantic-ai directly
agent = converter.create_agent(
    signature=signature,
    model="openai:gpt-4o",  # Direct pydantic-ai model string
    adapter=adapter,
    temperature=0.7
)

# Run prediction
result = await agent.run("I love this product!")
print(result.data.sentiment)  # "positive"
```

#### 3.2.3 Environment Configuration Helper

```python
import os
from typing import Optional

class EnvironmentHelper:
    """Helper for environment-based model selection."""

    @staticmethod
    def get_model_from_environment() -> str:
        """Get model string from environment variables."""
        # Check for API keys in order of preference
        if os.getenv("OPENAI_API_KEY"):
            model = os.getenv("LOGILLM_OPENAI_MODEL", "gpt-4o-mini")
            return f"openai:{model}"

        if os.getenv("ANTHROPIC_API_KEY"):
            model = os.getenv("LOGILLM_ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
            return f"anthropic:{model}"

        if os.getenv("GOOGLE_API_KEY"):
            model = os.getenv("LOGILLM_GOOGLE_MODEL", "gemini-2.0-flash-exp")
            return f"google:{model}"

        raise ValueError("No provider API key found in environment")

    @staticmethod
    def create_agent_with_env(
        signature: Signature,
        adapter: BaseAdapter,
        model: Optional[str] = None,
        **kwargs
    ) -> Agent:
        """Create agent using environment configuration."""
        if model is None:
            model = EnvironmentHelper.get_model_from_environment()

        converter = SignatureConverter()
        return converter.create_agent(
            signature=signature,
            model=model,  # Pass directly to pydantic-ai
            adapter=adapter,
            **kwargs
        )
```

### 3.3 Adapter Integration

#### 3.3.1 Adapter Selection Strategy

```python
from enum import Enum
from logillm.core.signatures import Signature
from logillm.core.adapters import BaseAdapter, ChatAdapter, JSONAdapter

class OutputMode(Enum):
    """Output generation mode."""
    TEXT = "text"
    STRUCTURED = "structured"  # Pydantic-ai handles the strategy

class AdapterSelector:
    """Selects optimal adapter based on signature complexity."""

    @staticmethod
    def select(
        signature: Signature,
        model: str,
        prefer_structured: bool = True
    ) -> BaseAdapter:
        """Select optimal adapter based on signature."""

        # Complex signatures need structured output
        if signature.has_complex_outputs():
            if prefer_structured:
                return JSONAdapter()
            else:
                return ChatAdapter()

        # Simple text output
        return ChatAdapter()

    @staticmethod
    def create_agent_with_adapter(
        signature: Signature,
        model: str,
        **kwargs
    ) -> Agent:
        """Create agent with automatically selected adapter."""
        adapter = AdapterSelector.select(signature, model)
        converter = SignatureConverter()

        return converter.create_agent(
            signature=signature,
            model=model,  # Passed directly to pydantic-ai
            adapter=adapter,
            **kwargs
        )
```

#### 3.3.2 Complete Usage Pattern

```python
from logillm.core.signatures import Signature
from logillm.providers.helpers import EnvironmentHelper, AdapterSelector

async def predict_with_signature(signature_str: str, inputs: dict, **kwargs):
    """Complete prediction workflow using pydantic-ai directly."""

    # Parse signature
    signature = Signature.parse(signature_str)

    # Get model from environment or use provided
    model = kwargs.pop('model', None)
    if model is None:
        model = EnvironmentHelper.get_model_from_environment()

    # Create agent with automatic adapter selection
    agent = AdapterSelector.create_agent_with_adapter(
        signature=signature,
        model=model,  # pydantic-ai handles all provider logic
        **kwargs
    )

    # Run prediction
    result = await agent.run(inputs)
    return result.data

# Usage example
result = await predict_with_signature(
    "text: str -> sentiment: str, confidence: float",
    inputs={"text": "I love this product!"},
    model="openai:gpt-4o",  # Optional - uses environment if not provided
    temperature=0.7
)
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
# Provider SDKs (pydantic-ai optional dependencies)
openai = ["pydantic-ai[openai]>=1.0.0"]
anthropic = ["pydantic-ai[anthropic]>=1.0.0"]
google = ["pydantic-ai[google]>=1.0.0"]
groq = ["pydantic-ai[groq]>=1.0.0"]
mistral = ["pydantic-ai[mistral]>=1.0.0"]
bedrock = ["pydantic-ai[bedrock]>=1.0.0"]
vertexai = ["pydantic-ai[vertexai]>=1.0.0"]

# Provider bundles
all-providers = [
    "pydantic-ai[openai,anthropic,google,groq,mistral,bedrock,vertexai]>=1.0.0"
]
common-providers = [
    "pydantic-ai[openai,anthropic,google]>=1.0.0"
]

# Advanced features
processing = ["httpx[http2]>=0.27"]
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

### 3.5 processing Approach and Limitations

#### 3.5.1 Key Decision: processing Delegated to Pydantic-AI

LogiLLM delegates all processing functionality to pydantic-ai's native implementation rather than creating a custom processing layer. This decision is based on fundamental incompatibilities between processing and structured output:

**Why processing and Structured Output Don't Mix:**
1. **pydantic-ai limitation**: `process_text()` only works with text outputs, not structured data
2. **LogiLLM's focus**: Type-safe structured I/O through signatures
3. **Validation challenges**: Partial JSON/structured data is difficult to validate progressively
4. **User expectations**: processing is primarily useful for long text generation, not structured data extraction

#### 3.5.2 How Users Can Access processing

**Option 1: Text-Only Signatures**
```python
# Define a signature without Output fields for text processing
class TextOnlySignature(Signature):
    prompt: str = Input()
    # No Output fields - returns plain text

# Access underlying pydantic-ai agent
agent = create_agent(TextOnlySignature, "openai:gpt-5-mini")
async with agent.run_process("Write a story") as response:
    async for chunk in response.process_text():
        print(chunk, end="")
```

**Option 2: Use Pydantic-AI Directly**
```python
from pydantic_ai import Agent

# For processing-heavy workflows, use pydantic-ai directly
agent = Agent(model="openai:gpt-5-mini")
async with agent.run_process("Generate content") as response:
    async for chunk in response.process_text():
        process(chunk)
```

**Option 3: Hybrid Approach**
```python
# Use LogiLLM for structured data extraction
analysis = predict("document -> summary: str, topics: List[str]")
result = await analysis(document=doc)

# Use pydantic-ai directly for processing generation
agent = Agent(model="openai:gpt-5-mini")
prompt = f"Write an article about {result.topics}"
async with agent.run_process(prompt) as response:
    async for chunk in response.process_text():
        yield chunk
```

#### 3.5.3 Performance Without processing

LogiLLM maintains excellent performance for structured output use cases:
- **Native structured output**: More efficient than parsing text
- **Provider optimization**: Uses each provider's optimal format (JSON mode, tool calling, etc.)
- **Async execution**: Non-blocking for concurrent requests
- **Response caching**: Via pydantic-ai's caching mechanisms

#### 3.5.4 Future Considerations

If user demand justifies it, future versions could add:
- A `process_text()` helper for text-only signatures
- Better documentation of processing patterns
- Examples of hybrid workflows

However, the core philosophy remains: LogiLLM excels at structured I/O, while processing is better handled by pydantic-ai directly.

## 4. Testing Strategy

### 4.1 Unit Tests
- Test signature to agent conversion
- Validate adapter selection logic
- Test environment configuration helpers
- Mock pydantic-ai agents for isolated testing

### 4.2 Integration Tests
- Test with real providers via pydantic-ai (using test API keys)
- Validate multimodal content handling through pydantic-ai
- Test processing and error recovery (handled by pydantic-ai)
- Verify tool calling workflows via pydantic-ai
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### 4.3 Performance Tests
- Benchmark signature conversion overhead
- Measure agent creation latency
- Test concurrent request handling via pydantic-ai
- Validate memory usage of thin adapter layer

### 4.4 Compatibility Tests
- Test with different pydantic-ai versions
- Validate pydantic-ai optional dependency handling
- Test environment variable configuration
- Verify signature parsing compatibility

## 5. Documentation Requirements

### 5.1 API Documentation
 - Complete provider API reference
 - Configuration guide for each provider
 - Model capability matrix

### 5.2 Usage Examples
- Basic completion examples
- Multimodal content examples
- processing examples
- Tool calling examples

### 5.3 Best Practices
- Provider selection guide
- Cost optimization strategies
- Error handling patterns
- Performance tuning

## 6. Success Metrics

### 6.1 Technical Metrics
- 100% test coverage for signature conversion code
- < 10ms signature-to-agent conversion time
- < 5ms adapter selection overhead
- Zero custom provider abstractions

### 6.2 User Experience Metrics
- Direct pydantic-ai model string usage
- Automatic environment configuration
- Transparent signature conversion
- Minimal LogiLLM-specific concepts

### 6.3 Production Metrics
 - Delegate all reliability to pydantic-ai
 - Support all providers supported by pydantic-ai

## 7. Risk Analysis

### 7.1 Technical Risks
- **Risk**: Pydantic-ai API changes
 - **Mitigation**: Pin version; minimal surface area reduces adaptation effort

- **Risk**: Provider SDK compatibility
- **Mitigation**: Use pydantic-ai's optional dependencies directly

- **Risk**: Performance overhead from signature conversion
- **Mitigation**: Minimal conversion logic; cache agents when possible

### 7.2 Operational Risks
- **Risk**: Provider outages affecting users
- **Mitigation**: Fallback providers, retry logic

- **Risk**: Cost overruns from usage
- **Mitigation**: Usage tracking, budget limits

## 8. Conclusion

This design provides a minimal, focused integration with pydantic-ai that maintains LogiLLM's philosophy of structured I/O while delegating all provider complexity to pydantic-ai. LogiLLM provides only signature parsing and conversion, while pydantic-ai handles all provider interactions, multimodal content, tool calling, and production-ready error handling.

**Important Note on processing**: LogiLLM focuses on structured I/O and delegates processing to pydantic-ai's native implementation. processing works only with text outputs, not structured data. Users needing processing should use text-only signatures or pydantic-ai directly. See Section 3.5 for detailed processing approach.

By building ON TOP of pydantic-ai rather than around it, LogiLLM remains lightweight and benefits from pydantic-ai's comprehensive provider ecosystem. Users get the best of both worlds: LogiLLM's signature syntax with pydantic-ai's production-ready provider system.

---

## Appendix A: Model Support

LogiLLM supports all models available through pydantic-ai. Model capabilities, pricing, and metadata are handled by pydantic-ai's provider implementations.

### Model String Format
LogiLLM uses pydantic-ai's model string format directly:
- `"openai:gpt-4o"` - OpenAI GPT-4o
- `"anthropic:claude-3-5-sonnet-20241022"` - Anthropic Claude 3.5 Sonnet
- `"google:gemini-2.0-flash-exp"` - Google Gemini 2.0 Flash

### Supported Providers
All providers supported by pydantic-ai are available:
- OpenAI (including Azure OpenAI)
- Anthropic
- Google (GenAI and Vertex AI)
- Groq, Mistral, Cohere
- Bedrock, HuggingFace
- Local and custom OpenAI-compatible endpoints

Refer to pydantic-ai documentation for complete model listings and capabilities.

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

LogiLLM's performance is primarily determined by pydantic-ai's provider performance. LogiLLM adds minimal overhead:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **LogiLLM Overhead** |
| Signature parsing | < 1ms (p50), < 5ms (p95) | < 10ms | One-time per signature |
| Adapter selection | < 0.1ms (p50), < 1ms (p95) | < 5ms | Pure function call |
| Agent creation | < 1ms (p50), < 5ms (p95) | < 10ms | Delegated to pydantic-ai |
| Input conversion | < 0.5ms (p50), < 2ms (p95) | < 5ms | Minimal processing |
| **Memory Usage** |
| Signature cache | < 10MB | < 50MB | Cached parsed signatures |
| Agent cache | < 20MB | < 100MB | Cached pydantic-ai agents |
| Total LogiLLM overhead | < 30MB | < 150MB | Excluding pydantic-ai |

### Performance Strategy

1. **Minimize Overhead**: Thin adapter layer with minimal processing
2. **Cache Strategically**: Cache parsed signatures and created agents
3. **Delegate Heavy Lifting**: Let pydantic-ai handle all I/O and optimization
4. **Lazy Initialization**: Create agents only when needed
5. **Memory Efficiency**: Use weak references where appropriate

## 10. Memory Management and Resource Lifecycle

### Resource Lifecycle Management

LogiLLM delegates all resource management to pydantic-ai. Connection pooling, memory management, and resource lifecycle are handled by pydantic-ai's provider implementations.

LogiLLM's thin adapter layer has minimal resource requirements:
- Signature parsing: Stateless, no resource management needed
- Agent creation: Lightweight, cached where appropriate
- Adapter selection: Pure functions, no resources

Users can configure pydantic-ai's resource management directly through agent parameters.
