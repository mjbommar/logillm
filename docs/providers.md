# Provider Integration Guide

This document details provider-specific requirements, limitations, and best practices for LogiLLM v5.

## September 2025 Model Support

All models listed below are actively supported and tested in LogiLLM v5.

### Anthropic Models

| Model | Context Window | Notes |
|-------|----------------|-------|
| claude-opus-4-20250514 | 200k | High capability, slower |
| claude-opus-4-1-20250805 | 200k | Latest Opus, best for complex tasks |
| claude-3-7-sonnet-20250219 | 200k | Balanced performance |
| claude-sonnet-4-20250514 | 200k | Fast, good for most tasks |

**Configuration:**
- Environment: `ANTHROPIC_API_KEY`
- Model format: `anthropic:{model-name}`
- All models support structured output via tool calling

### OpenAI Models

| Model | Context Window | Notes |
|-------|----------------|-------|
| gpt-5 | 128k | Most capable, highest quality |
| gpt-5-mini | 128k | Balanced cost/performance |
| gpt-5-nano | 128k | Fast, economical |
| gpt-4.1 | 128k | Previous generation flagship |
| gpt-4.1-mini | 128k | Previous gen balanced |
| gpt-4.1-nano | 128k | Previous gen fast |

**Configuration:**
- Environment: `OPENAI_API_KEY`
- Model format: `openai:{model-name}`

**⚠️ GPT-5 Token Parameter Requirement:**
GPT-5 models (gpt-5, gpt-5-mini, gpt-5-nano) require `max_completion_tokens` instead of `max_tokens` when using structured output (tools/functions). LogiLLM handles this automatically via `ModelConfig`.

### Google Models

| Model | Context Window | Notes |
|-------|----------------|-------|
| gemini-2.5-pro | 2M | Massive context, best quality |
| gemini-2.5-flash | 1M | Fast with large context |
| gemini-2.0-flash | 1M | Previous gen, still fast |

**Configuration:**
- Environment: `GOOGLE_API_KEY` or `GEMINI_API_KEY`
- Model format: `google-gla:{model-name}` (Google Generative Language API)
- All models support structured output via JSON mode

## Provider-Specific Limitations

### Structured Output Support

All providers support structured output, but through different mechanisms:

- **Anthropic**: Tool calling (function definitions)
- **OpenAI**: Tool calling or response_format
- **Google**: JSON mode with schema

LogiLLM abstracts these differences through the `SignatureAdapter`.

### Parameter Naming Differences

| Provider | Standard Token Param | With Tools/Structured Output |
|----------|---------------------|----------------------------|
| Anthropic | max_tokens | max_tokens |
| OpenAI (non-GPT-5) | max_tokens | max_tokens |
| OpenAI (GPT-5) | max_tokens | max_completion_tokens |
| Google | max_tokens | max_tokens |

### Retry Behavior

- Default `output_retries`: 3
- All models support output validation retries
- GPT-5 models work with standard retry configuration

## Best Practices

### 1. Model Selection

Choose models based on your needs:
- **Complex reasoning**: claude-opus-4.1, gpt-5
- **Fast responses**: gpt-5-nano, gemini-2.0-flash
- **Large context**: gemini-2.5-pro (2M), claude-opus-4.1 (200k)
- **Cost-effective**: gpt-5-nano, gemini-2.0-flash

### 2. Token Configuration

```python
# Standard configuration
DEFAULT_PARAMS = {
    "temperature": 0.3,      # Lower for consistency
    "max_tokens": 8192,      # Default for most tasks
    "output_retries": 3,     # Validation retries
}

# Performance-optimized
PERF_PARAMS = {
    "temperature": 0.1,      # Very consistent
    "max_tokens": 512,       # Faster responses
    "output_retries": 1,     # Fewer retries
}

# Large context tasks
LARGE_CONTEXT_PARAMS = {
    "temperature": 0.3,
    "max_tokens": 8192,      # Allow longer outputs
    "output_retries": 3,
}
```

### 3. Error Handling

Common errors and solutions:

| Error | Cause | Solution |
|-------|-------|----------|
| "max_tokens not supported" | GPT-5 with tools | LogiLLM handles automatically |
| "Content field missing" | Parsing error | Increase output_retries |
| "Exceeded context window" | Input too large | Use model with larger context |
| Timeout | Slow response | Increase timeout or use faster model |

### 4. Testing Strategy

```python
# Quick validation - use default models
DEFAULT_TEST_MODELS = [
    "anthropic:claude-sonnet-4-20250514",  # Fast Anthropic
    "openai:gpt-5-mini",                    # Balanced OpenAI
    "google-gla:gemini-2.5-flash",          # Fast Google
]

# Comprehensive testing - all models
ALL_MODELS = [...] # All 13 models

# Performance testing - fastest models
FAST_MODELS = [
    "anthropic:claude-sonnet-4-20250514",
    "openai:gpt-5-nano",
    "google-gla:gemini-2.0-flash",
]
```

### 5. Parallel Processing

For testing multiple models:
```python
# Run models in parallel for speed
async def test_all_models(models):
    results = await asyncio.gather(*[
        test_model(m) for m in models
    ])
    return results
```

## Migration Notes

### From LogiLLM v4 to v5

- Provider string format unchanged: `provider:model`
- All v4 models still supported
- New models added (GPT-5 series, Gemini 2.5)
- Automatic handling of model-specific requirements

### From Other Frameworks

- DSPy users: Similar signature format, different execution
- LangChain users: Simpler API, type-safe by default
- Raw API users: Automatic retry and validation handling

## Environment Setup

### Required Environment Variables

```bash
# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# OpenAI
export OPENAI_API_KEY="sk-proj-..."

# Google (either one works)
export GOOGLE_API_KEY="AIza..."
export GEMINI_API_KEY="AIza..."  # Alternative
```

### Testing Configuration

```bash
# Run quick validation
pytest tests/integration/providers/test_all_providers.py::TestBasicFunctionality::test_quick_validation

# Test specific provider
pytest tests/integration/providers/test_all_providers.py::TestProviderSpecific -k "anthropic"

# Run all tests (slower)
pytest tests/integration/providers/test_all_providers.py
```

## Troubleshooting

### Issue: GPT-5 validation errors
**Solution**: LogiLLM automatically uses `max_completion_tokens` for GPT-5 with structured output.

### Issue: Slow test execution
**Solution**: Use `test_quick_validation` for fast checks, run full suite in CI.

### Issue: Inconsistent results
**Solution**: Lower temperature (0.1-0.3) for more consistent outputs.

### Issue: State contamination in tests
**Solution**: Use fresh signature classes for each test.

## Future Considerations

- Additional providers (Mistral, Cohere) can be added following the same patterns
- Model-specific optimizations tracked in `ModelConfig`
- Provider capabilities tracked in provider registry
