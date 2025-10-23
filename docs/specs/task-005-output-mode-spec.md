# Task 005 - Output Mode Mapping Test Specification

## Overview
Test specification for LogiLLM output mode mapping to pydantic-ai's structured output capabilities. This ensures consistent output handling across all providers and graceful fallback when structured outputs are not available.

## Test Categories

### 1. Basic Output Type Creation
- Test simple output types (str, int, float, bool)
- Test complex output types (dict, list, dataclasses)
- Test nested output structures
- Test output with constraints (min/max, regex, etc.)
- Test optional vs required outputs

### 2. Structured Output Detection
- Test structured output capability detection for OpenAI
- Test structured output capability detection for Anthropic
- Test structured output capability detection for Google
- Test fallback detection for unsupported models
- Test model-specific structured output settings

### 3. Schema Generation
- Test Pydantic model generation from signatures
- Test JSON schema generation for structured outputs
- Test field validation and constraints
- Test type coercion and conversion
- Test enum and literal handling

### 4. Provider-Specific Mapping
- Test OpenAI structured output (response_format)
- Test Anthropic tool-based outputs
- Test Google structured output support
- Test graceful degradation to text parsing
- Test provider capability flags

### 5. Output Parsing and Validation
- Test structured JSON parsing
- Test text-based parsing fallback
- Test validation against schema
- Test error handling for invalid outputs
- Test retry logic for parsing failures

### 6. Complex Output Scenarios
- Test Union types in outputs
- Test Optional fields handling
- Test List and Dict outputs
- Test nested object structures
- Test custom type outputs

### 7. Fallback Mechanisms
- Test automatic fallback to text parsing
- Test explicit fallback configuration
- Test parsing strategies (JSON, XML, text)
- Test error recovery and retries
- Test partial output recovery

### 8. Integration with Pydantic-AI
- Test pydantic-ai Agent integration
- Test schema registration with models
- Test streaming with structured outputs
- Test tool/function calling for outputs
- Test response validation

### 9. Performance and Optimization
- Test caching of output schemas
- Test schema generation performance
- Test parsing performance across modes
- Test memory efficiency
- Test concurrent output handling

### 10. Error Handling
- Test malformed output recovery
- Test type mismatch handling
- Test missing field handling
- Test extra field handling
- Test validation error messages

## Test Data Requirements

### Sample Signatures
```python
# Simple output
simple_sig = "text -> summary: str"

# Complex output
complex_sig = "text -> summary: str, sentiment: Literal['positive', 'negative', 'neutral'], confidence: float"

# Nested output
nested_sig = "query -> results: list[dict[str, Any]], metadata: dict"

# Constrained output
constrained_sig = "number -> result: float[ge=0, le=1]"
```

### Sample Models
- OpenAI: gpt-5-mini (supports structured output)
- Anthropic: claude-sonnet-4-20250514 (tool-based structured output)
- Google: gemini-2.5-flash (JSON mode support)
- Test model: mock model without structured output support

## Expected Behaviors

### With Structured Output Support
1. Signature creates Pydantic model
2. Model registered with provider
3. Provider returns structured JSON
4. Direct validation against schema
5. Type-safe output returned

### Without Structured Output Support
1. Signature creates Pydantic model
2. Fallback to text instructions
3. Provider returns text response
4. Parse text to extract fields
5. Validate and convert to output type

## Test Implementation Guidelines

### Setup
- Create test fixtures for various signature types
- Mock provider responses for deterministic testing
- Create real integration tests with actual models

### Assertions
- Verify output type matches signature
- Check structured output flags set correctly
- Validate schema generation accuracy
- Ensure fallback works transparently
- Confirm error messages are helpful

### Edge Cases
- Empty outputs
- Very large outputs
- Malformed JSON in text
- Mixed structured/unstructured content
- Timeout during parsing

## Success Criteria

1. **100% Coverage**: All output scenarios tested
2. **Provider Parity**: Consistent behavior across providers
3. **Graceful Fallback**: No failures when structured output unavailable
4. **Performance**: Schema generation < 10ms
5. **Reliability**: 100% parsing success for valid outputs
6. **Error Recovery**: Clear errors and recovery strategies

## Test File Structure
```
tests/
├── adapters/output/test_output_mode_mapping.py          # Main test suite
├── fixtures/
│   ├── output_signatures.py             # Sample signatures
│   └── provider_responses.py            # Mock responses
└── integration/
    └── modules/output/test_output_modes_real.py        # Real model tests
```

## Dependency Requirements
- pytest
- pytest-asyncio (for async tests)
- pydantic-ai (core dependency)
- Mock providers for unit tests
- Real API keys for integration tests
