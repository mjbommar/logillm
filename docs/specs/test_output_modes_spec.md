# Test Specification: Output Mode Mapping (Task 005)

## Overview
Complete test specification for LogiLLM's output mode mapping functionality that bridges LogiLLM signatures to pydantic-ai's structured output capabilities.

## Test Categories

### 1. Structured Output Detection

#### Test: Provider Capability Detection
- **Purpose**: Verify correct detection of structured output support across providers
- **Test Cases**:
  - OpenAI models (GPT-5, GPT-5 Mini, GPT-4.1) → supports structured output
  - Anthropic models (Claude Sonnet 4, Claude Opus 4.1) → supports via tool calling
  - Google models (Gemini 2.5 Flash/Pro) → supports JSON mode
  - Test model → no support, falls back to text parsing
  - Unknown providers → defaults to no support

#### Test: Tool Calling Detection
- **Purpose**: Verify detection of tool/function calling capabilities
- **Test Cases**:
  - OpenAI models → supports tools
  - Anthropic models → supports tools
  - Google models → supports tools
  - Test model → no tool support

### 2. Output Type Creation

#### Test: Simple Output Types
- **Purpose**: Verify creation of basic Pydantic models from signatures
- **Test Cases**:
  - Single string output → BaseModel with one field
  - Multiple typed outputs → BaseModel with all fields
  - Constraints preserved (ge, le, min_length, etc.)

#### Test: Complex Output Types
- **Purpose**: Verify handling of complex type annotations
- **Test Cases**:
  - Literal types → enum constraints in schema
  - Union types (str | int) → proper type annotation
  - List/Dict types → complex type preservation
  - Nested structures → recursive type creation
  - Optional fields → nullable with defaults

### 3. Schema Generation

#### Test: JSON Schema Creation
- **Purpose**: Verify correct JSON schema for structured output APIs
- **Test Cases**:
  - All field types represented correctly
  - Descriptions included from field metadata
  - Constraints mapped to JSON schema (min, max, enum)
  - Required vs optional fields marked correctly

#### Test: Provider-Specific Schema Formats
- **Purpose**: Verify schema adaptation for different providers
- **Test Cases**:
  - OpenAI → response_format with JSON schema
  - Anthropic → tool definition format
  - Google → JSON mode configuration

### 4. Output Configuration

#### Test: Mode Selection
- **Purpose**: Verify correct output mode based on model and type
- **Test Cases**:
  - Structured output supported + complex type → mode: "structured"
  - Structured output supported + string type → mode: "text"
  - No structured support + any type → mode: "text" with parser
  - Force fallback flag → mode: "fallback"

#### Test: Configuration Generation
- **Purpose**: Verify complete configuration for pydantic-ai
- **Test Cases**:
  - Schema included when structured mode
  - Parser strategy when text mode
  - Response format for OpenAI
  - Tool usage flags for Anthropic
  - JSON mode for Google

### 5. Response Parsing

#### Test: Structured Response Parsing
- **Purpose**: Verify parsing of provider structured responses
- **Test Cases**:
  - Valid JSON object → parsed correctly
  - Nested structures → preserved
  - Arrays → converted to lists
  - Type coercion → handled by Pydantic

#### Test: Text Fallback Parsing
- **Purpose**: Verify text parsing when structured unavailable
- **Test Cases**:
  - Key-value format (key: value) → extracted
  - JSON in markdown blocks → extracted
  - XML-style tags → parsed
  - Malformed JSON → repaired if possible
  - Single field output → entire text as value

#### Test: XML Response Parsing
- **Purpose**: Verify XML parsing for Anthropic preferences
- **Test Cases**:
  - XML tags → field extraction
  - Nested XML → structure preservation
  - Mixed content → text extraction

### 6. Validation and Recovery

#### Test: Output Validation
- **Purpose**: Verify validation against signature constraints
- **Test Cases**:
  - Valid data → passes validation
  - Type mismatches → validation error
  - Constraint violations → helpful errors
  - Missing required fields → error with field names
  - Extra fields → ignored or error based on config

#### Test: Partial Output Recovery
- **Purpose**: Verify graceful handling of incomplete responses
- **Test Cases**:
  - Missing optional fields → use defaults
  - Missing required fields → type-appropriate defaults
  - Partial JSON → best-effort parsing
  - Malformed output → fallback to text extraction

#### Test: Retry Logic
- **Purpose**: Verify retry behavior for parsing failures
- **Test Cases**:
  - Transient parsing errors → retry up to max
  - Persistent errors → fail after max retries
  - Successful retry → return parsed output
  - Exponential backoff → if configured

### 7. Streaming Support

#### Test: Progressive Validation
- **Purpose**: Verify streaming chunk validation
- **Test Cases**:
  - Partial JSON chunks → validate when complete
  - Incremental field updates → yield valid partials
  - Incomplete structures → buffer until valid
  - Stream completion → final validation

#### Test: Format-Specific Streaming
- **Purpose**: Verify streaming for different formats
- **Test Cases**:
  - JSON streaming → bracket balance checking
  - XML streaming → tag completion detection
  - Text streaming → immediate yield

### 8. Integration Tests

#### Test: Agent Creation with Output Types
- **Purpose**: Verify end-to-end agent creation
- **Test Cases**:
  - Simple signature → agent with correct output type
  - Complex signature → agent with nested output model
  - Test model → mock agent with schema
  - Real models → actual pydantic-ai agents

#### Test: Real Model Execution
- **Purpose**: Verify actual API calls (integration only)
- **Test Cases**:
  - OpenAI structured output → returns valid schema
  - Anthropic tool output → returns structured data
  - Google JSON mode → returns parsed JSON
  - Fallback scenario → text parsed correctly

### 9. Performance Tests

#### Test: Schema Caching
- **Purpose**: Verify schema generation performance
- **Test Cases**:
  - Same signature → reuse cached schema
  - Different signatures → unique schemas
  - Cache invalidation → on signature changes

#### Test: Parsing Performance
- **Purpose**: Compare parsing strategy performance
- **Test Cases**:
  - Structured vs text parsing speed
  - Large response handling
  - Concurrent parsing operations

### 10. Error Handling

#### Test: Malformed Responses
- **Purpose**: Verify robust error handling
- **Test Cases**:
  - Invalid JSON → repair attempt
  - Truncated responses → partial recovery
  - Type conversion errors → clear messages
  - Encoding issues → handled gracefully

#### Test: Provider Errors
- **Purpose**: Verify handling of provider-specific errors
- **Test Cases**:
  - Rate limits → proper error propagation
  - Invalid schema → fallback to text
  - Unsupported features → graceful degradation

## Acceptance Criteria

### Must Have
- [x] All provider models correctly detected for structured output support
- [x] Output types created from signatures with all constraints
- [x] JSON schemas generated correctly for all field types
- [x] Structured output works with OpenAI, Anthropic, Google
- [x] Text parsing fallback works for any model
- [x] Validation enforces signature constraints
- [x] Clear error messages for validation failures

### Should Have
- [x] XML parsing for Anthropic preferences
- [x] Partial output recovery with defaults
- [ ] Streaming validation (not fully tested)
- [x] Performance optimization through caching
- [x] Multiple parsing strategies (JSON, XML, text)

### Nice to Have
- [ ] Custom parser plugins
- [ ] Schema versioning
- [ ] Response transformation hooks
- [ ] Output format negotiation

## Test Data Requirements

### Input Fixtures
- Simple signatures (single output)
- Complex signatures (multiple typed outputs)
- Nested signatures (lists, dicts)
- Constrained signatures (ranges, patterns)
- Optional signatures (nullable fields)

### Expected Outputs
- Valid Pydantic models
- JSON schemas
- Parsed responses (JSON, XML, text)
- Error messages
- Provider configurations

## Dependencies
- pydantic >= 2.0
- pydantic-ai
- pytest
- pytest-asyncio for async tests
- Mock providers for unit tests

## Notes
- Tests should work with both mock and real providers
- Integration tests require API keys (skip if not available)
- Performance tests should have reasonable thresholds
- All tests must be deterministic and repeatable