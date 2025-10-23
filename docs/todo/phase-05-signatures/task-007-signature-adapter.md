# Task 007: Signature Adapter

## Objective
Create adapter for pydantic-ai agent integration, enabling seamless conversion between signatures and agents.

## Requirements from Design Doc (Section 3.5 & FR-6.2)
- SignatureAdapter class for pydantic-ai integration
- Convert signatures to pydantic-ai agents with proper configuration
- Build system prompts from signature metadata
- Add examples as few-shot demonstrations
- Support agent output type generation
- Integration with provider system

## Implementation Checklist

### Core Adapter Class

- [ ] Create `logillm/core/signatures/adapter.py`

- [ ] Implement SignatureAdapter class with static methods

- [ ] Add to_agent() method for signature conversion

- [ ] Support agent configuration parameters

- [ ] Handle model specification and validation

### Agent Conversion

- [ ] Extract output type from signature output fields

- [ ] Create dynamic Pydantic model for agent result_type

- [ ] Build system prompt from signature instructions and fields

- [ ] Configure agent with proper parameters

- [ ] Handle agent kwargs and customization

### System Prompt Generation

- [ ] Implement _build_system_prompt() helper method

- [ ] Use signature instructions if available

- [ ] Generate default instructions from field metadata

- [ ] Include field descriptions and constraints

- [ ] Format prompts for optimal model performance

### Example Integration

- [ ] Implement _add_examples_to_agent() helper

- [ ] Convert signature examples to agent demonstrations

- [ ] Format examples for few-shot learning

- [ ] Support different example formatting strategies

- [ ] Handle multimodal examples properly

### Output Type Creation

- [ ] Enhance to_agent_output_type() in base Signature

- [ ] Create dynamic models with proper field types

- [ ] Preserve field constraints and validation

- [ ] Support nested and complex output types

- [ ] Handle optional fields and defaults

### Provider Integration

- [ ] Support model string specifications

- [ ] Validate model availability

- [ ] Handle provider-specific configurations

- [ ] Support model fallbacks and retries

- [ ] Add provider capability checks

### Advanced Features

- [ ] Handle tool integration if needed

- [ ] Add dependency injection support

- [ ] Support agent middleware and hooks

- [ ] Enable agent customization callbacks

## Test Requirements

### Unit Tests (`tests/unit/signatures/adapter/test_adapter.py`)
- Test signature to agent conversion
- Test system prompt generation
- Test output type creation
- Test example integration
- Test model specification handling
- Test error handling for invalid signatures

### Integration Tests
- Test with real pydantic-ai agents
- Test with different model providers
- Test with multimodal signatures
- Test with complex output types
- Test example-based few-shot learning

### System Prompt Tests
- Test prompt generation from instructions
- Test default prompt creation
- Test field description inclusion
- Test prompt formatting and structure
- Test multilingual prompt support

### Output Type Tests
- Test dynamic model creation
- Test type preservation and validation
- Test constraint enforcement
- Test nested type handling
- Test optional field support

### Performance Tests
- Test conversion speed (<5ms target)
- Test memory usage with large signatures
- Test agent creation performance
- Profile hot paths and optimize

## Dependencies
- Base Signature class (from task-001)
- Example management (from task-006)
- pydantic-ai Agent class
- pydantic create_model for dynamic types
- Provider system integration

## Files to Create/Modify
1. `logillm/core/signatures/adapter.py` - Main implementation
2. `logillm/core/signatures/__init__.py` - Export SignatureAdapter
3. `tests/unit/signatures/adapter/test_adapter.py` - Unit tests
4. `tests/integration/adapters/signature/test_signature_adapter.py` - Integration tests
5. Update base Signature class for agent compatibility

## Acceptance Criteria

- [ ] Signatures convert to functional pydantic-ai agents

- [ ] System prompts generate appropriate model behavior

- [ ] Output types preserve signature field specifications

- [ ] Examples integrate correctly for few-shot learning

- [ ] Model specifications work with provider system

- [ ] Error handling provides clear feedback

- [ ] Performance meets SLA (<5ms conversion)

- [ ] Agent behavior matches signature intent

- [ ] Multimodal types convert properly

- [ ] Type hints complete and accurate

- [ ] No deprecation warnings

- [ ] Thread-safe operations

- [ ] Comprehensive documentation with examples

- [ ] Integration tests pass with real models
