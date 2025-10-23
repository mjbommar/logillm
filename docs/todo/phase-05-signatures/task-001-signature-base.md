# Task 001: Base Signature Class

## Objective
Implement the base Signature class using Pydantic BaseModel as the foundation for all signatures.

## Requirements from Design Doc (Section 3.1)
- Base class extending Pydantic BaseModel
- Class-level attributes for instructions, examples, metadata
- Instance metadata for serialization tracking
- Properties for accessing input/output fields
- Conversion to pydantic-ai output types
- Serialization methods with security considerations

## Implementation Checklist

### Core Class Structure

- [ ] Create `logillm/core/signatures/base.py`

- [ ] Define Signature class extending BaseModel

- [ ] Configure Pydantic ConfigDict with proper settings

- [ ] Add class-level attributes (__signature_instructions__, __signature_examples__, etc.)

- [ ] Add instance metadata using PrivateAttr

### Field Management

- [ ] Implement input_fields property to get input fields

- [ ] Implement output_fields property to get output fields

- [ ] Add field type detection logic using json_schema_extra

### Conversion Methods

- [ ] Implement to_agent_output_type() for pydantic-ai compatibility

- [ ] Create dynamic Pydantic model from output fields

### Serialization

- [ ] Implement model_dump_signature() with sensitive data exclusion

- [ ] Implement model_validate_signature() for loading

- [ ] Add save() method supporting JSON and YAML

- [ ] Add load() class method with format detection

- [ ] Implement signature_hash() for stable identity

### Version Management

- [ ] Add version tracking (__signature_version__)

- [ ] Implement _migrate_version() for compatibility

- [ ] Create migration example (v0.9 to v1.0)

## Test Requirements

### Unit Tests (`tests/unit/signatures/base/test_base.py`)
- Test basic signature creation
- Test field property accessors
- Test ConfigDict settings enforcement
- Test metadata storage
- Test hash generation stability

### Serialization Tests
- Test JSON serialization/deserialization
- Test YAML serialization/deserialization
- Test sensitive field exclusion
- Test version migration
- Test backward compatibility

### Integration Tests
- Test with various field types
- Test with Pydantic v2 features
- Test thread safety
- Test performance (creation <0.5ms)

## Dependencies
- Pydantic v2 (already in project)
- datetime, pathlib, json (standard library)
- yaml (optional, for YAML support)

## Files to Create/Modify
1. `logillm/core/signatures/__init__.py` - Package initialization
2. `logillm/core/signatures/base.py` - Main implementation
3. `tests/unit/signatures/base/test_base.py` - Unit tests
4. `tests/unit/signatures/conftest.py` - Test fixtures

## Acceptance Criteria

- [ ] All properties return correct field sets

- [ ] Serialization round-trips correctly

- [ ] Version migration works

- [ ] No deprecation warnings

- [ ] Type hints complete

- [ ] Thread-safe operations

- [ ] Performance meets SLA (<0.5ms creation)