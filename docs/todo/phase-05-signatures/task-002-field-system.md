# Task 002: Field System

## Objective
Create Input() and Output() field functions with metadata support for signature field creation.

## Requirements from Design Doc (Section 3.3)
- Input() and Output() field factory functions
- Support for default values, descriptions, and Pydantic constraints
- Metadata storage in json_schema_extra for field type identification
- Full integration with Pydantic Field system
- Support for all Pydantic validation features

## Implementation Checklist

### Field Factory Functions

- [ ] Create `logillm/core/signatures/fields.py`

- [ ] Implement Input() function with default, description, and constraints

- [ ] Implement Output() function with same parameter support

- [ ] Add field type marking in json_schema_extra

- [ ] Support all Pydantic constraints (ge, le, min_length, max_length, etc.)

### Metadata System

- [ ] Store field type in `__logillm_field_type` metadata key

- [ ] Preserve description in metadata for prompt generation

- [ ] Allow custom metadata through kwargs

- [ ] Ensure compatibility with Pydantic Field parameters

### Type Support

- [ ] Support all basic Python types (int, str, float, bool, bytes)

- [ ] Support generic types (List, Dict, Optional, Union)

- [ ] Support modern pipe syntax (str | int)

- [ ] Support nested generics and complex type expressions

### Integration Points

- [ ] Integrate with base Signature class field detection

- [ ] Ensure compatibility with Pydantic validation

- [ ] Support serialization/deserialization of field metadata

- [ ] Enable field introspection for optimization

## Test Requirements

### Unit Tests (`tests/unit/signatures/fields/test_fields.py`)
- Test Input() field creation with various parameters
- Test Output() field creation with various parameters
- Test field metadata preservation
- Test constraint validation enforcement
- Test type annotation compatibility
- Test default value handling

### Field Type Detection Tests
- Test field type marking in metadata
- Test field classification in signature classes
- Test field ordering preservation
- Test optional vs required field handling

### Constraint Tests
- Test numeric constraints (ge, le, gt, lt)
- Test string constraints (min_length, max_length, pattern)
- Test custom validators
- Test constraint error messages

### Integration Tests
- Test with signature base class
- Test field serialization/deserialization
- Test with complex type annotations
- Test performance (field creation <0.1ms)

## Dependencies
- Pydantic Field and FieldInfo
- Type annotation utilities (typing module)
- Base Signature class (from task-001)

## Files to Create/Modify
1. `logillm/core/signatures/fields.py` - Main implementation
2. `logillm/core/signatures/__init__.py` - Export Input/Output functions
3. `tests/unit/signatures/fields/test_fields.py` - Unit tests
4. Update `tests/unit/signatures/conftest.py` - Add field fixtures

## Acceptance Criteria

- [ ] Input() creates fields with correct metadata

- [ ] Output() creates fields with correct metadata

- [ ] All Pydantic constraints work correctly

- [ ] Field type detection works in signature classes

- [ ] Metadata serialization round-trips correctly

- [ ] No deprecation warnings

- [ ] Type hints complete and accurate

- [ ] Performance meets SLA (<0.1ms per field)

- [ ] Compatible with all supported Python versions