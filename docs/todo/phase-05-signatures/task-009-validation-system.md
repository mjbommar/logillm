# Task 009: Validation System

## Objective
Add comprehensive validation and type coercion system for signature inputs and outputs.

## Requirements from Design Doc (FR-4 & FR-2.4)
- Type validation for inputs and outputs against annotations
- Clear validation error messages with context
- Strict and coercive validation modes
- Aggregated validation errors
- Type coercion with validation (string to list, fractions, datetime)
- Cross-field validation support
- Runtime validation with bypass options

## Implementation Checklist

### Core Validation Framework

- [ ] Create `logillm/core/signatures/validation.py`

- [ ] Implement SignatureValidator class

- [ ] Support strict and coercive validation modes

- [ ] Add validation context and error aggregation

- [ ] Create validation result types

### Type Validation

- [ ] Validate inputs against input field types

- [ ] Validate outputs against output field types

- [ ] Support all Python type annotations

- [ ] Handle generic types (List, Dict, Optional, Union)

- [ ] Validate nested and complex types

### Type Coercion System

- [ ] Implement string to list parsing (JSON, CSV, bullets)

- [ ] Add fraction parsing (LaTeX: 1/2, mixed: 1 1/2)

- [ ] Support flexible datetime parsing

- [ ] Handle numeric string coercion

- [ ] Add boolean string interpretation

### Constraint Validation

- [ ] Support Pydantic constraints (ge, le, min_length, max_length)

- [ ] Validate regex patterns

- [ ] Handle choice constraints (enums, literals)

- [ ] Support custom validators

- [ ] Add constraint composition

### Error Handling

- [ ] Provide clear, actionable error messages

- [ ] Include field context and expected types

- [ ] Aggregate multiple validation errors

- [ ] Support error formatting and localization

- [ ] Add helpful suggestions for common mistakes

### Cross-Field Validation

- [ ] Support field dependency validation

- [ ] Enable conditional field requirements

- [ ] Add custom cross-field validators

- [ ] Validate field combinations and relationships

- [ ] Support complex business rules

### Runtime Integration

- [ ] Add validate_inputs() method to signatures

- [ ] Add validate_outputs() method to signatures

- [ ] Support validation bypass for debugging

- [ ] Add validation performance monitoring

### Coercion Strategies

- [ ] String list parsing: "a, b, c" -> ["a", "b", "c"]

- [ ] JSON parsing: '["a", "b"]' -> ["a", "b"]

- [ ] Bullet parsing: "• a\n• b" -> ["a", "b"]

- [ ] Fraction parsing: "1/2" -> 0.5, "1 1/2" -> 1.5

- [ ] Date parsing: flexible format support

- [ ] Boolean coercion: "yes", "true", "1" -> True

## Test Requirements

### Unit Tests (`tests/unit/signatures/validation/test_validation.py`)
- Test type validation for all supported types
- Test constraint validation
- Test type coercion strategies
- Test error message generation
- Test validation modes (strict vs coercive)
- Test cross-field validation
- Test performance benchmarks

### Type Coercion Tests
- Test string to list parsing variations
- Test fraction parsing formats
- Test datetime parsing flexibility
- Test numeric coercion edge cases
- Test boolean interpretation variants
- Test coercion failure handling

### Error Handling Tests
- Test validation error aggregation
- Test error message clarity and context
- Test localization support
- Test suggestion generation
- Test error recovery strategies

### Integration Tests
- Test with signature instances
- Test with real model inputs/outputs
- Test with multimodal types
- Test with complex nested structures
- Test validation performance under load

### Performance Tests
- Test validation speed (<0.1ms per field target)
- Test coercion performance
- Test memory usage with large inputs
- Test validation caching effectiveness
- Profile and optimize hot paths

## Dependencies
- Base Signature class (from task-001)
- Field system (from task-002)
- Pydantic validation framework
- typing module for type analysis
- re module for regex patterns
- datetime parsing libraries

## Files to Create/Modify
1. `logillm/core/signatures/validation.py` - Main implementation
2. Update `logillm/core/signatures/base.py` - Add validation methods
3. `logillm/core/signatures/__init__.py` - Export validation classes
4. `tests/unit/signatures/validation/test_validation.py` - Unit tests
5. Create `tests/resources/validation/` - Test cases and data

## Acceptance Criteria

- [ ] All type validations work correctly with proper error messages

- [ ] Type coercion handles common input formats gracefully

- [ ] Validation errors provide clear, actionable feedback

- [ ] Cross-field validation supports complex business rules

- [ ] Performance meets targets (<0.1ms per field)

- [ ] Strict and coercive modes behave correctly

- [ ] Validation bypass works for debugging scenarios

- [ ] Error aggregation prevents information loss

- [ ] Type coercion preserves data integrity

- [ ] Integration with signatures is seamless

- [ ] Type hints complete and accurate

- [ ] No deprecation warnings

- [ ] Thread-safe validation operations

- [ ] Comprehensive documentation with examples

- [ ] Localization support for error messages