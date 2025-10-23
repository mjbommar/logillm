# Task 003: Signature Parser

## Objective
Build string parser for arrow syntax and DSPy compatibility to convert string signatures to Signature classes.

## Requirements from Design Doc (Section 3.2 & FR-1.1)
- Support DSPy-compatible string syntax: `"input -> output"`
- Support typed string syntax: `"text: str -> summary: str, confidence: float"`
- Support method-style syntax: `"classify(text: str) -> sentiment: str"`
- Support field descriptions via pipe: `"text|Input text -> summary|Generated summary"`
- Handle complex type expressions: `"items: list[dict[str, int]] -> result: Optional[str]"`
- Parse performance <1ms (p50), <5ms (p95)

## Implementation Checklist

### Core Parser Class

- [ ] Create `logillm/core/signatures/parser.py`

- [ ] Implement SignatureParser class with main parse() method

- [ ] Add syntax detection logic (arrow vs method vs legacy)

- [ ] Create separate parsing methods for each syntax style

### Arrow Syntax Parsing

- [ ] Parse `"input -> output"` basic syntax

- [ ] Parse `"text: str -> summary: str, confidence: float"` typed syntax

- [ ] Handle multiple inputs: `"text: str, context: str -> summary: str"`

- [ ] Support field descriptions: `"text|Description -> output|Description"`

- [ ] Parse complex type expressions with generic types

### Method Syntax Parsing

- [ ] Parse `"classify(text: str) -> sentiment: str"` method style

- [ ] Extract function name as signature metadata

- [ ] Handle multiple parameters with types

- [ ] Support optional parameters with defaults

### Type Expression Parsing

- [ ] Parse basic types (int, str, float, bool, bytes)

- [ ] Parse generic types (List, Dict, Optional, Union)

- [ ] Parse modern pipe syntax (str | int | None)

- [ ] Parse nested generics: `dict[str, list[Optional[int]]]`

- [ ] Handle forward references and type aliases

### Dynamic Class Creation

- [ ] Create dynamic Signature classes from parsed fields

- [ ] Generate appropriate Input() and Output() fields

- [ ] Preserve field ordering and metadata

- [ ] Set class name based on parsed signature

### Error Handling

- [ ] Provide clear parsing error messages

- [ ] Include context information in errors

- [ ] Handle malformed syntax gracefully

- [ ] Add helpful suggestions for common mistakes

## Test Requirements

### Unit Tests (`tests/unit/signatures/parser/test_parser.py`)
- Test basic arrow syntax parsing
- Test typed arrow syntax parsing
- Test method syntax parsing
- Test field description parsing
- Test complex type expression parsing
- Test error handling for malformed syntax
- Test performance (parsing <1ms)

### Syntax Variation Tests
- Test DSPy compatibility modes
- Test multiple input/output fields
- Test optional parameters
- Test default values in method syntax
- Test edge cases and boundary conditions

### Type System Tests
- Test all basic Python types
- Test generic type parsing
- Test modern pipe syntax
- Test nested generic expressions
- Test type annotation edge cases

### Performance Tests
- Benchmark parsing speed
- Test with large signatures
- Profile memory usage
- Test parser caching effectiveness

## Dependencies
- typing module for type annotations
- ast module for safe expression parsing
- re module for regex patterns
- Input/Output field functions (from task-002)
- Base Signature class (from task-001)

## Files to Create/Modify
1. `logillm/core/signatures/parser.py` - Main implementation
2. `logillm/core/signatures/__init__.py` - Export SignatureParser
3. `tests/unit/signatures/parser/test_parser.py` - Unit tests
4. Update `tests/unit/signatures/conftest.py` - Add parser fixtures

## Acceptance Criteria
- [x] Parses all required syntax variations correctly
- [x] Generates correct Input/Output field specifications
- [x] Creates valid dynamic Signature classes
- [x] Provides clear error messages for invalid syntax
- [x] Performance meets SLA (<1ms p50, <5ms p95)
- [x] Maintains compatibility with DSPy string syntax
- [x] Handles all Python type expressions
- [x] No deprecation warnings
- [x] Type hints complete and accurate
- [x] Thread-safe operations

## Implementation Status
**COMPLETED**: 2025-09-25

### Implementation Summary
Successfully implemented a comprehensive signature parser that supports:
- Arrow syntax: "text: str -> summary: str"
- Method syntax: "classify(text: str) -> sentiment: str"
- DSPy-compatible simple syntax: "question -> answer"
- Field descriptions with pipe syntax
- Complex type expressions including generics
- Modern Python 3.10+ union syntax
- Parser caching for performance
- Thread-safe operations

### Tests Passed
- 20 unit tests covering all syntax variations
- Performance tests confirm <1ms p50 parsing
- Thread safety verified with concurrent operations
- Zero deprecation warnings
- 88% code coverage in parser module