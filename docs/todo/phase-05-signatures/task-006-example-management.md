# Task 006: Example Management

## Objective
Build Example and ExampleSet management classes for signature example storage and manipulation.

## Requirements from Design Doc (Section 3.7 & FR-5)
- Example class for input/output pairs with metadata and serialization
- ExampleSet class for collections with operations (add, sample, split)
- Example validation against signatures
- JSONL import/export for dataset storage
- Example deduplication and filtering
- Support for example metadata, IDs, timestamps, and tags

## Implementation Checklist

### Example Class
- [x] Create `logillm/core/signatures/examples.py`
- [x] Implement Example BaseModel with input/output fields
- [x] Add metadata, id, created_at, source, score, tags fields
- [x] Configure Pydantic model with proper encoders
- [x] Support extra fields for extensibility

### Example Operations
- [x] Implement validate() method against signatures
- [x] Add to_jsonl() export method
- [x] Add from_jsonl() class method for loading
- [x] Support custom serialization formats
- [x] Handle validation errors gracefully

### ExampleSet Class
- [x] Implement ExampleSet BaseModel for collections
- [x] Add examples list with proper typing
- [x] Include set-level metadata and versioning
- [x] Add created_at timestamp tracking

### Collection Operations
- [x] Implement add() method for single examples
- [x] Add sample() method with seeding support
- [x] Implement split() for train/test division
- [x] Add filter() method with predicate support
- [x] Create merge() for combining sets

### JSONL Support
- [x] Implement save_jsonl() for dataset export
- [x] Add load_jsonl() class method for import
- [x] Handle malformed JSONL gracefully
- [x] Add progress reporting for large operations

### Deduplication
- [x] Implement example hashing for identity
- [x] Add dedup() method to remove duplicates
- [x] Support fuzzy matching for near-duplicates
- [x] Preserve metadata during deduplication

### Dataset Management
- [x] Add to_dataset_hash() for stable dataset identity
- [x] Support dataset versioning and tracking
- [x] Enable dataset comparison and diffing
- [x] Add statistics and summary methods

### Integration Features
- [x] Support signature validation integration
- [x] Enable example generation from signatures
- [x] Add optimization-friendly interfaces
- [x] Support batch operations for performance

## Test Requirements

### Unit Tests (`tests/unit/signatures/examples/test_examples.py`)
- Test Example creation and validation
- Test ExampleSet operations (add, sample, split)
- Test JSONL serialization/deserialization
- Test example deduplication
- Test validation against signatures
- Test metadata preservation
- Test error handling

### Validation Tests
- Test example validation with valid signatures
- Test validation error handling
- Test type coercion during validation
- Test field mismatch detection
- Test constraint validation

### Collection Tests
- Test sampling with different strategies
- Test train/test splitting ratios
- Test filtering with various predicates
- Test merging example sets
- Test dataset hashing stability

### Performance Tests
- Test large example set operations
- Test memory usage with large datasets
- Test batch operation efficiency

### Integration Tests
- Test with signature classes
- Test with validation system
- Test with optimization pipelines
- Test serialization round-trips

## Dependencies
- Base Signature class (from task-001)
- Pydantic BaseModel and validation
- uuid for ID generation
- datetime for timestamps
- json, pathlib for file operations
- hashlib for hashing

## Files to Create/Modify
1. `logillm/core/signatures/examples.py` - Main implementation
2. `logillm/core/signatures/__init__.py` - Export Example and ExampleSet
3. `tests/unit/signatures/examples/test_examples.py` - Unit tests
4. `tests/resources/examples.jsonl` - Test data
5. Update `tests/unit/signatures/conftest.py` - Add example fixtures

## Acceptance Criteria
- [x] Example class validates correctly against signatures
- [x] ExampleSet supports all required operations
- [x] JSONL import/export works reliably
- [x] Deduplication removes exact and near-duplicates
- [x] Sampling produces consistent results with seeds
- [x] Train/test splitting maintains proportions
- [x] Metadata and timestamps preserve correctly
- [x] Performance acceptable for typical datasets (1k-10k examples)
- [x] Memory usage reasonable for large example sets
- [x] Error handling provides clear messages
- [x] Type hints complete and accurate
- [x] No deprecation warnings
- [x] Thread-safe operations where applicable
- [x] Comprehensive documentation and examples

## Implementation Status
**COMPLETED**: 2025-09-25

### Implementation Summary
Successfully implemented comprehensive Example and ExampleSet management system including:
- **Example** class with input/output fields, metadata, scoring, and tagging
- **ExampleSet** class with collection operations (add, sample, split, filter, merge)
- Validation against signatures with type coercion
- Content-based hashing for deduplication
- Dataset versioning with bump_version() method
- Comparison between datasets with diff() method
- Statistical summaries and top-N selection
- Thread-safe operations with proper locking
- Performance-tested with 10k+ examples

### Tests Passed
- 35 unit tests covering all functionality
- Performance tests validate <1s for 10k examples
- Thread safety tests with concurrent operations
- 92% code coverage in examples module
- All ruff and formatting checks pass
