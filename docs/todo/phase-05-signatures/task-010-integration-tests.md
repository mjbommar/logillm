# Task 010: Integration Tests

## Objective
Integration tests with providers and real models to validate the complete signature system functionality.

## Requirements from Design Doc (Section 5 & Testing Strategy)
- Test with pydantic-ai agents and real models
- Test with all providers (Anthropic, OpenAI, Google)
- Test with adapters and optimization system
- Test multimodal types with real models
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`
- Performance testing and profiling
- End-to-end workflow validation

## Implementation Checklist

### Provider Integration Tests

- [ ] Create `tests/integration/signatures/providers/test_provider_integration.py`

- [ ] Test signature to agent conversion with Anthropic models

- [ ] Test signature to agent conversion with OpenAI models

- [ ] Test signature to agent conversion with Google models

- [ ] Validate model responses match signature output types

- [ ] Test error handling with model failures

### Real Model Tests

- [ ] Test basic string signatures with real models

- [ ] Test complex typed signatures with validation

- [ ] Test multimodal signatures (Image, Audio, etc.)

- [ ] Test signatures with examples and few-shot learning

- [ ] Validate output type coercion and validation

### Adapter Integration

- [ ] Test with JSON adapter integration

- [ ] Test with XML adapter integration

- [ ] Test with Markdown adapter integration

- [ ] Test with YAML adapter integration

- [ ] Validate format-specific output generation

- [ ] Test adapter fallbacks and error handling

### Example and Few-Shot Tests

- [ ] Test signatures with example sets

- [ ] Validate few-shot learning effectiveness

- [ ] Test example validation against real outputs

- [ ] Test example generation and quality

- [ ] Measure few-shot vs zero-shot performance

### Performance Integration Tests

- [ ] Benchmark end-to-end signature execution

- [ ] Test with large input/output datasets

- [ ] Measure parsing + validation + execution time

- [ ] Profile memory usage patterns

- [ ] Test concurrent signature execution

### Optimization Integration

- [ ] Test signature optimization workflows

- [ ] Validate instruction optimization results

- [ ] Test example optimization and selection

- [ ] Test hyperparameter optimization integration

- [ ] Measure optimization effectiveness

### Multimodal Integration Tests

- [ ] Test Image signatures with vision models

- [ ] Test Audio signatures with audio models

- [ ] Test Document processing signatures

- [ ] Validate multimodal input handling

- [ ] Test multimodal output generation

### Workflow Tests

- [ ] Test complete user workflows (create -> execute -> optimize)

- [ ] Test signature serialization -> deserialization -> execution

- [ ] Test signature modification and evolution

- [ ] Test batch processing workflows

- [ ] Validate error recovery in workflows

### Edge Case Testing

- [ ] Test with very large inputs/outputs

- [ ] Test with malformed inputs

- [ ] Test with network failures

- [ ] Test with rate limiting

- [ ] Test with model unavailability

## Test Requirements

### Integration Test Structure

- [ ] Use real API keys and models (with cost controls)

- [ ] Implement test data fixtures and samples

- [ ] Add test isolation and cleanup

- [ ] Support CI/CD integration test runs

- [ ] Add performance benchmarking

### Model Coverage

- [ ] Test with Anthropic Claude Sonnet 4

- [ ] Test with OpenAI GPT-5 Mini

- [ ] Test with Google Gemini 2.5 Flash

- [ ] Test provider fallbacks and retries

- [ ] Validate model-specific behavior

### Cost Management

- [ ] Implement test cost monitoring

- [ ] Add input/output size limits for tests

- [ ] Use caching to reduce API calls

- [ ] Set daily spending limits

- [ ] Monitor and report test costs

### CI/CD Integration

- [ ] Configure integration test environments

- [ ] Add nightly integration test runs

- [ ] Implement test result reporting

- [ ] Set up performance regression detection

- [ ] Add integration test status badges

## Dependencies
- All signature system components (tasks 001-009)
- Provider system integration
- Real model API access and credentials
- pydantic-ai integration
- Test fixtures and sample data

## Files to Create/Modify
1. `tests/integration/signatures/` - Integration test directory
2. `tests/integration/signatures/providers/test_provider_integration.py` - Provider tests
3. `tests/integration/signatures/multimodal/test_multimodal_integration.py` - Multimodal tests
4. `tests/integration/signatures/workflows/test_workflow_integration.py` - End-to-end tests
5. `tests/integration/signatures/test_performance_integration.py` - Performance tests
6. `tests/integration/signatures/conftest.py` - Integration test fixtures
7. `tests/resources/integration/` - Test data and samples
8. Update CI configuration for integration tests

## Acceptance Criteria

- [ ] All signature types execute successfully with real models

- [ ] Output validation works correctly with model responses

- [ ] Multimodal signatures handle real media files

- [ ] Few-shot examples improve model performance measurably

- [ ] Performance meets or exceeds SLA targets

- [ ] Error handling provides recovery paths

- [ ] Integration tests run reliably in CI/CD

- [ ] Cost monitoring prevents budget overruns

- [ ] Test coverage includes all major workflows

- [ ] Performance regressions are detected automatically

- [ ] Documentation includes integration examples

- [ ] Tests pass with all supported provider models

- [ ] Concurrent execution works without conflicts

- [ ] Memory usage stays within acceptable limits

- [ ] Test results provide actionable feedback
