# Test Specification: Execution Modes (Task 003)

## Overview
Comprehensive test suite for LogiLLM v5 execution modes covering single, multi-completion (n), batch, and parallel execution capabilities.

## Test Categories

### 1. Single Execution Tests
Tests for single prediction/completion mode.

#### Test 1.1: Basic Single Execution
- **Purpose**: Verify basic single execution works correctly
- **Input**: Simple text classification task
- **Expected**: Single output matching expected type
- **Models**: All providers (anthropic, openai, google)

#### Test 1.2: Single Execution with Complex Output
- **Purpose**: Verify single execution with structured output
- **Input**: Text extraction task with multiple output fields
- **Expected**: Structured output with all fields populated
- **Models**: All providers

#### Test 1.3: Single Execution Error Handling
- **Purpose**: Verify proper error handling in single mode
- **Input**: Invalid inputs, malformed prompts
- **Expected**: Appropriate exceptions raised with clear messages
- **Models**: All providers

### 2. Multi-Completion Tests (n > 1)
Tests for generating multiple completions from same input.

#### Test 2.1: Basic Multi-Completion
- **Purpose**: Verify n=3 generates 3 distinct outputs
- **Input**: Creative writing prompt
- **Expected**: List of 3 different outputs
- **Validation**: Check outputs are different (not identical)
- **Models**: All providers

#### Test 2.2: Multi-Completion Consistency
- **Purpose**: Verify structured outputs maintain schema across completions
- **Input**: Data extraction task with n=5
- **Expected**: All 5 outputs follow same schema
- **Models**: All providers

#### Test 2.3: Multi-Completion with Temperature
- **Purpose**: Verify temperature affects diversity
- **Input**: Same prompt with n=3, temperature=0.0 vs 1.0
- **Expected**: Low temp = similar outputs, high temp = diverse outputs
- **Models**: All providers

### 3. Batch Processing Tests
Tests for processing multiple different inputs.

#### Test 3.1: Basic Batch Processing
- **Purpose**: Process list of 10 different inputs
- **Input**: List of classification tasks
- **Expected**: List of 10 outputs matching inputs
- **Models**: All providers

#### Test 3.2: Batch with Mixed Complexity
- **Purpose**: Handle varying input complexity in batch
- **Input**: Mix of simple and complex extraction tasks
- **Expected**: All outputs correctly processed
- **Models**: All providers

#### Test 3.3: Batch Error Handling
- **Purpose**: Verify batch continues on individual errors
- **Input**: Batch with some invalid inputs
- **Expected**: Valid inputs processed, errors logged
- **Configuration**: error_handling="continue" vs "stop"
- **Models**: All providers

#### Test 3.4: Large Batch Performance
- **Purpose**: Verify performance with 100+ items
- **Input**: 100 simple classification tasks
- **Expected**: All processed within reasonable time
- **Metrics**: Track time, tokens, memory
- **Models**: All providers

### 4. Parallel Execution Tests
Tests for concurrent processing.

#### Test 4.1: Parallel Batch Processing
- **Purpose**: Process batch items concurrently
- **Input**: 20 independent tasks
- **Configuration**: max_concurrency=5
- **Expected**: Faster than sequential, same results
- **Models**: All providers

#### Test 4.2: Parallel Multi-Completion
- **Purpose**: Generate n completions in parallel
- **Input**: Creative task with n=10
- **Expected**: All completions generated concurrently
- **Models**: All providers

#### Test 4.3: Concurrency Limits
- **Purpose**: Verify max_concurrency is respected
- **Input**: 50 tasks with max_concurrency=3
- **Expected**: Max 3 concurrent API calls at any time
- **Validation**: Monitor active connections
- **Models**: All providers

#### Test 4.4: Parallel Error Recovery
- **Purpose**: Verify parallel execution handles failures
- **Input**: Mix of valid/invalid with parallel processing
- **Expected**: Failures don't affect other parallel tasks
- **Models**: All providers

### 5. Streaming Mode Tests
Tests for streaming responses.

#### Test 5.1: Basic Streaming
- **Purpose**: Verify streaming returns chunks
- **Input**: Long-form generation task
- **Expected**: Multiple chunks received before completion
- **Models**: All providers that support streaming

#### Test 5.2: Streaming with Validation
- **Purpose**: Verify structured output validation in streaming
- **Input**: Structured extraction with streaming
- **Expected**: Final output validates against schema
- **Models**: All providers

#### Test 5.3: Streaming Cancellation
- **Purpose**: Verify stream can be cancelled mid-execution
- **Input**: Long task, cancel after 3 chunks
- **Expected**: Clean cancellation, partial output available
- **Models**: All providers

### 6. Mode Combination Tests
Tests combining different execution modes.

#### Test 6.1: Batch with Multi-Completion
- **Purpose**: Process batch where each item gets n completions
- **Input**: 5 items, n=3 each
- **Expected**: 15 total outputs (5 x 3)
- **Models**: All providers

#### Test 6.2: Parallel Batch with Streaming
- **Purpose**: Stream outputs from parallel batch
- **Input**: 10 items processed in parallel with streaming
- **Expected**: Chunks from multiple items interleaved
- **Models**: All providers

#### Test 6.3: Mode Switching
- **Purpose**: Verify module can switch modes dynamically
- **Input**: Same module used for single, then batch, then stream
- **Expected**: Each mode works correctly
- **Models**: All providers

### 7. Performance Tests
Tests for execution mode performance characteristics.

#### Test 7.1: Mode Performance Comparison
- **Purpose**: Compare performance across modes
- **Input**: Same 20 tasks via single, batch, parallel
- **Expected**: Parallel fastest, batch faster than sequential
- **Metrics**: Time, memory, token usage
- **Models**: All providers

#### Test 7.2: Scaling Characteristics
- **Purpose**: Verify linear vs exponential scaling
- **Input**: Batch sizes: 1, 10, 100, 1000
- **Expected**: Near-linear time increase for batch/parallel
- **Models**: All providers

#### Test 7.3: Resource Usage
- **Purpose**: Monitor resource consumption
- **Input**: Various execution modes
- **Metrics**: Memory, CPU, network connections
- **Expected**: Resources within acceptable limits
- **Models**: All providers

### 8. Integration Tests
Tests with real-world scenarios.

#### Test 8.1: Data Processing Pipeline
- **Purpose**: Process CSV with 50 rows
- **Configuration**: Batch mode with parallel execution
- **Expected**: All rows processed, results saved
- **Models**: Mix of providers

#### Test 8.2: Real-time Stream Processing
- **Purpose**: Process incoming stream of requests
- **Configuration**: Streaming with queuing
- **Expected**: Low latency, high throughput
- **Models**: Fastest providers

#### Test 8.3: Retry and Recovery
- **Purpose**: Verify retry logic across modes
- **Configuration**: max_retries=3, exponential backoff
- **Expected**: Transient failures recovered
- **Models**: All providers

## Test Data Requirements

### Input Data
- Simple prompts (10-50 tokens)
- Complex prompts (500-1000 tokens)
- Structured data (JSON, CSV)
- Invalid/malformed inputs
- Edge cases (empty, too long, special chars)

### Expected Outputs
- Text responses
- Structured data (JSON)
- Numerical predictions
- Multi-field extractions
- Error messages

## Performance Benchmarks

### Target Metrics
- Single execution: < 2s latency
- Batch (100 items): < 30s total
- Parallel (20 concurrent): 5x faster than sequential
- Streaming first chunk: < 500ms
- Memory usage: < 500MB for 1000 items

## Error Scenarios

### Must Handle
- API rate limits
- Network timeouts
- Invalid API keys
- Malformed responses
- Token limits exceeded
- Concurrent request limits

## Provider-Specific Considerations

### Anthropic (Claude)
- Supports streaming
- Max concurrent: 5
- Rate limit: 100 req/min

### OpenAI (GPT-5)
- Requires max_completion_tokens with tools
- Supports streaming
- Max concurrent: 10
- Rate limit: 500 req/min

### Google (Gemini)
- Different streaming format
- Max concurrent: 8
- Rate limit: 300 req/min

## Test Implementation Priority

1. **Critical**: Single execution, basic batch
2. **High**: Multi-completion, parallel execution
3. **Medium**: Streaming, error handling
4. **Low**: Performance benchmarks, edge cases

## Validation Criteria

All tests must:
- Run against real models (no mocks)
- Complete within time limits
- Produce deterministic results (where applicable)
- Handle errors gracefully
- Log sufficient debugging info
- Clean up resources

## Dependencies

- pytest with async support
- httpx for network monitoring
- psutil for resource monitoring
- Real API keys for all providers
- Test data fixtures