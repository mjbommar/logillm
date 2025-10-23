# Test Specification: Signature Adapter Examples Integration

## Objective
Ensure SignatureAdapter properly integrates examples from ExampleSet into pydantic-ai agents for few-shot learning.

## Background
- SignatureAdapter should convert LogiLLM examples to pydantic-ai system prompts
- Examples should be formatted as few-shot demonstrations
- The issue is that examples are not being properly fed to the agent

## Test Requirements

### 1. Basic Example Integration Tests

#### Test: Single Example Integration
```python
def test_single_example_in_system_prompt():
    """Test that a single example is added to the system prompt."""
    # Given: A signature with one example
    # When: Converting to pydantic-ai agent
    # Then: System prompt should contain the example
    # And: Example should be properly formatted
```

#### Test: Multiple Examples Integration
```python
def test_multiple_examples_in_system_prompt():
    """Test that multiple examples are added to the system prompt."""
    # Given: A signature with 3 examples
    # When: Converting to pydantic-ai agent
    # Then: System prompt should contain all examples
    # And: Examples should be numbered/separated clearly
```

#### Test: Example Formatting
```python
def test_example_formatting_in_prompt():
    """Test that examples are formatted correctly for the model."""
    # Given: Examples with input/output pairs
    # When: Formatting for system prompt
    # Then: Should follow clear input->output pattern
    # And: Should be readable and parseable by LLM
```

### 2. ExampleSet Integration Tests

#### Test: ExampleSet to System Prompt
```python
def test_exampleset_to_system_prompt():
    """Test converting ExampleSet to system prompt text."""
    # Given: An ExampleSet with multiple examples
    # When: Building system prompt
    # Then: All examples should be included
    # And: Order should be preserved
```

#### Test: Empty ExampleSet Handling
```python
def test_empty_exampleset_handling():
    """Test that empty ExampleSet doesn't break agent creation."""
    # Given: An empty ExampleSet
    # When: Converting to agent
    # Then: Should create agent without examples
    # And: System prompt should only have instructions
```

### 3. Instructions and Examples Combination Tests

#### Test: Instructions Plus Examples
```python
def test_instructions_with_examples():
    """Test combining custom instructions with examples."""
    # Given: Signature with instructions and examples
    # When: Converting to agent
    # Then: System prompt should have both
    # And: Instructions should come before examples
```

#### Test: Override Instructions Keep Examples
```python
def test_override_instructions_preserve_examples():
    """Test that overriding instructions preserves examples."""
    # Given: Signature with examples
    # When: Providing custom instructions to to_agent()
    # Then: Custom instructions should be used
    # And: Examples should still be appended
```

### 4. Complex Example Types Tests

#### Test: Multimodal Examples
```python
def test_multimodal_examples():
    """Test examples with Image/Audio/Document fields."""
    # Given: Examples containing multimodal inputs
    # When: Converting to agent
    # Then: Multimodal content should be referenced
    # And: URLs/identifiers should be included
```

#### Test: Nested Structure Examples
```python
def test_nested_structure_examples():
    """Test examples with complex nested outputs."""
    # Given: Examples with dict/list outputs
    # When: Formatting for prompt
    # Then: Structure should be preserved
    # And: JSON formatting should be clear
```

### 5. Few-Shot Learning Effectiveness Tests

#### Test: Classification Task with Examples
```python
async def test_classification_with_examples():
    """Test that examples improve classification accuracy."""
    # Given: A classification signature with examples
    # When: Running agent on test inputs
    # Then: Should classify correctly
    # And: Performance should be better than without examples
```

#### Test: Generation Task with Examples
```python
async def test_generation_with_examples():
    """Test that examples guide generation style."""
    # Given: A generation signature with style examples
    # When: Running agent
    # Then: Output should match example style
    # And: Format should be consistent with examples
```

### 6. Example Selection and Ordering Tests

#### Test: Example Selection Strategy
```python
def test_example_selection():
    """Test selecting most relevant examples."""
    # Given: ExampleSet with many examples
    # When: Selecting subset for prompt
    # Then: Should choose most relevant/diverse
    # And: Should respect max_examples limit
```

#### Test: Example Ordering
```python
def test_example_ordering_in_prompt():
    """Test that example order matters."""
    # Given: Examples with specific ordering
    # When: Building prompt
    # Then: Order should be preserved
    # And: Most important examples first
```

### 7. Agent Behavior Verification Tests

#### Test: Agent Uses Examples
```python
async def test_agent_actually_uses_examples():
    """Test that the agent's behavior changes based on examples."""
    # Given: Same signature with and without examples
    # When: Running both agents on same input
    # Then: With-examples agent should produce different output
    # And: Output should align with example patterns
```

#### Test: Example Influence on Structured Output
```python
async def test_examples_influence_structured_output():
    """Test that examples guide structured output format."""
    # Given: Signature with structured output type
    # And: Examples showing specific field patterns
    # When: Running agent
    # Then: Output should follow example patterns
    # And: Field values should be similar style
```

### 8. Error Handling Tests

#### Test: Invalid Example Handling
```python
def test_invalid_example_handling():
    """Test handling of malformed examples."""
    # Given: Examples with missing fields
    # When: Converting to agent
    # Then: Should skip invalid examples
    # And: Should log warnings
```

#### Test: Example Type Mismatch
```python
def test_example_type_mismatch():
    """Test handling when example types don't match signature."""
    # Given: Examples with wrong field types
    # When: Building prompt
    # Then: Should handle gracefully
    # And: Should attempt type coercion or skip
```

## Integration Test Scenarios

### Scenario 1: Real Model Test
```python
async def test_real_model_with_examples():
    """End-to-end test with actual LLM."""
    # Given: A signature with examples
    # When: Creating agent with real model (e.g., gpt-4)
    # Then: Agent should work correctly
    # And: Examples should influence output
```

### Scenario 2: Streaming with Examples
```python
async def test_streaming_with_examples():
    """Test that examples work with streaming responses."""
    # Given: Agent with examples and streaming=True
    # When: Getting streaming response
    # Then: Should stream correctly
    # And: Output should reflect examples
```

## Acceptance Criteria

1. Examples are always included in system prompt when provided
2. Examples are properly formatted for LLM understanding
3. Custom instructions can be combined with examples
4. Multimodal examples are handled correctly
5. Agent behavior is measurably influenced by examples
6. No examples are lost during conversion
7. Example formatting is consistent and clear
8. Invalid examples don't break agent creation

## Test Data Requirements

- Sample signatures with various field types
- Example sets with 0, 1, 5, 10+ examples
- Multimodal examples (with Images, Documents)
- Complex structured examples (nested dicts, lists)
- Invalid/malformed examples for error testing

## Performance Benchmarks

- Example formatting: < 1ms per example
- System prompt generation: < 5ms total
- No significant overhead vs. no examples
- Memory usage proportional to example count