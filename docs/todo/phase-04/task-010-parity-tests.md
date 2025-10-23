# Task 010: Cross-Provider Compatibility Tests

Goal
- Verify LogiLLM signatures work consistently across pydantic-ai's supported providers.
- Ensure uniform behavior regardless of underlying model provider.

Acceptance Criteria
- Same LogiLLM signature produces equivalent results across OpenAI/Anthropic/Google
- Structured output consistency across providers (when supported)
- Error handling parity across different provider failures
- Performance characteristics within acceptable ranges across providers

Implementation Notes
- Use pydantic-ai's existing provider coverage
- Focus on LogiLLM interface consistency rather than provider implementation details
- Test signature parsing, execution, and output formatting across models
- Leverage pydantic-ai's test patterns for provider-agnostic testing

Test Categories
```python
# Basic signature compatibility
@pytest.mark.parametrize("model", ["openai:gpt-4", "anthropic:claude-3.5-sonnet", "gemini:gemini-pro"])
def test_basic_signature_parity(model):
    classifier = predict("text -> sentiment: Literal['positive', 'negative', 'neutral']", model=model)
    result = classifier(text="I love this product!")
    assert result.sentiment in ['positive', 'negative', 'neutral']

# Multimodal capabilities
@pytest.mark.parametrize("model", MULTIMODAL_MODELS)
def test_multimodal_parity(model):
    analyzer = predict("image: Image -> description: str", model=model)
    result = analyzer(image=test_image)
    assert isinstance(result.description, str)
    assert len(result.description) > 0
```

References
- pydantic-ai provider test patterns
- LogiLLM v4 cross-provider test suite
- Integration test strategy for signature consistency
