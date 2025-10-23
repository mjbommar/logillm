# Task 005: Output Mode Mapping

Goal
- Map LogiLLM's output mode concepts to pydantic-ai's structured output capabilities.
- Leverage pydantic-ai's native structured output support with fallback handling.

Acceptance Criteria
- LogiLLM signatures automatically use pydantic-ai's structured outputs when available
- Graceful fallback to text parsing when structured outputs not supported
- Consistent output format across different model providers
- Integration with pydantic-ai's schema validation

Implementation Notes
- Use pydantic-ai's built-in structured output capabilities (JSON schema, tool calling)
- No need for custom NATIVE/TOOL/PROMPTED modes - pydantic-ai handles this internally
- Focus on signature-to-schema translation for pydantic-ai validation
- Leverage pydantic-ai's automatic fallback mechanisms

Examples
```python
# Complex output signature
result = predict("text -> summary: str, sentiment: Literal['positive', 'negative', 'neutral'], confidence: float")(
    text="Great product, highly recommend!"
)
# Uses structured outputs if available, text parsing otherwise
```

References
- pydantic-ai structured output documentation
- pydantic-ai schema generation and validation
- LogiLLM v4 output mode implementation patterns

