# Task 004: Hyperparameter Translation

Goal
- Translate LogiLLM hyperparameter configurations to pydantic-ai's model settings.
- Enable hyperparameter optimization through pydantic-ai's agent system.

Acceptance Criteria
- Common hyperparameters (temperature, top_p, max_tokens) work across providers
- Configuration changes are properly passed to pydantic-ai agents
- Hyperparameter validation leverages pydantic-ai's built-in constraints
- Integration with LogiLLM's optimization system

Implementation Notes
- Use pydantic-ai's ModelSettings for hyperparameter management
- Map LogiLLM's hyperparameter names to pydantic-ai equivalents
- Leverage pydantic-ai's per-model validation and constraints
- Maintain compatibility with Phase 02 configuration system

Examples
```python
# Hyperparameter configuration through LogiLLM
classifier = predict(
    "text -> sentiment",
    model="openai:gpt-4",
    temperature=0.7,
    max_tokens=100
)

# Should translate to appropriate pydantic-ai ModelSettings
```

References
- pydantic-ai ModelSettings and agent configuration
- Phase 02 hyperparameter configuration system
- LogiLLM v4 hyperparameter optimization patterns

