# Task 009: Optional Dependencies Management

Goal
- Manage optional dependencies for pydantic-ai model providers.
- Provide clear installation guidance and graceful degradation when dependencies missing.

Acceptance Criteria
- LogiLLM works with minimal pydantic-ai installation
- Clear error messages when specific provider dependencies missing
- Optional extras for provider bundles (e.g., logillm[anthropic], logillm[openai])
- Lazy loading patterns for provider-specific code

Implementation Notes
- Leverage pydantic-ai's optional dependency system
- Create LogiLLM-specific extras that map to pydantic-ai provider extras
- Provide helpful error messages pointing to installation commands
- Support gradual provider adoption (install only what you need)

Examples
```bash
# Minimal installation
pip install logillm  # Includes pydantic-ai core

# Provider-specific installations
pip install "logillm[anthropic]"  # Includes anthropic provider
pip install "logillm[openai]"     # Includes OpenAI provider
pip install "logillm[all]"        # All supported providers
```

Error Handling
```python
try:
    result = predict("text -> summary", model="anthropic:claude-3.5-sonnet")(text=content)
except MissingDependencyError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install 'logillm[anthropic]'")
```

References
- pydantic-ai optional dependency patterns
- Python packaging best practices for optional extras
- LogiLLM v4 dependency management patterns

