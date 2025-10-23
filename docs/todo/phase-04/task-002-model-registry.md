# Task 002: Environment Configuration Helpers

Goal
- Provide utilities for configuring pydantic-ai models with appropriate environment setup.
- Simplify model string construction and API key management.

Acceptance Criteria
- Helper functions for common model configurations ("gpt-4", "claude-3.5-sonnet", "gemini-pro")
- Environment variable detection and setup guidance
- Integration with pydantic-ai's native model selection

Implementation Notes
- No centralized registry - leverage pydantic-ai's built-in model support
- Focus on developer experience and configuration helpers
- Provide model recommendation utilities based on use case
- Environment validation and setup assistance

Examples
```python
# Simple model helpers
from logillm.models import recommend_model, configure_env

model = recommend_model("chat")  # Returns appropriate model string
configure_env()  # Checks for API keys, provides setup guidance

# Direct pydantic-ai integration
predict("text -> summary", model="openai:gpt-4")
```

References
- pydantic-ai model configuration patterns
- Environment setup best practices
- LogiLLM v4 model recommendation utilities (old/v4/logillm/providers/)

