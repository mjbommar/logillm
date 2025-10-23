# Task 001: Signature-to-Agent Adapter

Goal
- Create adapter layer that converts LogiLLM signatures into pydantic-ai Agent instances.
- Enable LogiLLM's predict() API to work seamlessly with pydantic-ai's execution engine.

Acceptance Criteria
- Signature string parsing ("text -> summary") creates appropriate pydantic-ai Agent
- Input/Output field definitions map to pydantic-ai schema
- Model selection works with pydantic-ai's native model strings ("openai:gpt-4", "anthropic:claude-3.5-sonnet")
- Basic sync and async execution through adapter

Implementation Notes
- No custom provider classes needed - use pydantic-ai's Model interface directly
- Focus on signature parsing and schema generation
- Maintain LogiLLM's simple API while leveraging pydantic-ai's execution engine

References
- Phase 01 signature implementation (logillm/core/signatures/)
- pydantic-ai Agent and Model classes in reference/
- LogiLLM Design North Star for API simplicity

