# Task 008: Observability through Pydantic-AI Hooks

Goal
- Integrate LogiLLM's event logging with pydantic-ai's observability capabilities.
- Provide consistent metrics and tracing while leveraging pydantic-ai's built-in hooks.

Acceptance Criteria
- LogiLLM events are emitted for pydantic-ai agent executions
- Usage costs and token counts flow through existing Phase 02 event system
- Request IDs and correlation work with pydantic-ai's tracing

Implementation Notes
- Use pydantic-ai's built-in logging and observability hooks
- Integrate with Phase 02's event management system
- Map pydantic-ai metrics to LogiLLM event format

Examples
```python
# Events automatically logged through pydantic-ai hooks
result = predict("text -> summary")(text=content)
# Emits: prediction_started, prediction_completed, token_usage, cost_calculated

# Custom observability hooks
@logillm.observe("custom_metric")
async def custom_prediction():
    return await predict("text -> analysis")(text=data)
```

References
- pydantic-ai observability and logging documentation
- Phase 02 event management system
- LogiLLM v4 observability patterns

