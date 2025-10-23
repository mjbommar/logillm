# Callbacks

The callback system emits events for modules, providers, and optimizers. Use it to log, track metrics, or integrate with observability tools.

Register a JSONL callback
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import JSONLCallback
from logillm.core.callbacks import CallbackManager


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    manager = CallbackManager()
    manager.register(JSONLCallback("logs/events.jsonl", include_provider_events=True))

    mod = Predict("text -> sentiment: str")
    res = await mod(text="callback test")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

Built-in events
- Module: start/end
- Provider: request/response/error
- Optimization: start/end, evaluation start/end, hyperparameter updates

Optimization JSONL
```python
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback

# Capture all optimization events (one-liner)
register_jsonl_logger("logs/optim.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)
```

See also
- Architecture — [Optimization](../architecture/optimization.md) for event flow diagrams.

Links
- Previous: [Tools](../multimodal/tools.md)
- Next: [Configuration & Validation](../advanced/configuration.md)
