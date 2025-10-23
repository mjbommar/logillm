# Logging & Debugging

Two powerful ways to see what's happening under the hood: module debug mode and JSONL callbacks.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Debug mode on modules
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    mod = Predict("text -> sentiment: str", debug=True)
    res = await mod(text="This is fine")

    # Inspect debug artifacts
    print("Messages:", res.prompt)
    print("Request:", res.request)
    print("Response:", res.response)


if __name__ == "__main__":
    asyncio.run(main())
```

## JSONL logging via callbacks
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.jsonl_callback import JSONLCallback
from logillm.core.callbacks import CallbackManager


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Register JSONL callback for module events
    manager = CallbackManager()
    manager.register(JSONLCallback("logs/module_events.jsonl", include_module_events=True))

    mod = Predict("text -> sentiment: str")
    res = await mod(text="Logging test")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

## Event Flow

```mermaid
sequenceDiagram
    participant M as Module
    participant P as Provider
    participant C as Callback
    participant F as JSONL File
    M->>C: module_start
    M->>P: request
    P->>C: provider_request
    P-->>M: response
    P->>C: provider_response
    M-->>M: parse/validate
    M->>C: module_end
    C->>F: append JSONL line(s)
```

## Tips
💡 **Tip:** JSONL includes module start/end and provider request/response events when enabled.

💡 **Tip:** For optimization runs, prefer `OptimizationJSONLCallback`.

💡 **Tip:** Log files are append-only by default; set `append_mode=False` to overwrite.

## Optimization JSONL
```python
from logillm.core.jsonl_callback import register_jsonl_logger, OptimizationJSONLCallback

# One line: logs all optimization events (start, per-evaluation, end)
register_jsonl_logger("logs/optim.jsonl", callback_type=OptimizationJSONLCallback, append_mode=False)
```

## Examples

- `examples/core_concepts/03_logging_jsonl.py` (module events)
- `examples/core_concepts/04_logging_provider_events.py` (provider request/response events)

## Next Steps

- Read [Optimization Overview](../optimization/overview.md) to learn about improving module performance

## Links

- Previous: [Persistence](./persistence.md)
- Next: [Optimization Overview](../optimization/overview.md)
