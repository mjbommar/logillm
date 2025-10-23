# Configuration & Validation

You can pass configuration to modules and control validation strictness.

Provider/adapter config merging
- Adapters may suggest provider kwargs (e.g., structured JSON hints); explicit module/config values take precedence.
- Tools are forwarded when provided.

Validation levels
- `BASIC` (default): type checks, sensible fallbacks.
- `STRICT`/`PARANOID`: raise on validation failures.

Common config keys (pass to module constructor via `config={...}`)

| Key | Purpose | Notes |
|---|---|---|
| `temperature`, `top_p`, `max_tokens`, `stop` | Generation controls | Forwarded to provider |
| `validation_level` | Output validation strictness | `basic`/`strict`/`paranoid` |
| `cache`, `cache_size` | Simple in‑process LRU | Repeats only |
| `debug` | Attach prompt/request/response | Useful in development |

Example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    cfg = {"max_tokens": 600, "validation_level": "strict"}
    mod = Predict("text -> summary: str", config=cfg)
    res = await mod(text="A long article...")
    print(res.summary)


if __name__ == "__main__":
    asyncio.run(main())
```

Links
- Previous: [Callbacks](../advanced/callbacks.md)
- Next: [Performance](../advanced/performance.md)
