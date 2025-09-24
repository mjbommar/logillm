# Persistence

Save configured or optimized modules and load them later without re-optimizing.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Save and load
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    mod = Predict("text -> sentiment: str")
    _ = await mod(text="Great work!")

    # Save to disk (includes signature, config, adapter; omits secrets)
    mod.save("models/sentiment.json")

    # Load later; optionally set up saved provider
    from logillm.core.persistence import ModuleLoader
    loaded = ModuleLoader.load_module("models/sentiment.json", setup_provider=True)

    res = await loaded(text="This is disappointing")
    print(res.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

## Tips

💡 **Tip:** `save()` writes structured module state; API keys are never stored.

💡 **Tip:** `load_module(..., setup_provider=True)` can restore the provider choice and model name.

💡 **Tip:** You can also call `Predict.load(path)` thanks to module monkey-patching.

## Examples

- `examples/core_concepts/06_persistence_save_load.py`

## Next Steps

- Read [Logging & Debugging](./logging-debugging.md) for observability features

## Links

- Previous: [Modules](./modules.md)
- Next: [Logging & Debugging](./logging-debugging.md)
