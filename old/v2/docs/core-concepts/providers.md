# Providers

Providers connect LogiLLM to LLM backends. In this book we use OpenAI models (`gpt-4.1-nano`, `gpt-4.1-mini`, `gpt-4.1`).

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Set a default provider
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider, get_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    mod = Predict("text -> sentiment: str")
    res = await mod(text="I love this")
    print(res.sentiment)

    # Access the current default
    current = get_provider()
    print(current.name, current.model)


if __name__ == "__main__":
    asyncio.run(main())
```

## Model selection
- Prefer `gpt-4.1-nano` for cost/latency; if unavailable, use `gpt-4.1-mini` or `gpt-4.1`.
- You can read the model from an env var and inject it into `create_provider`.

```python
import os
from logillm.providers import create_provider

model = os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")
provider = create_provider("openai", model=model)
```

## Multiple providers (advanced)
- Register multiple providers and switch by passing the instance to `Predict(provider=...)`.
- Optional extras required: `pip install logillm[google]` and/or `pip install logillm[anthropic]`.
- For Google Gemini, the official library uses `GOOGLE_API_KEY`. Some users export `GEMINI_API_KEY`; support both by checking either.

```python
import asyncio, os
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    # OpenAI default
    register_provider(create_provider("openai", model=os.getenv("LOGILLM_MODEL", "gpt-4.1-nano")), set_default=True)

    # Google Gemini (if available)
    google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if google_key:
        gemini = create_provider("google", api_key=google_key, model=os.getenv("LOGILLM_GEMINI_MODEL", "gemini-2.5-flash"))
        register_provider(gemini, name="google", set_default=False)

    # Anthropic Claude (if available)
    if os.getenv("ANTHROPIC_API_KEY"):
        claude = create_provider("anthropic", model=os.getenv("LOGILLM_CLAUDE_MODEL", "claude-sonnet-4-20250514"))
        register_provider(claude, name="anthropic", set_default=False)

    text = "I love this"
    print((await Predict("text -> sentiment: str")(text=text)).sentiment)  # default (OpenAI)

    # Use named providers explicitly when needed
    if os.getenv("GOOGLE_API_KEY"):
        print((await Predict("text -> sentiment: str", provider=gemini)(text=text)).sentiment)
    if os.getenv("ANTHROPIC_API_KEY"):
        print((await Predict("text -> sentiment: str", provider=claude)(text=text)).sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

## Examples

- `examples/core_concepts/01_providers_and_defaults.py`

## Tips

💡 **Tip:** Prefer `gpt-4.1-nano` for cost/latency; if unavailable, use `gpt-4.1-mini` or `gpt-4.1`.

💡 **Tip:** See [Reference — Providers](../reference/providers.md) for env vars and common generation parameters.

## Next Steps

- Continue to [Adapters](./adapters.md) to understand how prompt formats and parsing are chosen
- Or jump to [Modules](./modules.md) to see orchestration details

## Links

- Previous: [Signatures](./signatures.md)
- Next: [Adapters](./adapters.md)
