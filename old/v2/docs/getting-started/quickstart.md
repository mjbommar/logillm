# Quickstart

This quickstart gets you from zero to a structured prediction in minutes. You'll use the OpenAI provider and see how LogiLLM returns typed fields — not raw text.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...  # required
```

## Your first prediction (single output)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    analyzer = Predict("text -> sentiment: str")
    result = await analyzer(text="I love this new release!")
    print("Sentiment:", result.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Sentiment: positive
```

## Multiple outputs with types
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # JSON adapter ensures robust structured parsing for multiple fields
    classify = Predict("text -> category: str, confidence: float", adapter=JSONAdapter())
    res = await classify(text="Please help with my billing.")
    print("Category:", res.category)
    print("Confidence:", res.confidence)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Category: Customer Support
Confidence: 0.85
```

## Lists and richer structures
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    summarize = Predict("text -> summary: str, keywords: list[str]", adapter=JSONAdapter())
    res = await summarize(text="LogiLLM introduces structured meta‑prompting with adapters and optimization.")
    print("Summary:", res.summary)
    print("Keywords:", res.keywords)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Summary: LogiLLM introduces structured meta-prompting utilizing adapters and optimization techniques.
Keywords: ['LogiLLM', 'structured meta-prompting', 'adapters', 'optimization']
```

## Tips

💡 **Tip:** If `gpt-4.1-nano` is unavailable to your account, switch to `gpt-4.1-mini` or `gpt-4.1`.

💡 **Tip:** Use `debug=True` when constructing `Predict(...)` to capture prompts and responses for inspection.

## Examples

- `examples/getting_started/01_quickstart_single.py`
- `examples/getting_started/02_quickstart_multi.py`
- `examples/getting_started/03_summary_keywords.py`

## Next Steps

- Read [First Program](./first-program.md) for class‑based signatures and richer validation

## Links

- Next: [First Program](./first-program.md)
