# Philosophy — From Prompting to Meta‑Prompting

Manual prompting mixes task description, formatting, and parsing in brittle strings. LogiLLM separates concerns and lets you specify what you want — then it handles the how.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Key ideas
- Signature: Declare inputs and outputs (with types). You specify the contract, not the prompt string.
- Module: Executes the specification, formats prompts, calls the provider, and parses structured outputs.
- Adapter: Chooses the message format (chat/json/xml/markdown) and parsing strategy.
- Provider: The LLM backend (OpenAI) that computes responses.

## Benefits
- Structured outputs: Avoid ad‑hoc parsing; get typed fields (str, int, float, list, dict).
- Reliability: Validation and consistent shapes across calls.
- Evolvability: Swap adapters, change providers, or optimize prompts/params over data.
- Observability: Inspect messages/responses and usage when debugging.

## Minimal example (single output)
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    analyzer = Predict("text -> sentiment: str")
    result = await analyzer(text="I love this library")
    print(result.sentiment)


if __name__ == "__main__":
    # Requires OPENAI_API_KEY in your environment
    asyncio.run(main())
```

## Typed multi‑output example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Use JSON adapter for reliable multi-field parsing
    classifier = Predict("text -> category: str, confidence: float", adapter=JSONAdapter())
    result = await classifier(text="Please help with my billing.")
    print(result.category)
    print(result.confidence)


if __name__ == "__main__":
    asyncio.run(main())
```

## What happens under the hood
- Predict validates inputs according to your signature.
- The adapter formats messages (Chat by default; JSON when multiple/list outputs are likely) and later parses text back into a dict.
- The provider sends/receives payloads; usage (tokens, latency) is tracked.
- Prediction returns `outputs`, `usage`, and `metadata`. You can access fields as attributes (e.g., `result.sentiment`).

## Examples

- `examples/foundations/01_philosophy_single.py`
- `examples/foundations/02_philosophy_multi.py`

## Next Steps

- Move on to [DSPy Comparison](./02_dspy_comparison.md) for design motivation and trade‑offs

## Links

- Next: [DSPy Comparison](./02_dspy_comparison.md)
