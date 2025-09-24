# Modules

Modules orchestrate execution: they take a signature, choose an adapter, call the provider, and return structured outputs with usage and metadata.

```mermaid
flowchart LR
  S[Signature] --> M[Module]
  A[Adapter] --> M
  P[Provider] --> M
  M --> R[Prediction]
```

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Predict
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Simple single-field module
    mod = Predict("text -> sentiment: str", debug=True)
    res = await mod(text="This is fantastic")
    print(res.sentiment)
    # When debug=True, you can inspect res.prompt / res.request / res.response


if __name__ == "__main__":
    asyncio.run(main())
```

## Chain of Thought
```python
import asyncio
from logillm.core.predict import ChainOfThought
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    cot = ChainOfThought("question -> answer: int")
    out = await cot(question="What is 15% of 80?")
    print(out.reasoning)
    print(out.answer)


if __name__ == "__main__":
    asyncio.run(main())
```

## Choosing adapters
- Chat (default): works broadly; best for simple outputs.
- JSON: recommended for multiple fields or lists; emits structured output hints when possible.
- XML/Markdown: specialized formats (see Adapters for details).

```python
from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter

extract = Predict("text -> entities: list[str], summary: str", adapter=JSONAdapter())
```

## Demos (few-shot examples)
```python
from logillm.core.predict import Predict

mod = Predict("text -> category: str")
mod.add_demo({"inputs": {"text": "Charge dispute"}, "outputs": {"category": "billing"}})
mod.add_demo({"inputs": {"text": "Cannot connect"}, "outputs": {"category": "technical"}})
```

## Streaming
- `await mod.stream(**inputs)`: yields text chunks.
- `await mod.progressive_stream(**inputs)`: yields partial structured outputs if the adapter supports progressive parsing.


## At a glance

| Concern | Where |
|---|---|
| Inputs/Outputs | Signature |
| Prompting/Parsing | Adapter |
| Backend | Provider |
| Observability | Callbacks / JSONL |
| Reuse | Persistence |

## Configuration and validation
- Pass `config={...}` when constructing a module (e.g., `max_tokens`, `temperature`).
- Control validation strictness via `validation_level` in config.

## Persistence

- Save and load configured/optimized modules for reuse in production
- See [Persistence](./persistence.md) chapter for details

## Examples

- `examples/core_concepts/02_streaming_raw.py`
- `examples/core_concepts/03_modules_demos.py`

## Next Steps

- Read [Adapters](./adapters.md) to understand how different output formats work
- Explore [Providers](./providers.md) to learn about different LLM backends

## Links

- Previous: [Signatures](./signatures.md)
- Next: [Adapters](./adapters.md)
