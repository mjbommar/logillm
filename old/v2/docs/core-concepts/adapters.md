# Adapters

Adapters format prompts and parse responses. They make signatures practical by mapping I/O specs to concrete message formats.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Built-in adapters

| Adapter | Best for | Notes |
|--------|----------|-------|
| Chat | Simple outputs | Default; flexible but heuristic parsing for multiple fields |
| JSON | Multiple fields, lists, dicts | Structured output hints; robust parsing |
| XML | Hierarchical outputs | Useful for markup-like structures |
| Markdown | Human-readable outputs | Tables and lists, light parsing |

## Default behavior
- If a signature has multiple outputs or list outputs, LogiLLM often prefers JSON automatically.
- You can always override by passing `adapter=...` to `Predict`.

## Choosing an adapter (decision sketch)

```mermaid
flowchart TD
  A[Outputs simple single field?] -->|Yes| C[ChatAdapter]
  A -->|No| B[Multiple fields or lists?]
  B -->|Yes| J[JSONAdapter]
  B -->|No| M[Markdown or XML]
```

## Examples
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Force JSON for robust multi-field parsing
    mod = Predict("text -> entities: list[str], summary: str", adapter=JSONAdapter())
    res = await mod(text="Alice and Bob met Carol.")
    print(res.entities)
    print(res.summary)


if __name__ == "__main__":
    asyncio.run(main())
```

## Progressive parsing (advanced)
- Some adapters can support progressive parsing on streams.
- Use `await mod.progressive_stream(**inputs)` to yield partial structured outputs.

## Examples

- `examples/core_concepts/05_adapters_json_entities.py`

## Next Steps

- Read [Providers](./providers.md) to understand different LLM backends
- Explore [Logging and Debugging](./logging-debugging.md) for observability

## Links

- Previous: [Modules](./modules.md)
- Next: [Providers](./providers.md)
