# Signatures

Signatures declare inputs and outputs for a module — including types and optional descriptions. They are the core of "meta‑prompting": you specify what you want, not the exact prompt string.

## Two ways to define

- String syntax: concise and ergonomic for simple tasks
- Class‑based: richer metadata, validation, and reuse

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## String syntax
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Single output
    mod = Predict("text -> sentiment: str")
    res = await mod(text="I love this product")
    print(res.sentiment)

    # Multiple outputs and types
    mod2 = Predict("text -> category: str, confidence: float")
    res2 = await mod2(text="Please help with billing")
    print(res2.category, res2.confidence)


if __name__ == "__main__":
    asyncio.run(main())
```

## Class‑based signatures
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures import Signature, InputField, OutputField
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


class ExtractInfo(Signature):
    """Extract structured fields from text."""
    text: str = InputField(desc="Text to analyze")

    names: list[str] = OutputField(desc="List of names found")
    count: int = OutputField(desc="Number of names")


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    extract = Predict(signature=ExtractInfo, adapter=JSONAdapter())
    res = await extract(text="Alice and Bob met Carol.")
    print(res.names)
    print(res.count)


if __name__ == "__main__":
    asyncio.run(main())
```

## Types and shapes
- Scalars: `str`, `int`, `float`, `bool`.
- Collections: `list[T]`, `dict[str, T]`.
- Optional and unions: `Optional[T]` or `T | U` in string syntax.
- Multimodal: Image/Audio types (see Multimodal chapter).

## Quick reference

| Feature | String syntax | Class‑based |
|---|---|---|
| Single output | `"text -> sentiment: str"` | field on subclass |
| Multiple outputs | `"text -> a: str, b: int"` | multiple `OutputField`s |
| Lists | `list[str]` | `list[str]` |
| Instructions | `Predict(...).signature.instructions = "..."` | `Signature.with_instructions("...")` |

## Instructions
- Use string signatures like `"input -> output"` plus code comments for guidance.
- Or add instructions to class‑based signatures with `Signature.with_instructions(...)`.

## Validation
- Inputs are validated on call; outputs are validated after parsing. Configure strictness via `validation_level` in module config if needed.

## Tips

💡 **Tip:** Prefer `JSONAdapter()` when returning multiple fields or lists.
💡 **Tip:** Add short, clear descriptions to fields to guide the model.

## Examples

- `examples/core_concepts/01_signatures_string.py`
- `examples/core_concepts/02_signatures_class.py`

## Next Steps

- Read [Modules](./modules.md) to learn how to compose signatures into reusable components
- Explore [Adapters](./adapters.md) to understand how different output formats are handled

## Links

- Previous: [Getting Started](../getting-started/first-program.md)
- Next: [Modules](./modules.md)
