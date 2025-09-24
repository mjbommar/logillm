# First Program

This chapter evolves your quickstart into a more expressive, validated program using class‑based signatures.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Class‑based signature with descriptions

```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures import Signature, InputField, OutputField
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


class SupportTicket(Signature):
    """Analyze a customer support message."""
    text: str = InputField(desc="The customer's message")

    category: str = OutputField(desc="One of: billing, technical, general")
    priority: int = OutputField(desc="Priority 1 (low) to 5 (high)")
    entities: list[str] = OutputField(desc="Important entities in the message")


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # JSON parsing fits multi‑field and list outputs best
    analyze = Predict(signature=SupportTicket, adapter=JSONAdapter())
    out = await analyze(text="My internet has been down for 2 days. Please help!")

    print("Category:", out.category)
    print("Priority:", out.priority)
    print("Entities:", out.entities)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Category: technical
Priority: 5
Entities: ['internet']
```

## Adding instructions
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures import Signature, InputField, OutputField
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


class CustomerEmail(Signature):
    """Classify and summarize customer email."""
    text: str = InputField(desc="Customer email body")

    category: str = OutputField(desc="One of: billing, sales, support, other")
    summary: str = OutputField(desc="One‑sentence summary")


# Create a modified signature with instructions
enhanced = CustomerEmail.with_instructions(
    "You are an expert support agent. Be concise and precise."
)


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    classify = Predict(signature=enhanced, adapter=JSONAdapter())
    out = await classify(text="I think I was double‑charged last month.")
    print("Category:", out.category)
    print("Summary:", out.summary)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Category: billing
Summary: Customer reports being double-charged last month.
```

## Chain of Thought (adds a reasoning field)
```python
import asyncio
from logillm.core.predict import ChainOfThought
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    cot = ChainOfThought("question -> answer: int")
    res = await cot(question="What is 15% of 80?")
    print("Reasoning:\n", res.reasoning)
    print("Answer:", res.answer)


if __name__ == "__main__":
    asyncio.run(main())
```

**Output:**
```
Reasoning:
 To find 15% of 80, convert the percentage to a decimal (15% = 0.15) and multiply by 80: 0.15 * 80 = 12.
Answer: 12
```

## Tips

💡 **Tip:** Class signatures allow richer metadata and validation.

💡 **Tip:** Use `Signature.with_instructions(...)` to add task guidance without editing fields.

💡 **Tip:** `ChainOfThought` inserts a reasoning field and bumps token budget automatically.

## Examples

- `examples/getting_started/04_support_ticket_classifier.py`
- `examples/getting_started/05_customer_email_parser.py`
- `examples/getting_started/06_chain_of_thought.py`

## Next Steps

- Explore [Signatures](../core-concepts/signatures.md) and [Modules](../core-concepts/modules.md) to understand how these pieces compose

## Links

- Previous: [Quickstart](./quickstart.md)
- Next: [Signatures](../core-concepts/signatures.md)
