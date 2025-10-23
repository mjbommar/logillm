# Tools & Function Schemas

LogiLLM can forward tool/function schemas to providers that support function calling. `Predict` does not execute tools; it only passes schemas. For agent loops, see `Avatar` (advanced).

Basics
```python
import asyncio
from logillm.core.predict import Predict
from logillm.core.signatures.types import Tool
from logillm.providers import create_provider, register_provider


def add(a: int, b: int) -> int:
    return a + b


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    tool = Tool(
        name="add",
        description="Add two integers",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        function=add,
    )

    mod = Predict("query: str -> result: str", tools=[tool])
    res = await mod(query="Call the add tool with a=2, b=3 and report the result.")
    print(res.result)


if __name__ == "__main__":
    asyncio.run(main())
```

Notes
- Tool execution is out of scope for `Predict`; use a dedicated agent loop if you need multi-step tool use.
- Providers may return tool call metadata in responses, accessible via `Prediction.response`.

Reference
- Core tools API lives in `logillm/core/tools/base.py` and `logillm/core/tools/registry.py`.

Links
- Previous: [Multimodal](../multimodal/multimodal.md)
- Next: [Callbacks](../advanced/callbacks.md)
