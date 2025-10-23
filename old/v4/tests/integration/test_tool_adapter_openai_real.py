import pytest

from logillm.core.adapters.types.tool import Tool
from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat


def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the product."""
    return a * b


class Multiply(Signature):
    instruction: str = Input(description="Instruction to the assistant")
    product: int = Output(description="The product of a and b")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_tool_adapter_openai_real():
    # Wrap tool and convert to pydantic tool
    # It should work with our Tool wrapper directly (auto-coerced by provider)
    tool = Tool(multiply)

    sys = (
        "You can use a tool called 'multiply' to multiply two numbers. "
        "Use the tool to compute 12 x 7 and return only the product as an integer."
    )

    predict = Predict(
        Multiply,
        adapter_format=AdapterFormat.JSON,
        tools=[tool],
        system_prompt=sys,
        temperature=0.0,
        max_tokens=64,
    )

    out = await predict(instruction="Compute the product of 12 and 7 using the multiply tool")
    assert out.success is True
    val = out.get_output("product", None)
    assert isinstance(val, int)
    # Be tolerant to occasional model finishing issues; require correct value when integer
    assert val in (84,)
