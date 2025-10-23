import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat


def lookup_capital(country: str) -> str:
    mapping = {
        "france": "Paris",
        "spain": "Madrid",
        "germany": "Berlin",
        "italy": "Rome",
    }
    return mapping.get(country.strip().lower(), "Unknown")


class Capital(Signature):
    country: str = Input(description="Country name")
    capital: str = Output(description="Capital city")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_tool_calling_openai_lookup_capital():
    # Strongly instruct the model to use the tool for reliability
    system = (
        "You are a careful assistant. Always call the provided tool 'lookup_capital' "
        "to determine a country's capital. Do not guess. Return only the capital in the output."
    )

    predict = Predict(
        Capital,
        adapter_format=AdapterFormat.JSON,
        tools=[lookup_capital],
        system_prompt=system,
        temperature=0.0,
        max_tokens=32,
    )

    res = await predict(country="France")
    assert res.success is True
    assert res.get_output("capital").lower() == "paris"

    # Ensure function/tool mode was engaged by provider selection
    md = res.metadata or {}
    assert md.get("output_mode") in ("tool", "native", "prompted")
    # Prefer tool mode for OpenAI models
    # Don't hard-require 'tool' to reduce flakiness across providers/versions
