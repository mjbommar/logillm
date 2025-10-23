import os

import pytest

from logillm.core.predict import Predict
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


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


requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY",
)


@pytest.mark.integration
@requires_openai
@pytest.mark.asyncio
async def test_tool_calls_recorded_in_metadata_openai_real():
    system = (
        "You are a careful assistant. Always call the provided tool 'lookup_capital' "
        "to determine a country's capital. Do not guess. Return only the capital in the output."
    )

    predict = Predict(
        Capital,
        tools=[lookup_capital],
        system_prompt=system,
        temperature=0.0,
        max_tokens=32,
    )

    res = await predict(country="France")
    assert res.success is True
    cap = str(res.get_output("capital", "")).lower()
    assert "paris" in cap

    # Verify tool calls were recorded
    md = res.metadata or {}
    tcalls = md.get("tool_calls")
    assert isinstance(tcalls, list)
    assert len(tcalls) >= 1
    names = [c.get("name") for c in tcalls]
    assert any("lookup_capital" == n for n in names)
