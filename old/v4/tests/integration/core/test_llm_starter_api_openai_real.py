import dataclasses
import re

import pytest

from logillm import llm


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_text_openai_minimal():
    out = llm.text("Say 'ok' in one word", model="gpt-4o-mini", max_tokens=32, temperature=0.0)
    assert isinstance(out, str)
    assert len(out.strip()) > 0


@dataclasses.dataclass
class _Info:
    entity: str
    category: str


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_struct_openai_dataclass_schema():
    text = "OpenAI, a leading AI lab, released new models in 2025."
    res = llm.struct(text, schema=_Info, model="gpt-4o-mini", max_tokens=64, temperature=0.0)
    # Accept either dataclass instance or dict depending on adapter behavior
    if dataclasses.is_dataclass(res):
        assert getattr(res, "entity", None) is not None
        assert isinstance(res.entity, str)
    else:
        assert isinstance(res, dict)
        assert "entity" in res
        assert isinstance(res["entity"], str)


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_classify_openai_choices():
    label = llm.classify(
        "I absolutely love this product!",
        choices=["positive", "neutral", "negative"],
        model="gpt-4o-mini",
        max_tokens=32,
        temperature=0.0,
    )
    assert label in {"positive", "neutral", "negative"}


def lookup_capital(country: str) -> str:
    mapping = {
        "france": "Paris",
        "spain": "Madrid",
        "germany": "Berlin",
        "italy": "Rome",
    }
    return mapping.get(country.strip().lower(), "Unknown")


def add(a: int, b: int) -> int:
    """Simple addition tool used in llm.agent tests."""
    return a + b


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_agent_openai_with_tool():
    system = (
        "Always use the provided tools to compute arithmetic. "
        "Do not do mental math; you must call 'add'. Return only the number."
    )
    ans = llm.agent(
        "What is 41 + 1?",
        tools=[add],
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=16,
        system_prompt=system,
    )
    assert isinstance(ans, str)
    # Allow either bare number or with text
    assert "42" in re.sub(r"\D", " ", ans)


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_explain_last_openai():
    _ = llm.text("Say 'ok' in one word", model="gpt-4o-mini", max_tokens=32, temperature=0.0)
    summary = llm.explain_last()
    assert isinstance(summary, str)
    assert "provider:" in summary or "model:" in summary


@pytest.mark.integration
@pytest.mark.requires_openai
def test_llm_agent_tool_calls_openai_recorded():
    system = (
        "You are a careful assistant. Always call the provided tool 'lookup_capital' "
        "to determine a country's capital. Do not guess. Return only the capital in the output."
    )
    pred = llm.agent(
        "What is the capital of France?",
        tools=[lookup_capital],
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=32,
        system_prompt=system,
        return_prediction=True,
    )
    md = pred.metadata or {}
    tcalls = md.get("tool_calls")
    assert isinstance(tcalls, list)
    assert len(tcalls) >= 1
    names = [c.get("name") for c in tcalls]
    assert any(n == "lookup_capital" for n in names)
