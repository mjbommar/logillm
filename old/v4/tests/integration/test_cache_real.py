import pytest

from logillm import Input, Output, Predict, Signature
from logillm.providers.defaults import clear_default, set_default


class ExtractFacts(Signature):
    text: str = Input(description="Raw text containing facts")
    entity: str = Output(description="Entity identified in the text")
    category: str = Output(description="Category of entity")
    confidence: float = Output(description="Confidence in [0,1]")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_openai_cache_hit_on_repeat():
    text = (
        "OpenAI, a leading AI research company, released new models in 2025."
        " Analysts expect continued growth across products."
    )

    predict = Predict(ExtractFacts, temperature=0.0, max_tokens=64, cache=True, seed=123)
    # Ensure a single provider instance (cache lives on provider)
    clear_default()
    set_default("openai", model="gpt-4o-mini")

    res1 = await predict(text=text)
    assert res1.success is True
    md1 = res1.metadata or {}
    cache1 = md1.get("cache", {})
    # First call may miss
    assert cache1.get("hit") in (None, False)

    # Second call should hit cache
    res2 = await predict(text=text)
    assert res2.success is True
    md2 = res2.metadata or {}
    cache2 = md2.get("cache", {})
    assert cache2.get("hit") is True
