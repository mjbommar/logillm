import pytest

from logillm.config.providers import AnthropicConfig, GoogleConfig, OpenAIConfig
from logillm.providers.anthropic import AnthropicProvider
from logillm.providers.google import GoogleProvider
from logillm.providers.openai import OpenAIProvider


@pytest.mark.unit
def test_openai_provider_supports_v2_models():
    cfg = OpenAIConfig()
    p = OpenAIProvider(config=cfg, model="gpt-4.1-mini")
    assert p.supports_model("gpt-4.1-mini")
    # Cost estimate uses registry only; should not error
    est = p.estimate_cost(1000, 500)
    assert est["total_cost"] > 0


@pytest.mark.unit
def test_anthropic_provider_supports_v2_models():
    cfg = AnthropicConfig()
    p = AnthropicProvider(config=cfg, model="claude-3-haiku")
    assert p.supports_model("claude-3-haiku")
    est = p.estimate_cost(1000, 500)
    assert est["total_cost"] > 0


@pytest.mark.unit
def test_google_provider_supports_v2_models():
    cfg = GoogleConfig()
    p = GoogleProvider(config=cfg, model="gemini-1.5-pro")
    assert p.supports_model("gemini-1.5-pro")
    est = p.estimate_cost(1000, 500)
    assert est["total_cost"] > 0
