import pytest

from logillm.core.predict import Predict
from logillm.providers.defaults import clear_default, set_default


class _StubResult:
    pass


@pytest.mark.asyncio
async def test_predict_merges_default_generation_and_model(monkeypatch):
    # Ensure env to create provider but we won't hit network
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    # Create a provider and set as default with some generation params
    clear_default()
    set_default("openai", model="gpt-4o-mini", generation_params={"temperature": 0.3, "top_p": 0.9})

    # Build a Predict with per-call overrides
    pred = Predict(
        "question -> answer",
        model="gpt-5-mini",
        temperature=0.1,  # should override default 0.3
        max_tokens=64,
    )

    # Resolve provider and stub its _async_predict to capture params
    provider_or_config = pred._get_provider_with_defaults()

    # Extract actual provider if it's wrapped in DefaultProviderConfig
    if hasattr(provider_or_config, 'provider'):
        provider = provider_or_config.provider
    else:
        provider = provider_or_config

    captured = {}

    async def _stub_async_predict(
        *,
        signature,
        inputs,
        adapter=None,
        adapter_format=None,
        output_mode=None,
        system_prompt=None,
        tools=None,
        generation_params=None,
        **kwargs,
    ):
        # Record used model and generation params
        captured["model"] = provider.model
        captured["generation_params"] = dict(generation_params or {})
        # Return a minimal Prediction
        from logillm.core.types import Prediction

        return Prediction(outputs={"answer": "ok"}, success=True)

    monkeypatch.setattr(provider, "_async_predict", _stub_async_predict)

    out = await pred.acall(question="hi")
    assert out.success is True
    # Model override applied
    assert captured["model"] == "gpt-5-mini"
    # Generation params merged (default top_p preserved, temperature overridden, max_tokens present)
    assert captured["generation_params"]["temperature"] == 0.1
    assert captured["generation_params"]["top_p"] == 0.9
    assert captured["generation_params"]["max_tokens"] == 64
