import math

import pytest

from logillm.providers.registry import get_model


@pytest.mark.unit
@pytest.mark.parametrize(
    "provider, model, in_price, out_price, reason_price",
    [
        ("openai", "gpt-4.1-mini", 0.15, 0.60, None),
        ("openai", "gpt-4.1", 1.5, 2.0, None),
        ("openai", "o1", 15.0, 60.0, 60.0),
        ("openai", "o1-mini", 3.0, 12.0, 12.0),
        ("anthropic", "claude-3-haiku", 0.25, 1.25, None),
        ("google", "gemini-1.5-pro", 3.5, 10.5, None),
    ],
)
def test_registry_contains_v2_models_with_pricing(
    provider, model, in_price, out_price, reason_price
):
    entry = get_model(model)
    assert entry is not None, f"Model {model} not found in registry"
    assert entry.provider.value == provider

    pricing = entry.pricing
    assert math.isclose(pricing.input_price_per_1m, in_price, rel_tol=1e-6)
    assert math.isclose(pricing.output_price_per_1m, out_price, rel_tol=1e-6)
    if reason_price is None:
        assert pricing.reasoning_price_per_1m is None
    else:
        assert math.isclose(float(pricing.reasoning_price_per_1m), reason_price, rel_tol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    "model",
    [
        "gpt-4.1-preview",
        "gpt-4o-mini",
        "gpt-4-vision-preview",
        "gpt-3.5-turbo",
        "claude-4-opus-20250514",
        "gemini-2.5-flash",
        "mock-model",
    ],
)
def test_registry_contains_v2_model_names(model):
    entry = get_model(model)
    assert entry is not None, f"Model {model} should be present after v2 port"
