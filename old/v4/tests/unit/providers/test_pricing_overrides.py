import pytest

from logillm.providers.registry import apply_pricing_override, get_model


@pytest.mark.unit
def test_apply_pricing_override_updates_registry():
    model = "gpt-4.1-mini"
    entry = get_model(model)
    assert entry is not None
    old_in = entry.pricing.input_price_per_1m
    old_out = entry.pricing.output_price_per_1m

    try:
        apply_pricing_override(
            model, {"input_price_per_1m": old_in + 0.01, "output_price_per_1m": old_out + 0.02}
        )
        updated = get_model(model)
        assert updated is not None
        assert updated.pricing.input_price_per_1m == pytest.approx(old_in + 0.01)
        assert updated.pricing.output_price_per_1m == pytest.approx(old_out + 0.02)
    finally:
        # Restore old values to avoid side effects
        apply_pricing_override(
            model, {"input_price_per_1m": old_in, "output_price_per_1m": old_out}
        )
