import math

import pytest

from logillm.providers.registry import get_model


@pytest.mark.unit
def test_openai_gpt4o_pricing_matches_v2_defaults():
    entry = get_model("gpt-4o")
    assert entry is not None
    assert math.isclose(entry.pricing.input_price_per_1m, 5.0, rel_tol=1e-6)
    assert math.isclose(entry.pricing.output_price_per_1m, 15.0, rel_tol=1e-6)
