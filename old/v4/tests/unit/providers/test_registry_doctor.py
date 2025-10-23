import pytest

from logillm.providers.registry import validate_registry_pricing


@pytest.mark.unit
def test_registry_has_pricing_for_core_models():
    missing = set(validate_registry_pricing())
    # Core v2 models that must have pricing
    core = {
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o",
        "o1",
        "o1-mini",
        "claude-3-haiku",
        "gemini-1.5-pro",
    }
    assert not (core & missing), f"Missing pricing for: {sorted(core & missing)}"
