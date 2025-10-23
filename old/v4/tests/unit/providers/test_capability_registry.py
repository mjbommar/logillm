"""Unit tests for the model capability registry utilities.

Validates that we can query tool/structured-output support, modalities,
and token limits for both known (curated) and unknown (inferred) models.
"""

import pytest

from logillm.providers.registry import (
    apply_capability_override,
    get_limits,
    get_modalities,
    get_model,
    get_model_capabilities,
    infer_capabilities_for,
    supports_function_calling,
    supports_native_structured_output,
)


@pytest.mark.unit
class TestCapabilityRegistryKnownModels:
    def test_openai_known_model(self):
        entry = get_model("gpt-5-mini")
        assert entry is not None

        caps = get_model_capabilities("gpt-5-mini")
        assert caps.supports_function_calling is True
        assert caps.supports_json_mode is True
        assert supports_function_calling("gpt-5-mini") is True
        assert supports_native_structured_output("gpt-5-mini") is True

        mods = get_modalities("gpt-5-mini")
        # registry marks gpt-5-mini with supports_vision=True
        assert mods["image_input"] is True

        limits = get_limits("gpt-5-mini")
        assert limits["max_context_tokens"] is not None
        assert isinstance(limits["max_context_tokens"], int)

    def test_google_known_model(self):
        entry = get_model("gemini-2.5-flash")
        assert entry is not None

        assert supports_function_calling("gemini-2.5-flash") is True
        assert supports_native_structured_output("gemini-2.5-flash") is True

        mods = get_modalities("gemini-2.5-flash")
        assert mods["image_input"] is True
        # Many Gemini models support audio input; allow either value based on registry
        assert isinstance(mods["audio_input"], bool)

        limits = get_limits("gemini-2.5-flash")
        assert limits["max_context_tokens"] is not None

    def test_anthropic_known_model(self):
        entry = get_model("claude-4-sonnet")
        assert entry is not None

        # By registry, Claude supports function calling; JSON mode can vary, but in our
        # curated data it's True; accept bool here but ensure function-calling True.
        assert supports_function_calling("claude-4-sonnet") is True
        assert isinstance(supports_native_structured_output("claude-4-sonnet"), bool)


@pytest.mark.unit
class TestCapabilityRegistryInferredModels:
    def test_infer_openai_unknown(self):
        caps = infer_capabilities_for("gpt-x-unknown")
        assert caps.supports_function_calling is True
        assert caps.supports_json_mode is True
        assert supports_native_structured_output("gpt-x-unknown") is True

    def test_infer_anthropic_unknown(self):
        caps = infer_capabilities_for("claude-x-unknown")
        assert caps.supports_function_calling is True
        assert caps.supports_json_mode is False

    def test_infer_google_unknown(self):
        caps = infer_capabilities_for("gemini-x-unknown")
        assert caps.supports_function_calling is True
        assert caps.supports_json_mode is True
        mods = get_modalities("gemini-x-unknown")
        assert isinstance(mods["image_input"], bool)

    def test_apply_override(self):
        model = "gpt-override-test"
        # Baseline inference would set json_mode True for 'gpt-*'
        baseline = get_model_capabilities(model)
        assert baseline.supports_json_mode is True
        # Apply override to disable json mode and change limits
        apply_capability_override(model, {"supports_json_mode": False, "max_output_tokens": 999})
        updated = get_model_capabilities(model)
        assert updated.supports_json_mode is False
        assert updated.max_output_tokens == 999
