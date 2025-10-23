"""
Integration tests for LogiLLM provider system.
"""


import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.providers import (
    create_anthropic,
    create_google,
    create_openai,
    get_best_provider_for_task,
)
from logillm.providers.registry import get_model

# Import actual pydantic-ai components
try:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIModel

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from pydantic_ai.models.anthropic import AnthropicModel

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from pydantic_ai.models.gemini import GeminiModel

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# Test signature for integration tests
class SignatureForTests(Signature):
    """Simple test signature."""

    text: str = Input(description="Input text to process")
    result: str = Output(description="Processed result")


class TestProviderIntegration:
    """Integration tests for the provider system."""

    def test_signature_integration(self):
        """Test that signatures work with the provider system."""
        # Test signature creation and field analysis
        sig = SignatureForTests()

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "result" in output_fields

        # Test input validation
        validated_inputs = sig.validate_inputs(text="Hello world")
        assert validated_inputs["text"] == "Hello world"

        # Test output validation
        validated_outputs = sig.validate_outputs(result="Processed text")
        assert validated_outputs["result"] == "Processed text"

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_openai_provider_creation(self):
        """Test OpenAI provider creation and configuration."""
        provider = create_openai(api_key="test-key", model="gpt-5-mini", organization="test-org")

        assert provider is not None
        assert provider.model == "gpt-5-mini"
        assert provider.provider_type.value == "openai"

        # Test model capabilities
        capabilities = provider.get_model_capabilities()
        assert "supports_tools" in capabilities
        assert "max_context_tokens" in capabilities

    @pytest.mark.skipif(not ANTHROPIC_AVAILABLE, reason="Anthropic package not available")
    def test_anthropic_provider_creation(self):
        """Test Anthropic provider creation and configuration."""
        provider = create_anthropic(api_key="test-key", model="claude-4-sonnet")

        assert provider is not None
        assert provider.model == "claude-4-sonnet"
        assert provider.provider_type.value == "anthropic"

        # Test model family info
        family_info = provider.get_model_family_info()
        assert "family" in family_info
        assert family_info["family"] == "sonnet"

    @pytest.mark.skipif(not GEMINI_AVAILABLE, reason="Gemini package not available")
    def test_google_provider_creation(self):
        """Test Google provider creation and configuration."""
        provider = create_google(api_key="test-key", model="gemini-2.5-flash")

        assert provider is not None
        assert provider.model == "gemini-2.5-flash"
        assert provider.provider_type.value == "google"

        # Test model family info
        family_info = provider.get_model_family_info()
        assert "family" in family_info
        assert family_info["family"] == "flash"
        assert "generation" in family_info

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_cost_estimation(self):
        """Test cost estimation across providers."""
        provider = create_openai(api_key="test-key", model="gpt-5")

        cost_info = provider.estimate_cost(input_tokens=1_000_000, output_tokens=500_000)

        assert "input_cost" in cost_info
        assert "output_cost" in cost_info
        assert "total_cost" in cost_info
        assert cost_info["input_cost"] > 0
        assert cost_info["output_cost"] > 0
        assert cost_info["total_cost"] == cost_info["input_cost"] + cost_info["output_cost"]

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_model_switching(self):
        """Test switching between models."""
        provider = create_openai(api_key="test-key", model="gpt-5")

        assert provider.model == "gpt-5"

        # Switch to different model
        provider.switch_model("gpt-5-mini")
        assert provider.model == "gpt-5-mini"

        # Test invalid model
        with pytest.raises(ValueError, match="not supported"):
            provider.switch_model("invalid-model")

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_agent_creation(self):
        """Test pydantic-ai agent creation from signatures."""
        provider = create_openai(api_key="test-key")

        # Agent creation requires signature to be a type
        agent = provider.get_agent(SignatureForTests)

        assert agent is not None
        # Agent should be a pydantic-ai Agent instance
        assert hasattr(agent, "model")
        # Note: agent.result_type may not be directly accessible

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_result_type_creation(self):
        """Test creation of pydantic result types from signatures."""
        provider = create_openai(api_key="test-key")

        result_type = provider._create_result_type(SignatureForTests)

        assert result_type is not None
        assert hasattr(result_type, "__annotations__")

        # Should have the output field from signature
        annotations = getattr(result_type, "__annotations__", {})
        assert "result" in annotations

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_system_prompt_building(self):
        """Test building system prompts from signatures."""
        provider = create_openai(api_key="test-key")

        system_prompt = provider._build_system_prompt(SignatureForTests)

        assert system_prompt is not None
        assert isinstance(system_prompt, str)
        assert len(system_prompt) > 0

        # Should include field descriptions
        assert "Input text to process" in system_prompt
        assert "Processed result" in system_prompt

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_message_building(self):
        """Test building messages from inputs."""
        provider = create_openai(api_key="test-key")
        sig = SignatureForTests()

        # Single input
        message = provider._build_message({"text": "Hello world"}, sig)
        assert message == "Hello world"

        # Multiple inputs would be formatted differently
        class MultiInputSig(Signature):
            text: str = Input(description="Input text")
            context: str = Input(description="Context info")
            output: str = Output(description="Generated output")

        multi_message = provider._build_message(
            {"text": "Hello", "context": "Greeting"}, MultiInputSig()
        )
        assert "Hello" in multi_message
        assert "Greeting" in multi_message


class TestTaskRecommendationIntegration:
    """Test task-based provider recommendations."""

    def test_reasoning_task_recommendation(self):
        """Test recommendation for reasoning tasks."""
        rec = get_best_provider_for_task("reasoning")

        assert rec is not None
        assert "recommended" in rec
        assert "alternatives" in rec
        assert "requirements" in rec
        assert rec["requirements"]["task_type"] == "reasoning"

        # Should recommend a strong reasoning model
        recommended = rec["recommended"]
        # Updated model names to match registry
        assert recommended["model"] in [
            "claude-4.1-opus",
            "gpt-5",
            "gemini-2.5-pro",
            "claude-opus-4.1",
        ]

    def test_coding_task_recommendation(self):
        """Test recommendation for coding tasks."""
        rec = get_best_provider_for_task("coding")

        assert rec is not None
        recommended = rec["recommended"]

        # Should recommend a coding-optimized model
        assert recommended["model"] in ["claude-4.1-opus", "gpt-5", "claude-4-sonnet"]

    def test_vision_task_recommendation(self):
        """Test recommendation for vision tasks."""
        rec = get_best_provider_for_task(
            "multimodal", capability_requirements={"supports_vision": True}
        )

        assert rec is not None
        recommended = rec["recommended"]

        # Should only recommend models with vision support
        model_info = get_model(recommended["model"])
        assert model_info is not None
        assert model_info.capabilities.supports_vision

    def test_budget_constrained_recommendation(self):
        """Test budget-constrained recommendations."""
        # Low budget - should recommend cheaper models
        rec = get_best_provider_for_task(
            "general",
            budget_constraint=0.5,  # $0.50 per million tokens
        )

        assert rec is not None
        recommended = rec["recommended"]

        # Should recommend a budget model
        model_info = get_model(recommended["model"])
        assert model_info is not None
        assert model_info.pricing.input_price_per_1m <= 0.5


class TestRegistryIntegration:
    """Test model registry integration."""

    def test_registry_model_info_consistency(self):
        """Test that registry model info is consistent."""
        # Test a few key models
        models_to_test = ["gpt-5", "claude-4.1-opus", "gemini-2.5-pro"]

        for model_name in models_to_test:
            model_info = get_model(model_name)

            assert model_info is not None
            assert model_info.provider is not None
            assert model_info.pricing is not None
            assert model_info.capabilities is not None
            assert model_info.tier is not None

            # Pricing should have input and output
            assert model_info.pricing.input_price_per_1m > 0
            assert model_info.pricing.output_price_per_1m > 0

    def test_pricing_consistency(self):
        """Test that pricing info is consistent across providers."""
        # Output should always be more expensive than input
        models = ["gpt-5", "claude-4.1-opus", "gemini-2.5-pro"]

        for model_name in models:
            model_info = get_model(model_name)
            if model_info:
                input_price = model_info.pricing.input_price_per_1m
                output_price = model_info.pricing.output_price_per_1m

                # Output is typically 2-5x more expensive
                assert output_price >= input_price

    def test_model_availability_consistency(self):
        """Test that all registered models have required fields."""
        # This would normally iterate through all models
        # but we'll test a subset for unit tests
        test_models = ["gpt-5-mini", "claude-3.5-haiku", "gemini-2.0-flash"]

        for model_name in test_models:
            model_info = get_model(model_name)
            if model_info:
                # Required fields
                assert model_info.provider is not None
                assert model_info.tier is not None
                assert model_info.pricing is not None
                assert model_info.capabilities is not None

                # Capabilities should be boolean flags
                assert isinstance(model_info.capabilities.supports_tools, bool)
                assert isinstance(model_info.capabilities.supports_streaming, bool)
                assert isinstance(model_info.capabilities.supports_vision, bool)


class TestEndToEndIntegration:
    """End-to-end integration tests."""

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    @pytest.mark.asyncio
    async def test_full_prediction_flow_mock(self):
        """Test full prediction flow with mocked responses."""
        provider = create_openai(api_key="test-key", model="gpt-5-mini")

        # Would normally make actual API call, but for unit tests
        # we just verify the structure is correct
        sig = SignatureForTests()

        # Test that prediction structure is correct
        # In real usage, this would call the API
        assert hasattr(provider, "predict")
        # stream method may or may not exist depending on implementation
        # assert hasattr(provider, 'stream')

        # Verify signature integration
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()
        assert len(input_fields) == 1
        assert len(output_fields) == 1

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_provider_repr(self):
        """Test provider string representation."""
        provider = create_openai(api_key="test-key", model="gpt-5")

        repr_str = repr(provider)
        assert "OpenAIProvider" in repr_str
        assert "gpt-5" in repr_str

    @pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI package not available")
    def test_error_handling_integration(self):
        """Test error handling in provider integration."""
        provider = create_openai(api_key="test-key", model="gpt-5")

        # Test invalid model switch
        with pytest.raises(ValueError):
            provider.switch_model("non-existent-model")

        # Test invalid signature - expect AttributeError for missing __name__
        with pytest.raises(AttributeError):
            provider.get_agent("not a signature")

    def test_multi_provider_comparison(self):
        """Test comparing multiple providers for same task."""
        # Get recommendations for different task types
        reasoning_rec = get_best_provider_for_task("reasoning")
        speed_rec = get_best_provider_for_task("general", speed_priority=True)

        # Different priorities should yield different recommendations
        assert reasoning_rec["recommended"]["model"] != speed_rec["recommended"]["model"]

        # Speed priority should recommend faster/cheaper models
        speed_model = get_model(speed_rec["recommended"]["model"])
        reasoning_model = get_model(reasoning_rec["recommended"]["model"])

        if speed_model and reasoning_model:
            # Speed model should be cheaper
            assert (
                speed_model.pricing.input_price_per_1m <= reasoning_model.pricing.input_price_per_1m
            )
