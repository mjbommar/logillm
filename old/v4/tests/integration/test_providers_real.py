"""
Comprehensive Integration Tests for Real Provider APIs

Tests the complete provider system with actual API calls to verify:
- Basic text completion
- Structured output with signatures
- Multiple field handling
- Streaming responses
- Error handling and retries
- Adapter integration (JSON, Chat, Markdown)
- Azure OpenAI support
- Google service account authentication

Uses real API keys from environment variables and cheaper models for cost control.
"""

import os
from datetime import UTC, datetime
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel, Field

from logillm.core.adapters.base import AdapterFormat
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.exceptions import ModelHTTPError, ProviderError, RateLimitError
from logillm.providers import create_anthropic, create_google, create_openai

# Test Models - using cheaper models for cost control
TEST_MODELS = {
    "openai": "gpt-4o-mini",  # Cheap and fast
    "anthropic": "claude-sonnet-4-20250514",  # Using Claude Sonnet 4 as requested
    "google": "gemini-2.5-flash",  # Cheap and fast
}

# API Key checks
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
GOOGLE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")


# Test Signature Classes
class BasicCompletion(Signature):
    """Simple text completion signature."""

    task: str = Input(description="A simple task to complete")
    result: str = Output(description="The completed result")


class StructuredAnalysis(Signature):
    """Multi-field structured output signature."""

    text: str = Input(description="Text to analyze")
    sentiment: str = Output(description="Sentiment: positive, negative, or neutral")
    summary: str = Output(description="Brief summary of the text")
    key_points: List[str] = Output(description="List of key points")
    confidence: float = Output(description="Confidence score between 0 and 1")


class JsonDataExtraction(Signature):
    """JSON-focused data extraction signature."""

    raw_data: str = Input(description="Raw text containing data")
    extracted_data: Dict[str, Any] = Output(description="Extracted structured data")
    data_quality: str = Output(description="Quality assessment: high, medium, low")


# Pydantic Models for Testing
class PersonInfo(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age in years")
    city: str = Field(description="City where person lives")
    occupation: str = Field(description="Person's job or occupation")


class TaskResult(BaseModel):
    task_completed: bool = Field(description="Whether the task was completed")
    result_text: str = Field(description="The result or explanation")
    processing_time: float = Field(description="Time taken in seconds")


# Fixtures
@pytest.fixture
def openai_provider():
    """Create OpenAI provider if API key is available."""
    if not OPENAI_API_KEY:
        pytest.skip("OPENAI_API_KEY not available")
    return create_openai(model=TEST_MODELS["openai"], api_key=OPENAI_API_KEY)


@pytest.fixture
def anthropic_provider():
    """Create Anthropic provider if API key is available."""
    if not ANTHROPIC_API_KEY:
        pytest.skip("ANTHROPIC_API_KEY not available")
    return create_anthropic(model=TEST_MODELS["anthropic"], api_key=ANTHROPIC_API_KEY)


@pytest.fixture
def google_provider():
    """Create Google provider if API key is available."""
    if not GOOGLE_API_KEY:
        pytest.skip("GEMINI_API_KEY or GOOGLE_API_KEY not available")
    return create_google(model=TEST_MODELS["google"], api_key=GOOGLE_API_KEY)


@pytest.fixture
def azure_openai_provider():
    """Create Azure OpenAI provider if configured."""
    if not (AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY):
        pytest.skip("Azure OpenAI credentials not available")
    return create_openai(
        model="gpt-4o-mini",  # Assuming this deployment exists
        api_key=AZURE_OPENAI_API_KEY,
        base_url=AZURE_OPENAI_ENDPOINT,
        api_version="2024-02-01",
    )


@pytest.fixture
def google_service_account_provider():
    """Create Google provider with service account if configured."""
    if not GOOGLE_SERVICE_ACCOUNT_JSON:
        pytest.skip("Google service account credentials not available")
    return create_google(
        model=TEST_MODELS["google"],
        # Service account auth handled by environment variable
    )


@pytest.fixture
def all_providers(openai_provider, anthropic_provider, google_provider):
    """All available providers for multi-provider tests."""
    providers = []
    try:
        providers.append(("openai", openai_provider))
    except pytest.skip.Exception:
        pass
    try:
        providers.append(("anthropic", anthropic_provider))
    except pytest.skip.Exception:
        pass
    try:
        providers.append(("google", google_provider))
    except pytest.skip.Exception:
        pass

    if not providers:
        pytest.skip("No API keys available for testing")
    return providers


# Basic Provider Tests
class TestBasicProviderFunctionality:
    """Test basic provider functionality with real APIs."""

    @pytest.mark.integration
    @pytest.mark.openai
    def test_openai_basic_completion(self, openai_provider):
        """Test basic OpenAI completion."""
        signature = BasicCompletion()
        result = openai_provider.predict(
            signature=signature, task="Write a haiku about programming"
        )

        assert result is not None
        assert "result" in result.outputs
        assert isinstance(result.outputs["result"], str)
        assert len(result.outputs["result"]) > 10  # Should be more than trivial

        # Check usage tracking
        assert hasattr(result, "usage")
        assert result.usage.total_tokens > 0

    @pytest.mark.integration
    @pytest.mark.anthropic
    def test_anthropic_basic_completion(self, anthropic_provider):
        """Test basic Anthropic completion."""
        signature = BasicCompletion()
        result = anthropic_provider.predict(
            signature=signature, task="Explain quantum computing in one sentence"
        )

        assert result is not None
        assert hasattr(result, "result")
        assert isinstance(result.result, str)
        assert len(result.result) > 20
        assert result.usage.total_tokens > 0

    @pytest.mark.integration
    @pytest.mark.google
    def test_google_basic_completion(self, google_provider):
        """Test basic Google completion."""
        signature = BasicCompletion()
        result = google_provider.predict(
            signature=signature, task="List three benefits of renewable energy"
        )

        assert result is not None
        assert hasattr(result, "result")
        assert isinstance(result.result, str)
        assert len(result.result) > 20
        assert result.usage.total_tokens > 0

    @pytest.mark.integration
    @pytest.mark.parametrize("provider_name,provider", [])
    def test_all_providers_basic_completion(self, provider_name, provider, all_providers):
        """Test basic completion across all available providers."""
        # Dynamically parametrize with available providers
        pytest.param.values = all_providers

        signature = BasicCompletion()
        result = provider.predict(
            signature=signature,
            task=f"Generate a creative greeting using the word '{provider_name}'",
        )

        assert result is not None
        assert hasattr(result, "result")
        assert isinstance(result.result, str)
        assert provider_name.lower() not in result.result.lower()  # Should be creative
        assert result.usage.total_tokens > 0


# Structured Output Tests
class TestStructuredOutput:
    """Test structured output generation with real APIs."""

    @pytest.mark.integration
    @pytest.mark.openai
    def test_openai_structured_analysis(self, openai_provider):
        """Test OpenAI structured output with multiple fields."""
        signature = StructuredAnalysis()
        test_text = "I absolutely love this new coffee shop! The atmosphere is amazing and the baristas are so friendly. However, the prices are a bit steep for daily visits."

        result = openai_provider.predict(signature=signature, text=test_text)

        # Verify all fields are present and correct types
        assert hasattr(result, "sentiment")
        assert result.sentiment.lower() in ["positive", "negative", "neutral"]
        assert hasattr(result, "summary")
        assert isinstance(result.summary, str)
        assert len(result.summary) > 10
        assert hasattr(result, "key_points")
        assert isinstance(result.key_points, list)
        assert len(result.key_points) > 0
        assert hasattr(result, "confidence")
        assert isinstance(result.confidence, float)
        assert 0 <= result.confidence <= 1

    @pytest.mark.integration
    @pytest.mark.anthropic
    def test_anthropic_json_extraction(self, anthropic_provider):
        """Test Anthropic JSON data extraction."""
        signature = JsonDataExtraction()
        test_data = "Contact: John Smith, age 32, works as Software Engineer at TechCorp in San Francisco. Email: john@example.com, Phone: +1-555-0123"

        result = anthropic_provider.predict(signature=signature, raw_data=test_data)

        assert hasattr(result, "extracted_data")
        assert isinstance(result.extracted_data, dict)
        assert len(result.extracted_data) > 0
        assert hasattr(result, "data_quality")
        assert result.data_quality.lower() in ["high", "medium", "low"]

    @pytest.mark.integration
    @pytest.mark.google
    def test_google_pydantic_model_output(self, google_provider):
        """Test Google provider with Pydantic model output."""

        # Create a signature that outputs a Pydantic model
        class PersonExtraction(Signature):
            description: str = Input(description="Description of a person")
            person: PersonInfo = Output(description="Extracted person information")

        signature = PersonExtraction()
        description = "Meet Sarah Johnson, a 28-year-old graphic designer from Portland who loves hiking and photography."

        result = google_provider.predict(signature=signature, description=description)

        assert hasattr(result, "person")
        assert isinstance(result.person, PersonInfo)
        assert result.person.name
        assert result.person.age > 0
        assert result.person.city
        assert result.person.occupation


# Adapter Integration Tests
class TestAdapterIntegration:
    """Test integration with different adapter formats."""

    @pytest.mark.integration
    @pytest.mark.openai
    def test_json_adapter_integration(self, openai_provider):
        """Test JSON adapter with real API calls."""
        signature = StructuredAnalysis()

        # Test with explicit JSON adapter format
        result = openai_provider.predict(
            signature=signature,
            text="This product exceeded my expectations in every way!",
            adapter_format=AdapterFormat.JSON,
        )

        assert hasattr(result, "sentiment")
        assert result.sentiment.lower() == "positive"

    @pytest.mark.integration
    @pytest.mark.anthropic
    def test_chat_adapter_integration(self, anthropic_provider):
        """Test Chat adapter with real API calls."""
        signature = BasicCompletion()

        result = anthropic_provider.predict(
            signature=signature,
            task="Respond as a helpful assistant: What is machine learning?",
            adapter_format=AdapterFormat.CHAT,
        )

        assert hasattr(result, "result")
        assert "machine learning" in result.result.lower()

    @pytest.mark.integration
    @pytest.mark.google
    def test_markdown_adapter_integration(self, google_provider):
        """Test Markdown adapter with real API calls."""
        signature = BasicCompletion()

        result = google_provider.predict(
            signature=signature,
            task="Create a markdown formatted list of Python best practices",
            adapter_format=AdapterFormat.MARKDOWN,
        )

        assert hasattr(result, "result")
        # Should contain markdown formatting
        assert any(char in result.result for char in ["#", "*", "-", "`"])

    @pytest.mark.integration
    @pytest.mark.anthropic
    def test_yaml_adapter_integration(self, anthropic_provider):
        """Test YAML adapter with real API calls (single-field output)."""
        signature = BasicCompletion()

        result = anthropic_provider.predict(
            signature=signature,
            task="Reply with a brief YAML mapping with key 'result' describing what machine learning is.",
            adapter_format=AdapterFormat.YAML,
        )

        assert hasattr(result, "result")
        assert isinstance(result.result, str) and len(result.result) > 0


# Streaming Tests
class TestStreamingResponses:
    """Test streaming functionality with real APIs."""

    @pytest.mark.integration
    @pytest.mark.openai
    @pytest.mark.asyncio
    async def test_openai_streaming(self, openai_provider):
        """Test OpenAI streaming responses."""
        signature = BasicCompletion()

        chunks = []
        async for chunk in openai_provider.predict_stream(
            signature=signature,
            task="Write a short story about a robot learning to paint, stream the response",
        ):
            chunks.append(chunk)

        assert len(chunks) > 1  # Should have multiple chunks

        # Reconstruct full response
        full_text = "".join(chunk.content for chunk in chunks if hasattr(chunk, "content"))
        assert len(full_text) > 50
        assert "robot" in full_text.lower()

    @pytest.mark.integration
    @pytest.mark.anthropic
    @pytest.mark.asyncio
    async def test_anthropic_streaming(self, anthropic_provider):
        """Test Anthropic streaming responses."""
        signature = BasicCompletion()

        chunks = []
        async for chunk in anthropic_provider.predict_stream(
            signature=signature, task="Describe the process of photosynthesis step by step"
        ):
            chunks.append(chunk)

        assert len(chunks) > 1

        full_text = "".join(chunk.content for chunk in chunks if hasattr(chunk, "content"))
        assert "photosynthesis" in full_text.lower()


# Error Handling and Retry Tests
class TestErrorHandlingAndRetries:
    """Test error handling and retry mechanisms."""

    @pytest.mark.integration
    @pytest.mark.openai
    def test_invalid_model_error(self):
        """Test error handling for invalid model."""
        with pytest.raises((ProviderError, ModelHTTPError)):
            provider = create_openai(model="nonexistent-model-xyz123", api_key=OPENAI_API_KEY)
            signature = BasicCompletion()
            provider.predict(signature=signature, task="This should fail")

    @pytest.mark.integration
    @pytest.mark.anthropic
    def test_invalid_api_key_error(self):
        """Test error handling for invalid API key."""
        with pytest.raises((ProviderError, ModelHTTPError)):
            provider = create_anthropic(
                model=TEST_MODELS["anthropic"], api_key="invalid-api-key-xyz123"
            )
            signature = BasicCompletion()
            provider.predict(signature=signature, task="This should fail")

    @pytest.mark.integration
    @pytest.mark.openai
    def test_rate_limit_handling(self, openai_provider):
        """Test rate limit handling (careful not to actually hit limits)."""
        signature = BasicCompletion()

        # Make multiple rapid requests to test rate limiting gracefully
        tasks = [f"Task {i}: Generate a random number" for i in range(3)]
        results = []

        for task in tasks:
            try:
                result = openai_provider.predict(signature=signature, task=task)
                results.append(result)
            except RateLimitError:
                # This is expected behavior - provider should handle gracefully
                pass

        # At least some should succeed
        assert len(results) > 0

    @pytest.mark.integration
    def test_retry_mechanism(self, openai_provider):
        """Test retry mechanism with temporary failures."""
        signature = BasicCompletion()

        # This test relies on the provider's built-in retry logic
        # for handling temporary network issues
        result = openai_provider.predict(
            signature=signature,
            task="Simple task that should succeed with retries if needed",
            # Note: retries are configured at the provider level, not per-call
        )

        assert result is not None
        assert hasattr(result, "result")


# Azure OpenAI Tests
class TestAzureOpenAI:
    """Test Azure OpenAI integration."""

    @pytest.mark.integration
    @pytest.mark.openai
    def test_azure_openai_basic_completion(self, azure_openai_provider):
        """Test basic Azure OpenAI completion."""
        signature = BasicCompletion()
        result = azure_openai_provider.predict(
            signature=signature, task="Explain the difference between Azure and regular OpenAI"
        )

        assert result is not None
        assert hasattr(result, "result")
        assert isinstance(result.result, str)
        assert len(result.result) > 20

    @pytest.mark.integration
    @pytest.mark.openai
    def test_azure_openai_structured_output(self, azure_openai_provider):
        """Test Azure OpenAI structured output."""
        signature = StructuredAnalysis()
        result = azure_openai_provider.predict(
            signature=signature,
            text="Azure OpenAI provides enterprise-grade AI capabilities with enhanced security and compliance features.",
        )

        assert hasattr(result, "sentiment")
        assert hasattr(result, "summary")
        assert hasattr(result, "key_points")
        assert hasattr(result, "confidence")


# Google Service Account Tests
class TestGoogleServiceAccount:
    """Test Google provider with service account authentication."""

    @pytest.mark.integration
    @pytest.mark.google
    def test_service_account_basic_completion(self, google_service_account_provider):
        """Test Google service account basic completion."""
        signature = BasicCompletion()
        result = google_service_account_provider.predict(
            signature=signature, task="Explain the benefits of using Google Cloud service accounts"
        )

        assert result is not None
        assert hasattr(result, "result")
        assert "service account" in result.result.lower()

    @pytest.mark.integration
    @pytest.mark.google
    def test_service_account_structured_output(self, google_service_account_provider):
        """Test Google service account structured output."""
        signature = StructuredAnalysis()
        result = google_service_account_provider.predict(
            signature=signature,
            text="Google Cloud service accounts provide secure, programmatic access to GCP resources without requiring user credentials.",
        )

        assert hasattr(result, "sentiment")
        assert hasattr(result, "summary")
        assert hasattr(result, "key_points")


# Performance and Cost Tests
class TestPerformanceAndCosts:
    """Test performance characteristics and cost tracking."""

    @pytest.mark.integration
    @pytest.mark.parametrize("provider_name,provider", [])
    def test_response_time_tracking(self, provider_name, provider, all_providers):
        """Test response time tracking across providers."""
        pytest.param.values = all_providers

        signature = BasicCompletion()
        start_time = datetime.now(UTC)

        result = provider.predict(signature=signature, task="Quick response test - just say 'OK'")

        end_time = datetime.now(UTC)
        response_time = (end_time - start_time).total_seconds()

        assert result is not None
        assert response_time < 30  # Should respond within 30 seconds

        # Check if usage tracking is working
        assert hasattr(result, "usage")
        assert result.usage.total_tokens > 0

    @pytest.mark.integration
    def test_token_usage_tracking(self, openai_provider):
        """Test detailed token usage tracking."""
        signature = StructuredAnalysis()

        result = openai_provider.predict(
            signature=signature,
            text="This is a short text for testing token usage tracking functionality in the LogiLLM framework.",
        )

        assert hasattr(result, "usage")
        assert result.usage.prompt_tokens > 0
        assert result.usage.completion_tokens > 0
        assert (
            result.usage.total_tokens == result.usage.prompt_tokens + result.usage.completion_tokens
        )

    @pytest.mark.integration
    def test_cost_estimation(self, openai_provider):
        """Test cost estimation functionality."""
        signature = BasicCompletion()

        result = openai_provider.predict(signature=signature, task="Cost estimation test")

        # Check if cost information is available
        if hasattr(result, "cost_estimate"):
            assert result.cost_estimate >= 0

        # At minimum, usage should be tracked for cost calculation
        assert hasattr(result, "usage")
        assert result.usage.total_tokens > 0


# Multi-Provider Comparison Tests
class TestMultiProviderComparisons:
    """Test consistency across providers."""

    @pytest.mark.integration
    @pytest.mark.slow
    def test_consistency_across_providers(self, all_providers):
        """Test output consistency for same task across providers."""
        signature = BasicCompletion()
        task = "List exactly 3 programming languages that are good for beginners"

        results = {}
        for provider_name, provider in all_providers:
            result = provider.predict(signature=signature, task=task)
            results[provider_name] = result.result

        # All should return some form of list
        assert len(results) > 0
        for provider_name, result in results.items():
            assert len(result) > 10
            # Should mention programming languages
            assert any(
                lang in result.lower()
                for lang in ["python", "javascript", "java", "c++", "go", "rust"]
            )

    @pytest.mark.integration
    @pytest.mark.slow
    def test_structured_output_consistency(self, all_providers):
        """Test structured output consistency across providers."""
        if len(all_providers) < 2:
            pytest.skip("Need at least 2 providers for consistency testing")

        signature = StructuredAnalysis()
        text = "I'm really excited about this new AI technology! It's going to change everything, though I'm a bit worried about job displacement."

        results = {}
        for provider_name, provider in all_providers:
            result = provider.predict(signature=signature, text=text)
            results[provider_name] = result

        # All should identify similar sentiment
        sentiments = [result.sentiment.lower() for result in results.values()]
        # Should all be either positive or neutral (mixed message)
        assert all(s in ["positive", "neutral"] for s in sentiments)

        # All should generate some key points
        for provider_name, result in results.items():
            assert len(result.key_points) > 0
            assert all(isinstance(point, str) for point in result.key_points)


if __name__ == "__main__":
    # Allow running individual test classes
    pytest.main([__file__])
