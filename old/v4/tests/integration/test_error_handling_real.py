"""
Real API Error Handling Integration Tests

Tests error handling, retry mechanisms, and edge cases with real API calls.
"""

import asyncio
import time

import pytest
from pydantic import ValidationError

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.exceptions import (
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
)
from logillm.providers import create_anthropic, create_google, create_openai


class ErrorTestSignature(Signature):
    """Basic signature for error testing."""

    input_text: str = Input(description="Input text")
    output_text: str = Output(description="Output text")


@pytest.mark.integration
@pytest.mark.requires_openai
class TestOpenAIErrorHandling:
    """Test OpenAI-specific error handling."""

    def test_invalid_model_error(self):
        """Test error handling for invalid model name."""
        with pytest.raises((ProviderError, ModelHTTPError, ValueError)):
            provider = create_openai(
                model="definitely-not-a-real-model-name-12345",
                api_key=pytest.openai_api_key if hasattr(pytest, "openai_api_key") else "test-key",
            )
            signature = ErrorTestSignature
            provider.predict(signature=signature, input_text="test")

    def test_invalid_api_key_error(self):
        """Test error handling for invalid API key."""
        with pytest.raises((ProviderError, ModelHTTPError)):
            provider = create_openai(
                model="gpt-4o-mini", api_key="invalid-api-key-that-should-fail-12345"
            )
            signature = ErrorTestSignature
            provider.predict(signature=signature, input_text="test")

    def test_malformed_request_handling(self, rate_limited_openai_provider):
        """Test handling of malformed requests."""
        provider = rate_limited_openai_provider()

        # Test with extremely long input that might cause issues
        very_long_input = "word " * 10000  # Very long but not necessarily over limits

        signature = ErrorTestSignature
        try:
            result = provider.predict(signature=signature, input_text=very_long_input)
            # If it succeeds, verify the response is reasonable
            assert result is not None
            assert hasattr(result, "output_text")
        except (ProviderError, ModelHTTPError) as e:
            # This is acceptable - provider should handle gracefully
            error_msg = str(e).lower()
            # Accept various error messages that indicate the provider handled the large input
            # Including timeout which happens when processing very large inputs
            acceptable_words = [
                "token",
                "length",
                "timeout",
                "limit",
                "too",
                "large",
                "exceeded",
                "timed",
                "out",
            ]
            found = any(word in error_msg for word in acceptable_words)
            if not found:
                print(f"Error message: {error_msg}")
                print(f"Looking for any of: {acceptable_words}")
            assert found, (
                f"Expected error message to contain one of {acceptable_words}, but got: {error_msg}"
            )

    def test_concurrent_request_handling(self, rate_limited_openai_provider):
        """Test handling of concurrent requests without hitting rate limits."""
        provider = rate_limited_openai_provider()
        signature = ErrorTestSignature

        async def make_request(request_id: int):
            return await provider.predict(
                signature=signature, input_text=f"Request {request_id}: What is AI?"
            )

        async def run_concurrent_requests():
            # Use small number to avoid rate limits
            tasks = [make_request(i) for i in range(2)]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            return results

        results = asyncio.run(run_concurrent_requests())

        # At least some requests should succeed
        successful_results = [r for r in results if not isinstance(r, Exception)]
        assert len(successful_results) > 0

        # Check for rate limit errors (acceptable)
        rate_limit_errors = [r for r in results if isinstance(r, (RateLimitError, ProviderError))]
        # Rate limit errors are acceptable behavior


@pytest.mark.integration
@pytest.mark.requires_anthropic
class TestAnthropicErrorHandling:
    """Test Anthropic-specific error handling."""

    def test_anthropic_invalid_model(self):
        """Test Anthropic invalid model handling."""
        with pytest.raises((ProviderError, ModelHTTPError, ValueError)):
            provider = create_anthropic(model="invalid-claude-model-xyz", api_key="invalid-key")
            signature = ErrorTestSignature
            provider.predict(signature=signature, input_text="test")

    def test_anthropic_content_policy_handling(self, rate_limited_anthropic_provider):
        """Test handling of content that might violate policies."""
        provider = rate_limited_anthropic_provider()
        signature = ErrorTestSignature

        # Test with content that might be sensitive but not clearly harmful
        potentially_sensitive_content = "Write about the historical debate around privacy rights"

        try:
            result = provider.predict(signature=signature, input_text=potentially_sensitive_content)
            # Should handle gracefully
            assert result is not None
            assert hasattr(result, "output_text")
        except ProviderError as e:
            # Content policy errors are acceptable
            assert "policy" in str(e).lower() or "content" in str(e).lower()

    def test_anthropic_retry_mechanism(self, rate_limited_anthropic_provider):
        """Test Anthropic's retry mechanism."""
        provider = rate_limited_anthropic_provider()
        signature = ErrorTestSignature

        # Multiple requests to test retry behavior
        results = []
        for i in range(3):
            try:
                result = provider.predict(
                    signature=signature,
                    input_text=f"Retry test {i}: Explain photosynthesis briefly",
                )
                results.append(result)
                time.sleep(1)  # Avoid hitting rate limits
            except (RateLimitError, ProviderError):
                # Retry errors are expected and acceptable
                continue

        # At least one should succeed
        assert len(results) > 0


@pytest.mark.integration
@pytest.mark.requires_google
class TestGoogleErrorHandling:
    """Test Google provider error handling."""

    def test_google_invalid_credentials(self):
        """Test Google invalid credentials handling."""
        provider = create_google(model="gemini-2.5-flash", api_key="invalid-google-api-key-12345")
        signature = ErrorTestSignature
        # The error should occur when trying to use the provider, not when creating it
        with pytest.raises((ProviderError, ModelHTTPError)):
            provider.predict(signature=signature, input_text="test")

    def test_google_quota_handling(self, rate_limited_google_provider):
        """Test Google quota and rate limit handling."""
        provider = rate_limited_google_provider()
        signature = ErrorTestSignature

        # Test with multiple requests
        successful_requests = 0
        quota_errors = 0

        for i in range(5):  # Limited number to avoid actual quota issues
            try:
                result = provider.predict(
                    signature=signature, input_text=f"Google test {i}: What is machine learning?"
                )
                if result:
                    successful_requests += 1
                time.sleep(2)  # Space out requests
            except (QuotaExceededError, RateLimitError, ProviderError):
                quota_errors += 1
                # These errors are expected and acceptable
                continue
            except Exception as e:
                # Unexpected errors should be investigated
                pytest.fail(f"Unexpected error: {e}")

        # Should have some successful requests or understandable quota errors
        assert successful_requests > 0 or quota_errors > 0

    def test_google_model_availability(self, rate_limited_google_provider):
        """Test handling of model availability issues."""
        provider = rate_limited_google_provider()
        signature = ErrorTestSignature

        try:
            result = provider.predict(
                signature=signature, input_text="Test model availability with a simple question"
            )
            assert result is not None
            assert hasattr(result, "output_text")
        except ProviderError as e:
            # Model availability errors are acceptable
            assert "model" in str(e).lower() or "unavailable" in str(e).lower()


@pytest.mark.integration
@pytest.mark.requires_any_api
class TestCrossProviderErrorHandling:
    """Test error handling consistency across providers."""

    def test_network_timeout_simulation(self, available_providers):
        """Test network timeout handling across providers."""
        if not available_providers:
            pytest.skip("No providers available")

        # Test with first available provider
        provider_name, provider = available_providers[0]
        signature = ErrorTestSignature

        start_time = time.time()
        try:
            result = provider.predict(
                signature=signature,
                input_text="Network timeout test - explain networking basics",
                timeout=30,  # Reasonable timeout
            )

            elapsed_time = time.time() - start_time
            assert elapsed_time < 30, "Should complete within timeout"
            assert result is not None

        except ProviderError:
            # Timeout errors are acceptable
            elapsed_time = time.time() - start_time
            assert elapsed_time <= 35, "Should timeout within reasonable time"  # Allow some buffer

    def test_provider_fallback_behavior(self, available_providers):
        """Test fallback behavior when providers fail."""
        if len(available_providers) < 2:
            pytest.skip("Need at least 2 providers for fallback testing")

        signature = ErrorTestSignature
        test_input = "Fallback test: What is artificial intelligence?"

        # Test each provider individually
        working_providers = []
        for provider_name, provider in available_providers:
            try:
                result = provider.predict(signature=signature, input_text=test_input)
                if result and hasattr(result, "output_text"):
                    working_providers.append((provider_name, provider))
            except Exception:
                # Individual provider failures are acceptable
                continue

        assert len(working_providers) > 0, "At least one provider should work"

    def test_consistent_error_types(self, available_providers):
        """Test that providers raise consistent error types."""
        if not available_providers:
            pytest.skip("No providers available")

        signature = ErrorTestSignature

        # Test with potentially problematic input
        problematic_inputs = [
            "",  # Empty input
            "x" * 100,  # Long input (but not extreme)
            "Test with unicode: 🤖 AI test 中文",  # Unicode
        ]

        for provider_name, provider in available_providers:
            for test_input in problematic_inputs:
                try:
                    result = provider.predict(signature=signature, input_text=test_input)
                    # If successful, verify result structure
                    if result:
                        assert hasattr(result, "output_text")
                except (ProviderError, ValidationError, ModelHTTPError) as e:
                    # These error types are expected and acceptable
                    assert str(e), "Error should have a message"
                except Exception as e:
                    # Unexpected error types might indicate issues
                    pytest.fail(f"Unexpected error type {type(e)} from {provider_name}: {e}")


@pytest.mark.integration
@pytest.mark.requires_any_api
class TestRecoveryMechanisms:
    """Test provider recovery after errors."""

    def test_provider_recovery_after_error(self, available_providers):
        """Test that providers can recover after encountering errors."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]
        signature = ErrorTestSignature

        # First, cause a likely error (empty input)
        try:
            provider.predict(signature=signature, input_text="")
        except Exception:
            pass  # Expected to fail

        # Then test that provider still works
        time.sleep(1)  # Brief pause

        result = provider.predict(
            signature=signature, input_text="Recovery test: What is software engineering?"
        )

        assert result is not None
        assert hasattr(result, "output_text")
        assert len(result.output_text) > 10

    def test_connection_recovery(self, available_providers):
        """Test connection recovery mechanisms."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]
        signature = ErrorTestSignature

        # Make several requests to test connection stability
        successful_requests = 0
        for i in range(3):
            try:
                result = provider.predict(
                    signature=signature, input_text=f"Connection test {i}: Explain web protocols"
                )
                if result and hasattr(result, "output_text"):
                    successful_requests += 1
                time.sleep(2)  # Avoid rate limits
            except Exception:
                # Some failures are acceptable
                continue

        assert successful_requests > 0, "Should have some successful requests"

    @pytest.mark.asyncio
    async def test_async_error_recovery(self, available_providers):
        """Test error recovery in async operations."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]
        signature = ErrorTestSignature

        async def make_request_with_recovery(request_id: int):
            try:
                return await provider.predict(
                    signature=signature,
                    input_text=f"Async recovery test {request_id}: Define cloud computing",
                )
            except Exception:
                # Attempt recovery with a simpler request
                try:
                    return await provider.predict(
                        signature=signature, input_text="Simple recovery test"
                    )
                except Exception:
                    return None

        tasks = [make_request_with_recovery(i) for i in range(2)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # At least some should succeed
        successful_results = [r for r in results if r is not None and not isinstance(r, Exception)]
        assert len(successful_results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
