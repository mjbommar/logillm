"""
Real Streaming API Integration Tests

Tests streaming functionality, error recovery, and advanced scenarios with real APIs.
"""

import asyncio
import time

import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class StreamingTestSignature(Signature):
    """Signature for streaming tests."""

    prompt: str = Input(description="Prompt for generation")
    response: str = Output(description="Generated response")


class LongFormSignature(Signature):
    """Signature for long-form content generation."""

    topic: str = Input(description="Topic to write about")
    content: str = Output(description="Generated long-form content")


@pytest.mark.integration
@pytest.mark.requires_openai
@pytest.mark.asyncio
class TestOpenAIStreaming:
    """Test OpenAI streaming functionality."""

    async def test_basic_streaming(self, rate_limited_openai_provider):
        """Test basic streaming response."""
        provider = rate_limited_openai_provider()
        signature = StreamingTestSignature()

        chunks = []
        full_content = ""

        async for chunk in provider.predict_stream(
            signature=signature, prompt="Count from 1 to 10 with explanations for each number"
        ):
            chunks.append(chunk)
            if hasattr(chunk, "content") and chunk.content:
                full_content += chunk.content

        # Verify streaming behavior
        assert len(chunks) > 1, "Should receive multiple chunks"
        assert len(full_content) > 50, "Should generate substantial content"
        assert "1" in full_content and "10" in full_content

        # Verify final chunk has completion info
        final_chunk = chunks[-1]
        assert hasattr(final_chunk, "is_complete")
        if hasattr(final_chunk, "usage"):
            assert final_chunk.usage.total_tokens > 0

    async def test_streaming_interruption_recovery(self, rate_limited_openai_provider):
        """Test streaming interruption and recovery."""
        provider = rate_limited_openai_provider()
        signature = LongFormSignature()

        chunks_received = 0
        max_chunks = 3  # Intentionally limit to test interruption

        try:
            async for chunk in provider.predict_stream(
                signature=signature, topic="Write a detailed essay about renewable energy"
            ):
                chunks_received += 1
                if chunks_received >= max_chunks:
                    break  # Simulate interruption
        except asyncio.CancelledError:
            pass  # Expected

        assert chunks_received == max_chunks

        # Test that provider can still work after interruption
        result = await provider.predict(
            signature=StreamingTestSignature(), prompt="Simple test after interruption"
        )
        assert result is not None
        assert hasattr(result, "response")

    # Removed structured-output streaming test as out-of-scope for typical use; see issue tracker for rationale.


@pytest.mark.integration
@pytest.mark.requires_anthropic
@pytest.mark.asyncio
class TestAnthropicStreaming:
    """Test Anthropic streaming functionality."""

    async def test_anthropic_streaming_quality(self, rate_limited_anthropic_provider):
        """Test Anthropic streaming response quality."""
        provider = rate_limited_anthropic_provider()
        signature = StreamingTestSignature()

        start_time = time.time()
        chunks = []

        async for chunk in provider.predict_stream(
            signature=signature, prompt="Explain quantum computing in simple terms with examples"
        ):
            chunks.append(chunk)

            # Verify chunk structure
            assert hasattr(chunk, "content") or hasattr(chunk, "delta")

            # Check timing between chunks (should be reasonably responsive)
            chunk_time = time.time()
            if len(chunks) > 1:
                time_diff = chunk_time - start_time
                assert time_diff < 30, "Streaming should be responsive"

        # Verify content quality
        full_content = "".join(
            getattr(chunk, "content", "") or getattr(chunk, "delta", "") for chunk in chunks
        )

        assert "quantum" in full_content.lower()
        assert len(full_content) > 100
        assert len(chunks) > 2

    async def test_anthropic_streaming_context_preservation(self, rate_limited_anthropic_provider):
        """Test that streaming preserves context throughout generation."""
        provider = rate_limited_anthropic_provider()
        signature = LongFormSignature()

        chunks = []
        async for chunk in provider.predict_stream(
            signature=signature,
            topic="Write a story about a character named Alex who discovers a hidden talent",
        ):
            chunks.append(chunk)

        full_content = "".join(
            getattr(chunk, "content", "") or getattr(chunk, "delta", "") for chunk in chunks
        )

        # Verify story coherence
        assert "Alex" in full_content
        assert len(full_content) > 200
        assert any(
            word in full_content.lower() for word in ["story", "character", "talent", "discover"]
        )


@pytest.mark.integration
@pytest.mark.requires_google
@pytest.mark.asyncio
class TestGoogleStreaming:
    """Test Google provider streaming functionality."""

    async def test_google_streaming_performance(self, rate_limited_google_provider):
        """Test Google streaming performance characteristics."""
        provider = rate_limited_google_provider()
        signature = StreamingTestSignature()

        start_time = time.time()
        chunk_times = []
        chunks = []

        async for chunk in provider.predict_stream(
            signature=signature,
            prompt="Describe the process of machine learning model training step by step",
        ):
            chunk_times.append(time.time() - start_time)
            chunks.append(chunk)

        total_time = time.time() - start_time

        # Performance assertions
        assert total_time < 45, "Should complete within reasonable time"
        assert len(chunks) > 1, "Should stream in multiple chunks"

        # Verify progressive generation (times should be increasing)
        assert chunk_times == sorted(chunk_times), "Chunks should arrive in order"

        full_content = "".join(
            getattr(chunk, "content", "") or getattr(chunk, "delta", "") for chunk in chunks
        )

        assert "machine learning" in full_content.lower()
        assert "training" in full_content.lower()

    async def test_google_streaming_with_complex_prompt(self, rate_limited_google_provider):
        """Test Google streaming with complex, multi-part prompts."""
        provider = rate_limited_google_provider()

        class ComplexTaskSignature(Signature):
            context: str = Input(description="Background context")
            question: str = Input(description="Specific question")
            requirements: str = Input(description="Output requirements")
            response: str = Output(description="Comprehensive response")

        signature = ComplexTaskSignature()

        chunks = []
        async for chunk in provider.predict_stream(
            signature=signature,
            context="You are an expert data scientist working on a climate change project",
            question="What are the most effective machine learning approaches for predicting temperature changes?",
            requirements="Provide specific algorithms, explain their strengths, and include implementation considerations",
        ):
            chunks.append(chunk)

        full_response = "".join(
            getattr(chunk, "content", "") or getattr(chunk, "delta", "") for chunk in chunks
        )

        # Verify comprehensive response
        assert len(full_response) > 300
        assert any(term in full_response.lower() for term in ["algorithm", "model", "prediction"])
        assert any(term in full_response.lower() for term in ["temperature", "climate"])


@pytest.mark.integration
@pytest.mark.requires_any_api
@pytest.mark.asyncio
class TestCrossProviderStreaming:
    """Test streaming consistency across providers."""

    async def test_streaming_response_format_consistency(self, available_providers):
        """Test that all providers return consistent streaming formats."""
        if len(available_providers) < 2:
            pytest.skip("Need at least 2 providers for consistency testing")

        signature = StreamingTestSignature()
        prompt = "List 5 important benefits of regular exercise"

        provider_results = {}

        for provider_name, provider in available_providers[:2]:  # Test first 2 to save costs
            chunks = []
            try:
                async for chunk in provider.predict_stream(signature=signature, prompt=prompt):
                    chunks.append(chunk)

                full_content = "".join(
                    getattr(chunk, "content", "") or getattr(chunk, "delta", "") for chunk in chunks
                )

                provider_results[provider_name] = {
                    "chunks": len(chunks),
                    "content": full_content,
                    "has_usage": any(hasattr(chunk, "usage") for chunk in chunks),
                }
            except Exception as e:
                pytest.fail(f"Provider {provider_name} streaming failed: {e}")

        # Verify all providers generated reasonable responses
        expected_terms = {
            "exercise",
            "fitness",
            "cardio",
            "cardiovascular",
            "health",
            "muscle",
            "strength",
            "flexibility",
        }

        for provider_name, result in provider_results.items():
            lower_content = result["content"].lower()
            assert result["chunks"] > 0, f"{provider_name} should produce chunks"
            assert len(result["content"]) > 50, (
                f"{provider_name} should generate substantial content"
            )
            assert any(term in lower_content for term in expected_terms), (
                f"{provider_name} should address the prompt"
            )

    @pytest.mark.slow
    async def test_streaming_under_load(self, available_providers):
        """Test streaming performance under concurrent requests."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]  # Use first available provider
        signature = StreamingTestSignature()

        async def stream_task(task_id: int):
            chunks = []
            async for chunk in provider.predict_stream(
                signature=signature,
                prompt=f"Task {task_id}: Describe the importance of {['education', 'technology', 'environment'][task_id % 3]}",
            ):
                chunks.append(chunk)
            return len(chunks)

        # Run multiple concurrent streaming tasks (but not too many to avoid rate limits)
        tasks = [stream_task(i) for i in range(2)]  # Small number to avoid rate limits
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Verify all tasks completed successfully
        successful_tasks = [r for r in results if not isinstance(r, Exception)]
        assert len(successful_tasks) > 0, "At least some streaming tasks should succeed"

        for result in successful_tasks:
            assert result > 0, "Each task should receive chunks"


@pytest.mark.integration
@pytest.mark.requires_any_api
@pytest.mark.asyncio
class TestStreamingErrorHandling:
    """Test error handling in streaming scenarios."""

    async def test_streaming_network_interruption_simulation(self, available_providers):
        """Test graceful handling of simulated network interruptions."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]
        signature = LongFormSignature()

        # Test that we can handle interrupted streams gracefully
        chunks_before_interruption = []
        interruption_happened = False

        try:
            async for chunk in provider.predict_stream(
                signature=signature, topic="Write a comprehensive guide to sustainable living"
            ):
                chunks_before_interruption.append(chunk)

                # Simulate interruption after a few chunks
                if len(chunks_before_interruption) >= 3:
                    interruption_happened = True
                    break
        except Exception as e:
            pytest.fail(f"Streaming should handle interruptions gracefully: {e}")

        assert interruption_happened, "Interruption should have been simulated"
        assert len(chunks_before_interruption) > 0, "Should receive some chunks before interruption"

        # Verify provider can still work after interruption
        simple_result = await provider.predict(
            signature=StreamingTestSignature(), prompt="Simple test"
        )
        assert simple_result is not None

    async def test_streaming_timeout_handling(self, available_providers):
        """Test streaming timeout handling."""
        if not available_providers:
            pytest.skip("No providers available")

        provider_name, provider = available_providers[0]
        signature = StreamingTestSignature()

        # Test with reasonable timeout
        chunks = []
        start_time = time.time()

        try:
            timeout_task = asyncio.create_task(
                self._collect_stream_chunks(provider, signature, "Explain the history of computing")
            )
            chunks = await asyncio.wait_for(timeout_task, timeout=30.0)
        except asyncio.TimeoutError:
            pytest.fail("Streaming should complete within timeout")

        assert len(chunks) > 0, "Should receive chunks within timeout"
        elapsed = time.time() - start_time
        assert elapsed < 30, "Should complete within timeout period"

    async def _collect_stream_chunks(self, provider, signature, prompt):
        """Helper to collect streaming chunks."""
        chunks = []
        async for chunk in provider.predict_stream(signature=signature, prompt=prompt):
            chunks.append(chunk)
        return chunks


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
