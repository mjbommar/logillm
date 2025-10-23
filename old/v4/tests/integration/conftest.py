"""
Integration Test Configuration and Fixtures

Provides shared fixtures and configuration for integration tests that use real APIs.
"""

import asyncio
import os
from typing import Any, Dict
from unittest.mock import patch

import pytest

from logillm.core.signatures.base import Signature
from logillm.providers import create_anthropic, create_google, create_openai
from logillm.providers.credentials import load_dotenv_if_missing

# Ensure .env credentials are loaded into the environment for skip markers and fixtures
try:
    load_dotenv_if_missing()
except Exception:
    pass

# API Key availability
OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
ANTHROPIC_AVAILABLE = bool(os.getenv("ANTHROPIC_API_KEY"))
GOOGLE_AVAILABLE = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
AZURE_AVAILABLE = bool(os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY"))

# Test models for cost control
CHEAP_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",  # Using Claude Sonnet 4 as requested
    "google": "gemini-2.5-flash",
}


def pytest_configure(config):
    """Configure pytest for integration tests."""
    # Add custom markers
    config.addinivalue_line("markers", "requires_openai: test requires OpenAI API key")
    config.addinivalue_line("markers", "requires_anthropic: test requires Anthropic API key")
    config.addinivalue_line("markers", "requires_google: test requires Google API key")
    config.addinivalue_line("markers", "requires_azure: test requires Azure OpenAI credentials")
    config.addinivalue_line("markers", "requires_any_api: test requires at least one API key")
    config.addinivalue_line("markers", "expensive: test that may incur higher API costs")


def pytest_runtest_setup(item):
    """Skip tests based on API key availability."""
    markers = [mark.name for mark in item.iter_markers()]

    if "requires_openai" in markers and not OPENAI_AVAILABLE:
        pytest.skip("OpenAI API key not available")
    if "requires_anthropic" in markers and not ANTHROPIC_AVAILABLE:
        pytest.skip("Anthropic API key not available")
    if "requires_google" in markers and not GOOGLE_AVAILABLE:
        pytest.skip("Google API key not available")
    if "requires_azure" in markers and not AZURE_AVAILABLE:
        pytest.skip("Azure OpenAI credentials not available")
    if "requires_any_api" in markers and not any(
        [OPENAI_AVAILABLE, ANTHROPIC_AVAILABLE, GOOGLE_AVAILABLE]
    ):
        pytest.skip("No API keys available")


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def api_rate_limiter():
    """Rate limiter to prevent hitting API limits during tests."""
    import time
    from collections import defaultdict

    last_request = defaultdict(float)
    min_interval = 1.0  # Minimum seconds between requests per provider

    def rate_limit(provider_name: str):
        now = time.time()
        if now - last_request[provider_name] < min_interval:
            time.sleep(min_interval - (now - last_request[provider_name]))
        last_request[provider_name] = time.time()

    return rate_limit


@pytest.fixture
def rate_limited_openai_provider(api_rate_limiter):
    """OpenAI provider with rate limiting."""
    if not OPENAI_AVAILABLE:
        pytest.skip("OpenAI API key not available")

    def _create_provider(*args, **kwargs):
        api_rate_limiter("openai")
        return create_openai(
            model=CHEAP_MODELS["openai"], api_key=os.getenv("OPENAI_API_KEY"), *args, **kwargs
        )

    return _create_provider


@pytest.fixture
def rate_limited_anthropic_provider(api_rate_limiter):
    """Anthropic provider with rate limiting."""
    if not ANTHROPIC_AVAILABLE:
        pytest.skip("Anthropic API key not available")

    def _create_provider(*args, **kwargs):
        api_rate_limiter("anthropic")
        return create_anthropic(
            model=CHEAP_MODELS["anthropic"], api_key=os.getenv("ANTHROPIC_API_KEY"), *args, **kwargs
        )

    return _create_provider


@pytest.fixture
def rate_limited_google_provider(api_rate_limiter):
    """Google provider with rate limiting."""
    if not GOOGLE_AVAILABLE:
        pytest.skip("Google API key not available")

    def _create_provider(*args, **kwargs):
        api_rate_limiter("google")
        return create_google(
            model=CHEAP_MODELS["google"],
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            *args,
            **kwargs,
        )

    return _create_provider


@pytest.fixture
def available_providers(
    rate_limited_openai_provider, rate_limited_anthropic_provider, rate_limited_google_provider
):
    """List of all available providers for multi-provider tests."""
    providers = []

    if OPENAI_AVAILABLE:
        try:
            providers.append(("openai", rate_limited_openai_provider()))
        except Exception:
            pass

    if ANTHROPIC_AVAILABLE:
        try:
            providers.append(("anthropic", rate_limited_anthropic_provider()))
        except Exception:
            pass

    if GOOGLE_AVAILABLE:
        try:
            providers.append(("google", rate_limited_google_provider()))
        except Exception:
            pass

    if not providers:
        pytest.skip("No API providers available")

    return providers


@pytest.fixture
def cost_tracker():
    """Track estimated costs during testing."""
    costs = {}

    def track_cost(provider_name: str, usage: Any, model: str):
        """Track cost for a provider request."""
        if provider_name not in costs:
            costs[provider_name] = {"requests": 0, "tokens": 0, "estimated_cost": 0.0}

        costs[provider_name]["requests"] += 1
        if hasattr(usage, "total_tokens"):
            costs[provider_name]["tokens"] += usage.total_tokens
            # Rough cost estimation (adjust based on actual pricing)
            if model == "gpt-4o-mini":
                costs[provider_name]["estimated_cost"] += (
                    usage.total_tokens * 0.0001
                )  # Example rate
            elif model == "claude-sonnet-4-20250514":
                costs[provider_name]["estimated_cost"] += (
                    usage.total_tokens * 0.00012
                )  # Example rate for Sonnet
            elif model == "gemini-1.5-flash":
                costs[provider_name]["estimated_cost"] += (
                    usage.total_tokens * 0.00005
                )  # Example rate

    yield track_cost

    # Report costs at end of session
    if costs:
        print("\n=== API Cost Summary ===")
        total_cost = 0
        for provider, data in costs.items():
            print(
                f"{provider}: {data['requests']} requests, {data['tokens']} tokens, ~${data['estimated_cost']:.4f}"
            )
            total_cost += data["estimated_cost"]
        print(f"Total estimated cost: ~${total_cost:.4f}")


@pytest.fixture
def mock_expensive_model():
    """Mock expensive model calls to prevent accidental costs."""
    expensive_models = [
        "gpt-4",
        "gpt-4-turbo",
        "claude-3-opus",
        "claude-3.5-sonnet",
        "gemini-1.5-pro",
        "gemini-1.0-pro",
    ]

    def mock_create_provider(provider_func):
        def wrapper(*args, **kwargs):
            model = kwargs.get("model", args[0] if args else None)
            if model in expensive_models:
                raise ValueError(
                    f"Expensive model {model} blocked in tests. Use cheaper alternatives."
                )
            return provider_func(*args, **kwargs)

        return wrapper

    with (
        patch("logillm.providers.create_openai", mock_create_provider(create_openai)),
        patch("logillm.providers.create_anthropic", mock_create_provider(create_anthropic)),
        patch("logillm.providers.create_google", mock_create_provider(create_google)),
    ):
        yield


@pytest.fixture
def test_timeout():
    """Timeout for individual test operations."""
    return 30  # seconds


@pytest.fixture
def integration_test_data():
    """Common test data for integration tests."""
    return {
        "simple_tasks": [
            "What is 2 + 2?",
            "Name a color.",
            "Say hello in French.",
        ],
        "analysis_texts": [
            "I love this product! It's amazing and works perfectly.",
            "This is terrible. I want my money back immediately.",
            "The product is okay, nothing special but does what it says.",
        ],
        "extraction_data": [
            "Contact John Doe at john@example.com or call (555) 123-4567",
            "Meeting scheduled for 2024-01-15 at 3:00 PM in Conference Room A",
            "Product: Laptop, Price: $899, Stock: 15 units available",
        ],
        "complex_tasks": [
            "Write a Python function that calculates fibonacci numbers",
            "Explain the concept of machine learning to a 10-year-old",
            "Compare and contrast democracy and autocracy in 3 sentences",
        ],
    }


@pytest.fixture
def signature_examples():
    """Common signature examples for testing."""
    from pydantic import Field

    class BasicCompletion(Signature):
        task: str = Field(description="Task to complete")
        result: str = Field(description="Task result")

    class SentimentAnalysis(Signature):
        text: str = Field(description="Text to analyze")
        sentiment: str = Field(description="positive, negative, or neutral")
        confidence: float = Field(description="Confidence score 0-1")

    class DataExtraction(Signature):
        source: str = Field(description="Source text")
        extracted_info: Dict[str, Any] = Field(description="Extracted information")

    return {"basic": BasicCompletion, "sentiment": SentimentAnalysis, "extraction": DataExtraction}


@pytest.fixture(autouse=True)
def no_deprecation_warnings():
    """Ensure no deprecation warnings in integration tests."""
    import warnings

    # Convert deprecation warnings to errors in tests
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", PendingDeprecationWarning)
        yield


@pytest.fixture
def integration_logger():
    """Logger for integration test debugging."""
    import logging

    logger = logging.getLogger("integration_tests")
    logger.setLevel(logging.DEBUG)

    # Add console handler if not already present
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
