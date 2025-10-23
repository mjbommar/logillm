"""Test BaseProvider abstract class and core functionality."""

import pytest
from typing import Any, Optional
from unittest.mock import Mock, AsyncMock, patch
from pathlib import Path
import json
import tempfile

from logillm.providers.base import (
    BaseProvider,
    ProviderConfig,
    ProviderCapabilities,
    ProviderType,
)
from logillm.exceptions import ProviderError


class TestProviderConfig:
    """Test ProviderConfig model."""

    def test_config_creation(self):
        """Test creating provider configuration."""
        config = ProviderConfig(
            model="openai:gpt-4o-mini",
            api_key="test-key",
            base_url="https://api.example.com",
            model_settings={"temperature": 0.7}
        )
        assert config.model == "openai:gpt-4o-mini"
        assert config.api_key == "test-key"
        assert config.base_url == "https://api.example.com"
        assert config.model_settings["temperature"] == 0.7

    def test_config_defaults(self):
        """Test config with defaults."""
        config = ProviderConfig(model="anthropic:claude-3-haiku")
        assert config.api_key is None
        assert config.base_url is None
        assert config.model_settings == {}

    def test_config_save_with_sensitive_data(self):
        """Test saving config with sensitive data exclusion."""
        config = ProviderConfig(
            model="openai:gpt-4",
            api_key="sk-secret-key",
            model_settings={"temperature": 0.5}
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"

            # Save without excluding sensitive
            config.save(config_path, exclude_sensitive=False)
            saved_data = json.loads(config_path.read_text())
            assert saved_data["api_key"] == "sk-secret-key"

            # Save with excluding sensitive
            config.save(config_path, exclude_sensitive=True)
            saved_data = json.loads(config_path.read_text())
            assert "api_key" not in saved_data

    def test_config_load(self):
        """Test loading config from file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_data = {
                "model": "anthropic:claude-3",
                "base_url": "https://api.anthropic.com",
                "model_settings": {"max_tokens": 1000}
            }
            config_path.write_text(json.dumps(config_data))

            loaded_config = ProviderConfig.load(config_path)
            assert loaded_config.model == "anthropic:claude-3"
            assert loaded_config.base_url == "https://api.anthropic.com"
            assert loaded_config.model_settings["max_tokens"] == 1000

    def test_config_validation(self):
        """Test config validation."""
        # Model is required
        with pytest.raises(ValueError, match="model"):
            ProviderConfig()

        # Model settings must be dict
        with pytest.raises(ValueError):
            ProviderConfig(model="test", model_settings="not a dict")


class TestProviderCapabilities:
    """Test ProviderCapabilities model."""

    def test_capabilities_creation(self):
        """Test creating provider capabilities."""
        caps = ProviderCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_audio=False,
            supports_json_mode=True,
            supports_native_structured=True,
            max_context_tokens=128000,
            max_output_tokens=4096
        )
        assert caps.supports_tools is True
        assert caps.supports_vision is True
        assert caps.supports_audio is False
        assert caps.max_context_tokens == 128000

    def test_capabilities_defaults(self):
        """Test capabilities with defaults."""
        caps = ProviderCapabilities()
        assert caps.supports_tools is False
        assert caps.supports_streaming is True
        assert caps.supports_vision is False
        assert caps.max_context_tokens is None


class ConcreteProvider(BaseProvider):
    """Concrete implementation for testing."""

    def _setup_pydantic_ai_model(self) -> None:
        """Setup pydantic-ai model."""
        self._setup_called = True
        self._model = Mock()

    def _get_provider_type(self) -> ProviderType:
        """Get provider type."""
        return ProviderType.OPENAI


class TestBaseProvider:
    """Test BaseProvider abstract class."""

    def test_provider_initialization(self):
        """Test provider initialization."""
        provider = ConcreteProvider(
            model="openai:gpt-4",
            api_key="test-key",
            base_url="https://api.openai.com",
            temperature=0.7,
            max_tokens=1000
        )
        assert provider.model == "openai:gpt-4"
        assert provider.api_key == "test-key"
        assert provider.base_url == "https://api.openai.com"
        assert provider.model_settings["temperature"] == 0.7
        assert provider.model_settings["max_tokens"] == 1000
        assert provider._setup_called is True

    def test_provider_get_config(self):
        """Test getting provider config."""
        provider = ConcreteProvider(
            model="openai:gpt-4",
            api_key="test-key"
        )
        config = provider.get_config()
        assert isinstance(config, ProviderConfig)
        assert config.model == "openai:gpt-4"
        assert config.api_key == "test-key"

    def test_provider_capabilities(self):
        """Test provider capabilities."""
        provider = ConcreteProvider(model="test:model")
        caps = provider.get_capabilities()
        assert isinstance(caps, ProviderCapabilities)

    @pytest.mark.asyncio
    async def test_provider_predict(self):
        """Test provider predict method."""
        provider = ConcreteProvider(model="test:model")

        # Mock the agent and prediction
        mock_agent = AsyncMock()
        mock_result = Mock()
        mock_result.data = {"output": "test response"}
        mock_agent.run.return_value = mock_result

        with patch.object(provider, '_get_or_create_agent', return_value=mock_agent):
            with patch.object(provider, '_convert_to_prediction') as mock_convert:
                mock_convert.return_value = {"result": "converted"}

                # Mock signature
                signature = Mock()
                inputs = {"input": "test"}

                result = await provider.predict(signature, inputs)
                assert result == {"result": "converted"}
                mock_agent.run.assert_called_once()

    @pytest.mark.asyncio
    async def test_provider_stream(self):
        """Test provider stream method."""
        provider = ConcreteProvider(model="test:model")

        # Mock the agent and streaming
        mock_agent = AsyncMock()

        # Create an async generator
        async def mock_stream_generator(*args, **kwargs):
            yield "chunk1"
            yield "chunk2"
            yield "chunk3"

        # Set the mock to return the generator function (not calling it)
        mock_agent.run_stream = mock_stream_generator

        with patch.object(provider, '_get_or_create_agent', return_value=mock_agent):
            signature = Mock()
            inputs = {"input": "test"}

            chunks = []
            async for chunk in provider.stream(signature, inputs):
                chunks.append(chunk)

            assert chunks == ["chunk1", "chunk2", "chunk3"]

    def test_provider_validate_model_string(self):
        """Test model string validation."""
        provider = ConcreteProvider(model="openai:gpt-4")
        assert provider.validate_model_string("openai:gpt-4") is True
        assert provider.validate_model_string("invalid") is False
        assert provider.validate_model_string("") is False

    @pytest.mark.asyncio
    async def test_provider_error_handling(self):
        """Test provider error handling."""
        provider = ConcreteProvider(model="test:model")

        # Mock agent that raises an error
        mock_agent = AsyncMock()
        mock_agent.run.side_effect = Exception("API error")

        with patch.object(provider, '_get_or_create_agent', return_value=mock_agent):
            signature = Mock()
            inputs = {"input": "test"}

            with pytest.raises(ProviderError, match="API error"):
                await provider.predict(signature, inputs)

    def test_provider_cache_management(self):
        """Test provider agent cache management."""
        provider = ConcreteProvider(model="test:model")
        assert len(provider._agents_cache) == 0

        # Mock signature
        sig1 = Mock()
        sig1.get_cache_key.return_value = "key1"
        sig2 = Mock()
        sig2.get_cache_key.return_value = "key2"

        # Get or create agents
        agent1 = provider._get_or_create_agent(sig1)
        assert len(provider._agents_cache) == 1

        # Same signature should return cached agent
        agent1_cached = provider._get_or_create_agent(sig1)
        assert agent1 is agent1_cached
        assert len(provider._agents_cache) == 1

        # Different signature creates new agent
        agent2 = provider._get_or_create_agent(sig2)
        assert agent1 is not agent2
        assert len(provider._agents_cache) == 2

    @pytest.mark.asyncio
    async def test_provider_context_manager(self):
        """Test provider as async context manager."""
        provider = ConcreteProvider(model="test:model")

        # Mock cleanup methods
        provider._cleanup = AsyncMock()

        async with provider:
            assert provider._setup_called is True

        provider._cleanup.assert_called_once()

    def test_provider_from_config(self):
        """Test creating provider from config."""
        config = ProviderConfig(
            model="openai:gpt-4",
            api_key="test-key",
            model_settings={"temperature": 0.5}
        )

        provider = ConcreteProvider.from_config(config)
        assert provider.model == "openai:gpt-4"
        assert provider.api_key == "test-key"
        assert provider.model_settings["temperature"] == 0.5

    @pytest.mark.asyncio
    async def test_provider_batch_predict(self):
        """Test batch prediction."""
        provider = ConcreteProvider(model="test:model")

        # Mock batch processing
        async def mock_predict(sig, inputs):
            return {"output": f"response_{inputs['id']}"}

        with patch.object(provider, 'predict', side_effect=mock_predict):
            signature = Mock()
            batch_inputs = [
                {"id": 1, "text": "input1"},
                {"id": 2, "text": "input2"},
                {"id": 3, "text": "input3"}
            ]

            results = await provider.batch_predict(signature, batch_inputs)
            assert len(results) == 3
            assert results[0]["output"] == "response_1"
            assert results[1]["output"] == "response_2"
            assert results[2]["output"] == "response_3"

    def test_provider_model_settings_update(self):
        """Test updating model settings."""
        provider = ConcreteProvider(
            model="test:model",
            temperature=0.5
        )
        assert provider.model_settings["temperature"] == 0.5

        provider.update_settings(temperature=0.7, max_tokens=1000)
        assert provider.model_settings["temperature"] == 0.7
        assert provider.model_settings["max_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_provider_health_check(self):
        """Test provider health check."""
        provider = ConcreteProvider(model="test:model")

        # Mock health check
        provider._model = AsyncMock()
        provider._model.health_check = AsyncMock(return_value=True)

        is_healthy = await provider.health_check()
        assert is_healthy is True
        provider._model.health_check.assert_called_once()

    def test_provider_get_model_info(self):
        """Test getting model information."""
        provider = ConcreteProvider(model="openai:gpt-4")
        info = provider.get_model_info()
        assert info["model"] == "openai:gpt-4"
        assert info["provider_type"] == ProviderType.OPENAI
        assert "capabilities" in info
        assert "settings" in info

    @pytest.mark.asyncio
    async def test_provider_retry_on_failure(self):
        """Test retry mechanism on failure."""
        provider = ConcreteProvider(model="test:model")
        provider.model_settings["retry_count"] = 3

        # Mock agent that fails twice then succeeds
        call_count = 0
        async def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("Temporary failure")
            return Mock(data={"output": "success"})

        mock_agent = AsyncMock()
        mock_agent.run = mock_run

        with patch.object(provider, '_get_or_create_agent', return_value=mock_agent):
            with patch.object(provider, '_convert_to_prediction', return_value={"result": "ok"}):
                signature = Mock()
                inputs = {"input": "test"}

                result = await provider.predict(signature, inputs)
                assert result == {"result": "ok"}
                assert call_count == 3

    @pytest.mark.asyncio
    async def test_provider_timeout(self):
        """Test provider timeout handling."""
        provider = ConcreteProvider(model="test:model")
        provider.model_settings["timeout"] = 0.1  # 100ms timeout

        # Mock agent that takes too long
        async def slow_run(*args, **kwargs):
            import asyncio
            await asyncio.sleep(1)  # Sleep for 1 second
            return Mock()

        mock_agent = AsyncMock()
        mock_agent.run = slow_run

        with patch.object(provider, '_get_or_create_agent', return_value=mock_agent):
            signature = Mock()
            inputs = {"input": "test"}

            with pytest.raises(ProviderError, match="timeout"):
                await provider.predict(signature, inputs)