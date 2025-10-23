"""
LogiLLM v3 OpenAI Provider

OpenAI provider implementation using pydantic-ai for GPT models including
the latest GPT-5 series released in September 2025.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.models import Model as PydanticAIModel

from ..config.providers import OpenAIConfig
from ..core.types import AdapterFormat, ProviderType, StructuredOutputMode
from ..logging import get_logger
from .base import BaseProvider
from .registry import get_model, registry

logger = get_logger(__name__)


class OpenAIProvider(BaseProvider):
    """
    OpenAI provider using pydantic-ai OpenAI models.

    Supports all OpenAI models including:
    - GPT-5, GPT-5-mini, GPT-5-nano (September 2025)
    - GPT-4o, GPT-4o-mini (legacy)
    - GPT-4, GPT-3.5-turbo (legacy)
    """

    def __init__(
        self,
        config: OpenAIConfig,
        model: str | None = None,
        default_adapter_format: AdapterFormat = AdapterFormat.JSON,
        default_output_mode: StructuredOutputMode = StructuredOutputMode.NATIVE,
        **kwargs: Any,
    ) -> None:
        """
        Initialize OpenAI provider.

        Args:
            config: OpenAI configuration
            model: Model name override
            default_adapter_format: Default adapter format
            default_output_mode: Default structured output mode (NATIVE for OpenAI)
            **kwargs: Additional pydantic-ai model parameters
        """
        super().__init__(
            config,
            model,
            default_adapter_format=default_adapter_format,
            default_output_mode=default_output_mode,
            **kwargs,
        )
        self._model_kwargs = kwargs

    def _init_provider_model(self, **kwargs: Any) -> None:
        """Initialize OpenAI-specific model configuration."""
        # Extract API key
        api_key = None
        if self.config.api_key:
            api_key = self.config.api_key.get_secret_value()

        # Base model configuration
        self._model_config = {
            "api_key": api_key,
            "base_url": self.config.base_url,
            "timeout": self.config.timeout,
        }

        # Add OpenAI-specific parameters
        if self.config.organization:
            self._model_config["organization"] = self.config.organization

        if self.config.project:
            self._model_config["project"] = self.config.project

        # Azure OpenAI support
        if self.config.use_azure:
            if self.config.azure_endpoint:
                self._model_config["azure_endpoint"] = self.config.azure_endpoint
            self._model_config["api_version"] = self.config.azure_api_version
            # For Azure, we don't need base_url in the same way
            if "base_url" in self._model_config:
                del self._model_config["base_url"]

        # Add any additional kwargs
        self._model_config.update(kwargs)

        logger.info(
            "OpenAI model configuration initialized",
            model=self.model,
            base_url=self._model_config.get("base_url", self._model_config.get("azure_endpoint")),
            use_azure=self.config.use_azure,
            organization=self.config.organization is not None,
            project=self.config.project is not None,
        )

    def _get_model(self, model_name: str | None = None) -> PydanticAIModel:
        """
        Get pydantic-ai model instance for OpenAI.

        Args:
            model_name: Model name override

        Returns:
            Configured PydanticAIModel instance
        """
        target_model = model_name or self.model

        if target_model not in self._models:
            # Create provider-specific client and model
            try:
                from pydantic_ai.models.openai import OpenAIChatModel

                if self.config.use_azure:
                    # Create Azure OpenAI client
                    from openai import AsyncAzureOpenAI

                    # Validate required Azure parameters
                    if not self.config.azure_endpoint:
                        raise ValueError("azure_endpoint is required for Azure OpenAI")

                    api_key = (
                        self.config.api_key.get_secret_value() if self.config.api_key else None
                    )
                    if not api_key:
                        raise ValueError("api_key is required for Azure OpenAI")

                    client = AsyncAzureOpenAI(
                        azure_endpoint=self.config.azure_endpoint,
                        api_version=self.config.azure_api_version,
                        api_key=api_key,
                    )
                    # Wrap client with pydantic-ai's OpenAI provider interface
                    from pydantic_ai.providers.openai import OpenAIProvider

                    provider = OpenAIProvider(openai_client=client)
                    # Azure uses deployment names directly for model identifier
                    pydantic_model = OpenAIChatModel(target_model, provider=provider)
                else:
                    # Create OpenAI client with our API key if provided
                    if self.config.api_key:
                        from openai import AsyncOpenAI
                        from pydantic_ai.providers.openai import OpenAIProvider

                        api_key = self.config.api_key.get_secret_value()
                        client = AsyncOpenAI(
                            api_key=api_key,
                            base_url=self.config.base_url
                            if self.config.base_url != "https://api.openai.com/v1"
                            else None,
                            organization=self.config.organization,
                            timeout=self.config.timeout,
                        )
                        provider = OpenAIProvider(openai_client=client)
                        pydantic_model = OpenAIChatModel(target_model, provider=provider)
                    else:
                        # Fall back to using environment variable
                        pydantic_model = OpenAIChatModel(target_model, provider="openai")

                self._models[target_model] = pydantic_model

                logger.debug(
                    "OpenAI model created",
                    model=target_model,
                    use_azure=self.config.use_azure,
                    model_type=type(pydantic_model).__name__,
                )

            except Exception as e:
                logger.error(f"Failed to create OpenAI model {target_model}: {e}")
                raise  # Re-raise error for proper handling

        return self._models[target_model]

    def _should_retry_exception(self, exception: Exception) -> bool:
        """OpenAI-specific retry logic."""
        # Call parent method first
        if super()._should_retry_exception(exception):
            return True

        # OpenAI-specific error patterns
        error_msg = str(exception).lower()
        openai_transient_patterns = [
            "engine is currently overloaded",
            "that model is currently overloaded",
            "openai servers are temporarily unavailable",
            "internal server error",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
        ]

        return any(pattern in error_msg for pattern in openai_transient_patterns)

    def _get_model_info(self) -> dict[str, Any] | None:
        """Get model information for usage calculation."""
        registry_entry = get_model(self.model)
        if registry_entry:
            return {
                "input_price_per_1m": registry_entry.pricing.input_price_per_1m,
                "output_price_per_1m": registry_entry.pricing.output_price_per_1m,
                "max_context_tokens": registry_entry.capabilities.max_context_tokens,
                "max_output_tokens": registry_entry.capabilities.max_output_tokens,
                "tier": registry_entry.tier.value,
                "capabilities": registry_entry.capabilities,
            }
        return None

    def get_available_models(self) -> list[str]:
        """Get list of available OpenAI models (registry-driven)."""
        if self.config.available_models:
            return self.config.available_models
        try:
            return [m.model_name for m in registry.get_models_by_provider(ProviderType.OPENAI)]
        except Exception:
            # Fallback to a minimal static list
            return [
                "gpt-5",
                "gpt-5-mini",
                "gpt-5-nano",
                "gpt-4o",
                "gpt-4o-mini",
                "gpt-4",
                "gpt-3.5-turbo",
            ]

    def supports_model(self, model_name: str) -> bool:
        """Check if model is supported."""
        # Prefer registry presence; fall back to static list
        try:
            return get_model(model_name) is not None
        except Exception:
            return model_name in self.get_available_models()

    def supports_structured_output(self) -> bool:
        """OpenAI supports native structured output via response_format."""
        registry_entry = get_model(self.model)
        if registry_entry:
            return registry_entry.capabilities.supports_json_mode
        # Default to True for OpenAI models
        return True

    def supports_function_calling(self) -> bool:
        """OpenAI supports function calling."""
        registry_entry = get_model(self.model)
        if registry_entry:
            return registry_entry.capabilities.supports_function_calling
        # Default to True for OpenAI models
        return True

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model_name: str | None = None,
        use_batch: bool = False,
    ) -> dict[str, float]:
        """
        Estimate cost for given token usage.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            model_name: Model name (defaults to current model)
            use_batch: Whether to use batch pricing

        Returns:
            Cost breakdown dictionary
        """
        target_model = model_name or self.model
        registry_entry = get_model(target_model)

        if not registry_entry:
            return {
                "input_cost": 0.0,
                "output_cost": 0.0,
                "total_cost": 0.0,
                "currency": "USD",
                "model": target_model,
                "error": "Model not found in registry",
            }

        pricing = registry_entry.pricing

        # Warn when pricing appears missing
        if pricing.input_price_per_1m == 0 and pricing.output_price_per_1m == 0:
            logger.warning(
                "Pricing missing for model; cost will be reported as $0",
                model=target_model,
                provider="openai",
            )

        input_cost = pricing.get_input_cost(input_tokens, batch=use_batch)
        output_cost = pricing.get_output_cost(output_tokens, batch=use_batch)
        total_cost = input_cost + output_cost

        return {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": total_cost,
            "currency": pricing.currency,
            "model": target_model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "batch_discount": use_batch,
        }

    def get_model_capabilities(self, model_name: str | None = None) -> dict[str, Any]:
        """Get model capabilities."""
        target_model = model_name or self.model
        registry_entry = get_model(target_model)

        if registry_entry:
            capabilities = registry_entry.capabilities
            return {
                "supports_tools": capabilities.supports_tools,
                "supports_streaming": capabilities.supports_streaming,
                "supports_vision": capabilities.supports_vision,
                "supports_json_mode": capabilities.supports_json_mode,
                "supports_function_calling": capabilities.supports_function_calling,
                "max_context_tokens": capabilities.max_context_tokens,
                "max_output_tokens": capabilities.max_output_tokens,
                "supported_image_formats": capabilities.supported_image_formats,
                "supported_audio_formats": capabilities.supported_audio_formats,
                "supported_video_formats": capabilities.supported_video_formats,
                "tier": registry_entry.tier.value,
            }

        return {"error": f"Model {target_model} not found in registry"}

    def switch_model(self, model_name: str) -> None:
        """
        Switch to a different model.

        Args:
            model_name: Name of the model to switch to

        Raises:
            ValueError: If model is not supported
        """
        if not self.supports_model(model_name):
            available = ", ".join(self.get_available_models())
            raise ValueError(
                f"Model '{model_name}' is not supported. Available models: {available}"
            )

        old_model = self.model
        self.model = model_name

        logger.info("Model switched", old_model=old_model, new_model=model_name, provider="openai")

    def create_chat_completion(
        self, messages: list[dict[str, Any]], model: str | None = None, **kwargs: Any
    ) -> Any:
        """
        Create a chat completion directly (bypass signature system).

        Args:
            messages: Chat messages
            model: Model override
            **kwargs: Additional parameters

        Returns:
            Raw OpenAI response
        """
        target_model = model or self.model
        self._get_model(target_model)

        # This is a lower-level interface that bypasses the LogiLLM signature system
        # and directly uses the pydantic-ai model
        logger.warning(
            "Using direct chat completion bypasses LogiLLM signature system",
            model=target_model,
            message_count=len(messages),
        )

        # For direct API access, you would need to implement this using
        # the underlying OpenAI client from pydantic-ai
        raise NotImplementedError(
            "Direct chat completion not implemented. Use predict() with signatures instead."
        )


def create_openai_provider(
    api_key: str,
    model: str = "gpt-5-mini",
    organization: str | None = None,
    project: str | None = None,
    base_url: str | None = None,
    use_azure: bool = False,
    azure_endpoint: str | None = None,
    azure_api_version: str = "2024-02-15-preview",
    **kwargs: Any,
) -> OpenAIProvider:
    """
    Create an OpenAI provider with convenient configuration.

    Args:
        api_key: OpenAI API key
        model: Model name to use
        organization: OpenAI organization ID
        project: OpenAI project ID
        base_url: Custom base URL
        use_azure: Whether to use Azure OpenAI
        azure_endpoint: Azure OpenAI endpoint
        azure_api_version: Azure API version
        **kwargs: Additional configuration parameters

    Returns:
        Configured OpenAI provider
    """
    from pydantic import SecretStr

    # Validate Azure configuration
    if use_azure and not azure_endpoint:
        raise ValueError("azure_endpoint is required when use_azure=True")

    # Validate endpoint format for Azure
    if azure_endpoint and not azure_endpoint.startswith("https://"):
        raise ValueError("azure_endpoint must start with 'https://'")

    if azure_endpoint and not azure_endpoint.endswith(".openai.azure.com"):
        logger.warning(
            "Azure endpoint may be incorrect - should typically end with '.openai.azure.com'",
            endpoint=azure_endpoint,
        )

    config = OpenAIConfig(
        api_key=SecretStr(api_key),
        default_model=model,
        organization=organization,
        project=project,
        base_url=base_url or "https://api.openai.com/v1",
        use_azure=use_azure,
        azure_endpoint=azure_endpoint,
        azure_api_version=azure_api_version,
        **kwargs,
    )

    return OpenAIProvider(config=config, model=model)


__all__ = ["OpenAIProvider", "create_openai_provider"]
