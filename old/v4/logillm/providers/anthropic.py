"""
LogiLLM v3 Anthropic Provider

Anthropic provider implementation using pydantic-ai for Claude models including
the latest Claude 4.1 series released in September 2025.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai.models import Model as PydanticAIModel
from pydantic_ai.models import infer_model

from ..config.providers import AnthropicConfig
from ..core.types import ProviderType
from ..exceptions.provider import ModelHTTPError
from ..logging import get_logger
from .base import BaseProvider
from .registry import get_model, registry

logger = get_logger(__name__)


class AnthropicProvider(BaseProvider):
    """
    Anthropic provider using pydantic-ai Anthropic models.

    Supports all Claude models including:
    - Claude Opus 4.1, Sonnet 4, Haiku 3.5 (September 2025)
    - Claude 3.5 Sonnet, Claude 3 Opus/Sonnet/Haiku (legacy)
    """

    def __init__(self, config: AnthropicConfig, model: str | None = None, **kwargs: Any) -> None:
        """
        Initialize Anthropic provider.

        Args:
            config: Anthropic configuration
            model: Model name override
            **kwargs: Additional pydantic-ai model parameters
        """
        super().__init__(config, model, **kwargs)
        self._model_kwargs = kwargs

    def _init_provider_model(self, **kwargs: Any) -> None:
        """Initialize Anthropic-specific model configuration."""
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

        # Add Anthropic-specific parameters
        if hasattr(self.config, "anthropic_version"):
            self._model_config["anthropic_version"] = self.config.anthropic_version

        # Add any additional kwargs
        self._model_config.update(kwargs)

        logger.info(
            "Anthropic model configuration initialized",
            model=self.model,
            base_url=self._model_config.get("base_url"),
            anthropic_version=self._model_config.get("anthropic_version"),
        )

    def _get_model(self, model_name: str | None = None) -> PydanticAIModel:
        """
        Get pydantic-ai Anthropic model instance.

        Args:
            model_name: Model name override

        Returns:
            Configured PydanticAIModel instance
        """
        target_model = model_name or self.model

        if target_model not in self._models:
            # Create model using pydantic-ai's AnthropicModel with our API key
            try:
                from pydantic_ai.models.anthropic import AnthropicModel

                # If we have an API key, use it; otherwise let pydantic-ai use env var
                if self.config.api_key:
                    from anthropic import AsyncAnthropic
                    from pydantic_ai.providers.anthropic import AnthropicProvider

                    api_key = self.config.api_key.get_secret_value()
                    client = AsyncAnthropic(
                        api_key=api_key,
                        base_url=self.config.base_url
                        if self.config.base_url != "https://api.anthropic.com"
                        else None,
                        timeout=self.config.timeout,
                    )
                    provider = AnthropicProvider(anthropic_client=client)
                    pydantic_model = AnthropicModel(target_model, provider=provider)
                else:
                    # Use default provider that looks for ANTHROPIC_API_KEY env var
                    pydantic_model = AnthropicModel(target_model, provider="anthropic")

                self._models[target_model] = pydantic_model

                logger.debug(
                    "Anthropic model created",
                    model=target_model,
                    model_type=type(pydantic_model).__name__,
                    using_config_key=bool(self.config.api_key),
                )
            except Exception as e:
                logger.error(f"Failed to create Anthropic model {target_model}: {e}")
                # Fallback: try using infer_model for testing/mocking
                try:
                    model_id = f"anthropic:{target_model}"
                    pydantic_model = infer_model(model_id)
                    self._models[target_model] = pydantic_model
                    logger.debug(f"Anthropic model created with fallback: {model_id}")
                except Exception as e2:
                    logger.error(f"Fallback model creation failed: {e2}")
                    raise e  # Re-raise original error

        return self._models[target_model]

    def _should_retry_exception(self, exception: Exception) -> bool:
        """Anthropic-specific retry logic."""
        # Call parent method first
        if super()._should_retry_exception(exception):
            return True

        # Anthropic-specific error patterns
        error_msg = str(exception).lower()
        anthropic_transient_patterns = [
            "claude is temporarily overloaded",
            "server is overloaded",
            "too many requests",
            "anthropic servers are currently experiencing high load",
            "model is temporarily unavailable",
            "capacity",
            "overload_error",
        ]

        # Check for specific Anthropic HTTP status codes
        if isinstance(exception, ModelHTTPError):
            anthropic_retryable_codes = [429, 500, 502, 503, 529]  # 529 is Anthropic overload
            if exception.status_code in anthropic_retryable_codes:
                return True

        return any(pattern in error_msg for pattern in anthropic_transient_patterns)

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
        """Get list of available Anthropic models (registry-driven)."""
        if self.config.available_models:
            return self.config.available_models
        try:
            return [m.model_name for m in registry.get_models_by_provider(ProviderType.ANTHROPIC)]
        except Exception:
            # Fallback to prior static list
            return [
                "claude-opus-4-1-20250805",
                "claude-opus-4-20250514",
                "claude-sonnet-4-20250514",
                "claude-3-7-sonnet-20250219",
                "claude-3-7-sonnet-latest",
                "claude-3-5-haiku-20241022",
                "claude-3-5-haiku-latest",
                "claude-3-haiku-20240307",
            ]

    def supports_model(self, model_name: str) -> bool:
        """Check if model is supported."""
        try:
            return get_model(model_name) is not None
        except Exception:
            return model_name in self.get_available_models()

    def supports_structured_output(self) -> bool:
        """Return whether native structured output is supported.

        We consult the model registry entry for the current model and use
        the `supports_json_mode` flag as a proxy for native structured output
        support. This mirrors how OpenAI and Google are handled.
        """
        try:
            from .registry import get_model as _get_model_entry

            entry = _get_model_entry(self.model)
            if entry is not None:
                return bool(entry.capabilities.supports_json_mode)
        except Exception:
            pass
        return False

    def supports_function_calling(self) -> bool:
        """Return whether function/tool calling is supported by the model."""
        try:
            from .registry import get_model as _get_model_entry

            entry = _get_model_entry(self.model)
            if entry is not None:
                return bool(entry.capabilities.supports_function_calling)
        except Exception:
            pass
        return False

    def estimate_cost(
        self, input_tokens: int, output_tokens: int, model_name: str | None = None
    ) -> dict[str, float]:
        """
        Estimate cost for given token usage.

        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            model_name: Model name (defaults to current model)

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

        if pricing.input_price_per_1m == 0 and pricing.output_price_per_1m == 0:
            logger.warning(
                "Pricing missing for model; cost will be reported as $0",
                model=target_model,
                provider="anthropic",
            )

        input_cost = pricing.get_input_cost(input_tokens)
        output_cost = pricing.get_output_cost(output_tokens)
        total_cost = input_cost + output_cost

        return {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": total_cost,
            "currency": pricing.currency,
            "model": target_model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    def get_model_capabilities(self, model_name: str | None = None) -> dict[str, Any]:
        """Get model capabilities."""
        target_model = model_name or self.model
        registry_entry = get_model(target_model)

        if registry_entry:
            capabilities = registry_entry.capabilities

            # Add Claude-specific capability analysis
            model_family = "unknown"
            if "opus" in target_model.lower():
                model_family = "opus"  # Most capable
            elif "sonnet" in target_model.lower():
                model_family = "sonnet"  # Balanced
            elif "haiku" in target_model.lower():
                model_family = "haiku"  # Fast

            return {
                "supports_tools": capabilities.supports_tools,
                "supports_streaming": capabilities.supports_streaming,
                "supports_vision": capabilities.supports_vision,
                "supports_json_mode": capabilities.supports_json_mode,
                "supports_function_calling": capabilities.supports_function_calling,
                "max_context_tokens": capabilities.max_context_tokens,
                "max_output_tokens": capabilities.max_output_tokens,
                "supported_image_formats": capabilities.supported_image_formats,
                "model_family": model_family,
                "tier": registry_entry.tier.value,
                "context_window_size": capabilities.max_context_tokens,
                # Claude-specific features
                "supports_pdf": "pdf" in (capabilities.supported_image_formats or []),
                "large_context": (capabilities.max_context_tokens or 0) >= 200_000,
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

        logger.info(
            "Model switched", old_model=old_model, new_model=model_name, provider="anthropic"
        )

    def get_model_family_info(self, model_name: str | None = None) -> dict[str, Any]:
        """
        Get Claude model family information.

        Args:
            model_name: Model name (defaults to current model)

        Returns:
            Model family information
        """
        target_model = model_name or self.model
        registry_entry = get_model(target_model)

        if not registry_entry:
            return {"error": f"Model {target_model} not found in registry"}

        model_lower = target_model.lower()

        if "opus" in model_lower:
            return {
                "family": "opus",
                "description": "Most capable Claude model with exceptional reasoning",
                "strengths": [
                    "Complex reasoning and analysis",
                    "Creative writing and ideation",
                    "Mathematical problem solving",
                    "Code generation and review",
                    "Research and synthesis",
                ],
                "use_cases": [
                    "Research and analysis",
                    "Complex coding tasks",
                    "Creative projects",
                    "Academic writing",
                    "Strategic planning",
                ],
                "tier": "ultra",
                "relative_speed": "slower",
                "relative_cost": "highest",
            }
        elif "sonnet" in model_lower:
            return {
                "family": "sonnet",
                "description": "Balanced Claude model with strong performance",
                "strengths": [
                    "General reasoning and analysis",
                    "Code generation and debugging",
                    "Writing and editing",
                    "Data analysis",
                    "Problem solving",
                ],
                "use_cases": [
                    "General purpose applications",
                    "Software development",
                    "Content creation",
                    "Data processing",
                    "Business analysis",
                ],
                "tier": "large",
                "relative_speed": "moderate",
                "relative_cost": "moderate",
            }
        elif "haiku" in model_lower:
            return {
                "family": "haiku",
                "description": "Fast, efficient Claude model for high-throughput",
                "strengths": [
                    "Quick responses",
                    "Text processing",
                    "Simple reasoning",
                    "Summarization",
                    "Classification",
                ],
                "use_cases": [
                    "High-volume processing",
                    "Real-time applications",
                    "Text analysis",
                    "Content moderation",
                    "Simple Q&A",
                ],
                "tier": "standard",
                "relative_speed": "fastest",
                "relative_cost": "lowest",
            }
        else:
            return {
                "family": "unknown",
                "description": "Claude model with general capabilities",
                "tier": registry_entry.tier.value,
            }


def create_anthropic_provider(
    api_key: str,
    model: str = "claude-sonnet-4-20250514",
    base_url: str | None = None,
    anthropic_version: str = "2023-06-01",
    **kwargs: Any,
) -> AnthropicProvider:
    """
    Create an Anthropic provider with convenient configuration.

    Args:
        api_key: Anthropic API key
        model: Model name to use
        base_url: Custom base URL
        anthropic_version: Anthropic API version
        **kwargs: Additional configuration parameters

    Returns:
        Configured Anthropic provider
    """
    from pydantic import SecretStr

    config = AnthropicConfig(
        api_key=SecretStr(api_key),
        default_model=model,
        base_url=base_url or "https://api.anthropic.com",
        anthropic_version=anthropic_version,
        **kwargs,
    )

    return AnthropicProvider(config=config, model=model)


__all__ = ["AnthropicProvider", "create_anthropic_provider"]
