"""
LogiLLM v3 Provider Factory

Factory for creating provider instances with convenient configuration.
"""

from __future__ import annotations

from typing import Any

from ..config.providers import (
    AnthropicConfig,
    BaseProviderConfig,
    GoogleConfig,
    OpenAIConfig,
    ProviderRegistry,
)
from ..config.providers import ProviderType as ConfigProviderType
from ..core.signatures.base import Signature
from ..core.types import AdapterFormat, ProviderType, StructuredOutputMode
from ..exceptions import ProviderError
from ..logging import get_logger
from .anthropic import AnthropicProvider, create_anthropic_provider
from .base import BaseProvider
from .google import GoogleProvider, create_google_provider
from .openai import OpenAIProvider, create_openai_provider
from .registry import get_cheapest_models, get_latest_models

logger = get_logger(__name__)


class ProviderFactory:
    """
    Factory for creating provider instances.

    Provides convenient methods for creating providers with minimal configuration
    while supporting full customization when needed.
    """

    @staticmethod
    def create_provider(
        provider_type: str | ProviderType | ConfigProviderType,
        config: BaseProviderConfig | None = None,
        model: str | None = None,
        default_adapter_format: AdapterFormat = AdapterFormat.JSON,
        default_output_mode: StructuredOutputMode = StructuredOutputMode.TOOL,
        **kwargs: Any,
    ) -> BaseProvider:
        """
        Create a provider instance with adapter integration.

        Args:
            provider_type: Type of provider to create
            config: Provider configuration (optional)
            model: Model name override
            default_adapter_format: Default adapter format for the provider
            default_output_mode: Default structured output mode
            **kwargs: Additional provider-specific arguments

        Returns:
            Configured provider instance

        Raises:
            ProviderError: If provider type is not supported or configuration is invalid
        """
        # Normalize provider type
        if isinstance(provider_type, str):
            provider_type = provider_type.lower()
            if provider_type == "openai":
                provider_type = ProviderType.OPENAI
            elif provider_type == "anthropic":
                provider_type = ProviderType.ANTHROPIC
            elif provider_type == "google":
                provider_type = ProviderType.GOOGLE
            else:
                raise ProviderError(f"Unsupported provider type: {provider_type}")
        elif isinstance(provider_type, ConfigProviderType):
            # Convert config enum to core enum
            provider_type = ProviderType(provider_type.value)

        logger.info(
            "Creating provider",
            provider_type=provider_type.value,
            has_config=config is not None,
            model=model,
        )

        # Create provider based on type
        if provider_type == ProviderType.OPENAI:
            if not config:
                raise ProviderError("OpenAI configuration is required")
            if not isinstance(config, OpenAIConfig):
                raise ProviderError("OpenAI provider requires OpenAIConfig")
            return OpenAIProvider(
                config,
                model,
                default_adapter_format=default_adapter_format,
                default_output_mode=default_output_mode,
                **kwargs,
            )

        elif provider_type == ProviderType.ANTHROPIC:
            if not config:
                raise ProviderError("Anthropic configuration is required")
            if not isinstance(config, AnthropicConfig):
                raise ProviderError("Anthropic provider requires AnthropicConfig")
            return AnthropicProvider(
                config,
                model,
                default_adapter_format=default_adapter_format,
                default_output_mode=default_output_mode,
                **kwargs,
            )

        elif provider_type == ProviderType.GOOGLE:
            if not config:
                raise ProviderError("Google configuration is required")
            if not isinstance(config, GoogleConfig):
                raise ProviderError("Google provider requires GoogleConfig")
            return GoogleProvider(
                config,
                model,
                default_adapter_format=default_adapter_format,
                default_output_mode=default_output_mode,
                **kwargs,
            )

        else:
            raise ProviderError(f"Provider type {provider_type} not implemented")

    @staticmethod
    def create_openai(
        api_key: str,
        model: str | None = None,
        organization: str | None = None,
        project: str | None = None,
        base_url: str | None = None,
        use_azure: bool = False,
        azure_endpoint: str | None = None,
        **kwargs: Any,
    ) -> OpenAIProvider:
        """
        Create an OpenAI provider with convenient configuration.

        Args:
            api_key: OpenAI API key
            model: Model name (defaults to gpt-5-mini)
            organization: OpenAI organization ID
            project: OpenAI project ID
            base_url: Custom base URL
            use_azure: Whether to use Azure OpenAI
            azure_endpoint: Azure OpenAI endpoint
            **kwargs: Additional configuration parameters

        Returns:
            Configured OpenAI provider
        """
        return create_openai_provider(
            api_key=api_key,
            model=model or "gpt-5-mini",
            organization=organization,
            project=project,
            base_url=base_url,
            use_azure=use_azure,
            azure_endpoint=azure_endpoint,
            **kwargs,
        )

    @staticmethod
    def create_anthropic(
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        anthropic_version: str = "2023-06-01",
        **kwargs: Any,
    ) -> AnthropicProvider:
        """
        Create an Anthropic provider with convenient configuration.

        Args:
            api_key: Anthropic API key
            model: Model name (defaults to claude-4-sonnet)
            base_url: Custom base URL
            anthropic_version: Anthropic API version
            **kwargs: Additional configuration parameters

        Returns:
            Configured Anthropic provider
        """
        return create_anthropic_provider(
            api_key=api_key,
            model=model or "claude-4-sonnet",
            base_url=base_url,
            anthropic_version=anthropic_version,
            **kwargs,
        )

    @staticmethod
    def create_google(
        api_key: str | None = None,
        model: str | None = None,
        project_id: str | None = None,
        location: str = "us-central1",
        service_account_file: str | None = None,
        **kwargs: Any,
    ) -> GoogleProvider:
        """
        Create a Google provider with convenient configuration.

        Args:
            api_key: Google API key (for AI Studio)
            model: Model name (defaults to gemini-2.5-flash)
            project_id: Google Cloud project ID
            location: Google Cloud location
            service_account_file: Path to service account JSON file
            **kwargs: Additional configuration parameters

        Returns:
            Configured Google provider
        """
        return create_google_provider(
            api_key=api_key,
            model=model or "gemini-2.5-flash",
            project_id=project_id,
            location=location,
            service_account_file=service_account_file,
            **kwargs,
        )

    @staticmethod
    def from_registry(
        registry: ProviderRegistry,
        provider_type: str | ProviderType | ConfigProviderType,
        model: str | None = None,
        **kwargs: Any,
    ) -> BaseProvider:
        """
        Create a provider from registry configuration.

        Args:
            registry: Provider registry with configurations
            provider_type: Type of provider to create
            model: Model name override
            **kwargs: Additional provider-specific arguments

        Returns:
            Configured provider instance
        """
        # Normalize provider type
        if isinstance(provider_type, str):
            provider_type = ConfigProviderType(provider_type.lower())
        elif isinstance(provider_type, ProviderType):
            provider_type = ConfigProviderType(provider_type.value)

        # Get configuration from registry
        config = registry.get_provider_config(provider_type)
        if not config:
            raise ProviderError(f"No configuration found for provider {provider_type}")

        # Validate configuration
        if not registry.validate_provider_config(provider_type):
            raise ProviderError(f"Invalid configuration for provider {provider_type}")

        return ProviderFactory.create_provider(
            provider_type=provider_type, config=config, model=model, **kwargs
        )

    @staticmethod
    def get_best_provider_for_task(
        task_type: str,
        budget_constraint: float | None = None,
        speed_priority: bool = False,
        capability_requirements: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        """
        Get recommended provider and model for a specific task.

        Args:
            task_type: Type of task (e.g., "reasoning", "code", "creative", "analysis")
            budget_constraint: Maximum cost per 1M tokens
            speed_priority: Whether to prioritize speed over capability
            capability_requirements: Required capabilities (e.g., {'supports_vision': True})

        Returns:
            Recommendation with provider, model, and reasoning
        """
        # Get models for analysis based on priorities
        if speed_priority:
            # For speed tasks, consider all models from each provider
            from .registry import registry

            all_candidate_models = []
            for provider_type in [ProviderType.OPENAI, ProviderType.ANTHROPIC, ProviderType.GOOGLE]:
                provider_models = registry.get_models_by_provider(provider_type)
                all_candidate_models.extend([(provider_type, model) for model in provider_models])
        else:
            # For other tasks, use latest and cheapest as candidates
            latest_models = get_latest_models()
            cheapest_models = get_cheapest_models()
            all_candidate_models = [(pt, me) for pt, me in latest_models.items()]
            # Add cheapest models that aren't already included
            for pt, me in cheapest_models.items():
                if pt not in latest_models or me.model_name != latest_models[pt].model_name:
                    all_candidate_models.append((pt, me))

        recommendations = []

        # Analyze each candidate model
        for provider_type, model_entry in all_candidate_models:
            if provider_type == ProviderType.CUSTOM:
                continue

            # Check capability requirements
            if capability_requirements:
                capabilities = model_entry.capabilities
                meets_requirements = all(
                    getattr(capabilities, req, False)
                    for req, required in capability_requirements.items()
                    if required
                )
                if not meets_requirements:
                    continue

            # Check budget constraint
            total_price = (
                model_entry.pricing.input_price_per_1m + model_entry.pricing.output_price_per_1m
            )
            if budget_constraint and total_price > budget_constraint:
                # Try cheapest model for this provider
                if provider_type in cheapest_models:
                    cheapest_entry = cheapest_models[provider_type]
                    cheapest_price = (
                        cheapest_entry.pricing.input_price_per_1m
                        + cheapest_entry.pricing.output_price_per_1m
                    )
                    if cheapest_price <= budget_constraint:
                        model_entry = cheapest_entry
                    else:
                        continue
                else:
                    continue

            # Score based on task type
            score = ProviderFactory._score_model_for_task(model_entry, task_type, speed_priority)

            recommendations.append(
                {
                    "provider": provider_type.value,
                    "model": model_entry.model_name,
                    "display_name": model_entry.display_name,
                    "score": score,
                    "tier": model_entry.tier.value,
                    "total_price_per_1m": total_price,
                    "capabilities": model_entry.capabilities,
                    "reasoning": ProviderFactory._get_task_reasoning(model_entry, task_type),
                }
            )

        # Sort by score (higher is better)
        recommendations.sort(key=lambda x: x["score"], reverse=True)

        if not recommendations:
            return {
                "error": "No providers meet the specified requirements",
                "requirements": {
                    "task_type": task_type,
                    "budget_constraint": budget_constraint,
                    "speed_priority": speed_priority,
                    "capability_requirements": capability_requirements,
                },
            }

        return {
            "recommended": recommendations[0],
            "alternatives": recommendations[1:3],  # Top 3 alternatives
            "all_options": recommendations,
            "requirements": {
                "task_type": task_type,
                "budget_constraint": budget_constraint,
                "speed_priority": speed_priority,
                "capability_requirements": capability_requirements,
            },
        }

    @staticmethod
    def _score_model_for_task(model_entry, task_type: str, speed_priority: bool) -> float:
        """Score a model for a specific task type."""
        base_score = 0.0

        # Tier-based scoring
        tier_scores = {"ultra": 10.0, "large": 8.0, "standard": 6.0, "mini": 4.0, "nano": 2.0}
        base_score += tier_scores.get(model_entry.tier.value, 0.0)

        # Task-specific scoring
        task_lower = task_type.lower()

        if task_lower in ["reasoning", "analysis", "research"]:
            # Prefer ultra and large models
            if model_entry.tier.value in ["ultra", "large"]:
                base_score += 5.0
            # Opus and Pro models are great for reasoning
            if "opus" in model_entry.model_name.lower() or "pro" in model_entry.model_name.lower():
                base_score += 3.0

        elif task_lower in ["code", "coding", "programming"]:
            # All recent models are good at coding
            base_score += 3.0
            if "gpt-5" in model_entry.model_name.lower():
                base_score += 2.0
            if "claude" in model_entry.model_name.lower():
                base_score += 2.0

        elif task_lower in ["creative", "writing", "content"]:
            # Favor models known for creativity
            if "opus" in model_entry.model_name.lower():
                base_score += 4.0
            elif "sonnet" in model_entry.model_name.lower():
                base_score += 2.0

        elif task_lower in ["multimodal", "vision", "image"]:
            # Require vision support
            if model_entry.capabilities.supports_vision:
                base_score += 5.0
            else:
                base_score -= 10.0  # Heavy penalty if no vision

        elif task_lower in ["fast", "bulk", "production"]:
            # Favor fast models - give bigger bonuses
            if "flash" in model_entry.model_name.lower():
                base_score += 8.0  # Big bonus for flash models
            elif "haiku" in model_entry.model_name.lower():
                base_score += 7.0  # Big bonus for haiku models
            elif "nano" in model_entry.model_name.lower():
                base_score += 6.0  # Big bonus for nano models
            elif "mini" in model_entry.model_name.lower():
                base_score += 5.0  # Bonus for mini models
            elif model_entry.tier.value == "ultra":
                base_score -= 5.0  # Heavy penalty for slow ultra models

        # Speed priority adjustment (applies regardless of task type)
        if speed_priority:
            if "flash" in model_entry.model_name.lower():
                base_score += 6.0
            elif "haiku" in model_entry.model_name.lower():
                base_score += 6.0
            elif "nano" in model_entry.model_name.lower():
                base_score += 5.0
            elif "mini" in model_entry.model_name.lower():
                base_score += 4.0
            elif model_entry.tier.value == "ultra":
                base_score -= 4.0  # Penalty for slow ultra models

        # Cost efficiency (lower price is better)
        total_price = (
            model_entry.pricing.input_price_per_1m + model_entry.pricing.output_price_per_1m
        )
        if total_price < 5.0:  # Very cheap
            base_score += 2.0
        elif total_price > 20.0:  # Expensive
            base_score -= 1.0

        return max(0.0, base_score)  # Ensure non-negative

    @staticmethod
    def _get_task_reasoning(model_entry, task_type: str) -> str:
        """Get reasoning for why this model is good for the task."""
        task_lower = task_type.lower()
        model_lower = model_entry.model_name.lower()

        reasons = []

        # Model-specific strengths
        if "gpt-5" in model_lower:
            reasons.append("Latest GPT-5 model with advanced reasoning capabilities")
        elif "claude-4" in model_lower:
            reasons.append("Claude 4 series with exceptional analytical abilities")
        elif "gemini-2.5" in model_lower:
            reasons.append("Gemini 2.5 with massive context and multimodal support")

        # Family-specific strengths
        if "opus" in model_lower:
            reasons.append("Opus model optimized for complex reasoning and creativity")
        elif "sonnet" in model_lower:
            reasons.append("Sonnet model with balanced performance and capability")
        elif "haiku" in model_lower:
            reasons.append("Haiku model optimized for speed and efficiency")
        elif "flash" in model_lower:
            reasons.append("Flash model designed for fast, high-throughput processing")
        elif "pro" in model_lower:
            reasons.append("Pro model with advanced capabilities and large context")

        # Capability-specific
        if model_entry.capabilities.supports_vision and "vision" in task_lower:
            reasons.append("Supports vision/image processing capabilities")
        if model_entry.capabilities.supports_tools and "code" in task_lower:
            reasons.append("Excellent tool use and function calling for coding tasks")

        # Context size
        if (model_entry.capabilities.max_context_tokens or 0) >= 500_000:
            reasons.append("Large context window for processing long documents")

        return "; ".join(reasons) if reasons else "General purpose model suitable for this task"

    @staticmethod
    def select_adapter_format(
        signature: Signature, provider_type: ProviderType, preferences: dict[str, Any] | None = None
    ) -> AdapterFormat:
        """
        Select the best adapter format for a signature and provider combination.

        Args:
            signature: LogiLLM signature to analyze
            provider_type: Type of provider
            preferences: User preferences for format selection

        Returns:
            Recommended adapter format
        """
        preferences = preferences or {}

        # Get signature field information
        output_fields = signature.get_output_fields()
        input_fields = signature.get_input_fields()

        # Check for complex structured outputs
        has_complex_output = any(
            field_info.get("type") in [dict, list]
            or str(field_info.get("type", "")).startswith("List[")
            or str(field_info.get("type", "")).startswith("Dict[")
            for field_info in output_fields.values()
        )

        # Check for multimodal inputs
        has_multimodal = any(
            "image" in field_info.get("description", "").lower()
            or "visual" in field_info.get("description", "").lower()
            for field_info in input_fields.values()
        )

        # Provider-specific recommendations
        if provider_type == ProviderType.OPENAI:
            # OpenAI has excellent JSON structured output support
            if has_complex_output:
                return preferences.get("format", AdapterFormat.JSON)
            return AdapterFormat.JSON

        elif provider_type == ProviderType.ANTHROPIC:
            # Anthropic works well with both JSON and XML
            if has_multimodal:
                return AdapterFormat.XML  # Better for mixed content
            return preferences.get("format", AdapterFormat.JSON)

        elif provider_type == ProviderType.GOOGLE:
            # Google prefers JSON for structured output
            return AdapterFormat.JSON

        else:
            # Default fallback
            return AdapterFormat.JSON

    @staticmethod
    def select_output_mode(
        signature: Signature,
        provider_type: ProviderType,
        adapter_format: AdapterFormat,
        preferences: dict[str, Any] | None = None,
    ) -> StructuredOutputMode:
        """
        Select the best structured output mode for a signature, provider, and adapter.

        Args:
            signature: LogiLLM signature to analyze
            provider_type: Type of provider
            adapter_format: Selected adapter format
            preferences: User preferences for mode selection

        Returns:
            Recommended structured output mode
        """
        preferences = preferences or {}

        # Get signature complexity
        output_fields = signature.get_output_fields()
        len(output_fields) > 1
        has_complex_types = any(
            field_info.get("type") in [dict, list]
            or str(field_info.get("type", "")).startswith(("List[", "Dict[", "Optional["))
            for field_info in output_fields.values()
        )

        # Provider capability check via registry (prefer latest model entry)
        try:
            latest = get_latest_models()
            entry = latest.get(provider_type)
            caps_entry = entry.capabilities if entry else None
        except Exception:
            caps_entry = None

        # Decision logic
        if preferences.get("mode"):
            return preferences["mode"]

        # For complex structures with capable providers, use native JSON
        if (
            has_complex_types
            and adapter_format == AdapterFormat.JSON
            and caps_entry is not None
            and bool(caps_entry.supports_json_mode)
        ):
            return StructuredOutputMode.NATIVE

        # For function-calling capable providers, use tools
        elif caps_entry is not None and bool(caps_entry.supports_function_calling):
            return StructuredOutputMode.TOOL

        # Fallback to prompted mode
        else:
            return StructuredOutputMode.PROMPTED

    @staticmethod
    def create_optimized_provider(
        signature: Signature,
        provider_type: str | ProviderType,
        config: BaseProviderConfig | None = None,
        model: str | None = None,
        preferences: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseProvider:
        """
        Create a provider optimized for a specific signature.

        This method analyzes the signature and selects the best adapter format
        and output mode for the given provider.

        Args:
            signature: LogiLLM signature to optimize for
            provider_type: Type of provider to create
            config: Provider configuration
            model: Model name override
            preferences: User preferences for optimization
            **kwargs: Additional provider-specific arguments

        Returns:
            Optimized provider instance
        """
        preferences = preferences or {}

        # Normalize provider type
        if isinstance(provider_type, str):
            provider_type = ProviderType(provider_type.lower())

        # Select optimal adapter format
        adapter_format = ProviderFactory.select_adapter_format(
            signature, provider_type, preferences
        )

        # Select optimal output mode
        output_mode = ProviderFactory.select_output_mode(
            signature, provider_type, adapter_format, preferences
        )

        logger.info(
            "Creating optimized provider",
            provider_type=provider_type.value,
            adapter_format=adapter_format.value,
            output_mode=output_mode.value,
            signature=signature.__class__.__name__,
        )

        # Create provider with optimized settings
        return ProviderFactory.create_provider(
            provider_type=provider_type,
            config=config,
            model=model,
            default_adapter_format=adapter_format,
            default_output_mode=output_mode,
            **kwargs,
        )


# Global factory instance
factory = ProviderFactory()


# Convenience functions
def create_provider(provider_type: str | ProviderType, **kwargs: Any) -> BaseProvider:
    """Create a provider instance."""
    return factory.create_provider(provider_type, **kwargs)


def create_openai(
    api_key: str,
    model: str | None = None,
    organization: str | None = None,
    project: str | None = None,
    base_url: str | None = None,
    use_azure: bool = False,
    azure_endpoint: str | None = None,
    **kwargs: Any,
) -> OpenAIProvider:
    """Create an OpenAI provider."""
    return factory.create_openai(
        api_key=api_key,
        model=model,
        organization=organization,
        project=project,
        base_url=base_url,
        use_azure=use_azure,
        azure_endpoint=azure_endpoint,
        **kwargs,
    )


def create_anthropic(
    api_key: str,
    model: str | None = None,
    base_url: str | None = None,
    anthropic_version: str = "2023-06-01",
    **kwargs: Any,
) -> AnthropicProvider:
    """Create an Anthropic provider."""
    return factory.create_anthropic(
        api_key=api_key,
        model=model,
        base_url=base_url,
        anthropic_version=anthropic_version,
        **kwargs,
    )


def create_google(
    api_key: str | None = None,
    model: str | None = None,
    project_id: str | None = None,
    location: str = "us-central1",
    service_account_file: str | None = None,
    **kwargs: Any,
) -> GoogleProvider:
    """Create a Google provider."""
    return factory.create_google(
        api_key=api_key,
        model=model,
        project_id=project_id,
        location=location,
        service_account_file=service_account_file,
        **kwargs,
    )


def get_best_provider_for_task(task_type: str, **kwargs: Any) -> dict[str, Any]:
    """Get best provider recommendation for a task."""
    return factory.get_best_provider_for_task(task_type, **kwargs)


def create_optimized_provider(
    signature: Signature, provider_type: str | ProviderType, **kwargs: Any
) -> BaseProvider:
    """Create a provider optimized for a specific signature."""
    return factory.create_optimized_provider(signature, provider_type, **kwargs)


def select_adapter_format(
    signature: Signature, provider_type: ProviderType, preferences: dict[str, Any] | None = None
) -> AdapterFormat:
    """Select best adapter format for signature and provider."""
    return factory.select_adapter_format(signature, provider_type, preferences)


def select_output_mode(
    signature: Signature,
    provider_type: ProviderType,
    adapter_format: AdapterFormat,
    preferences: dict[str, Any] | None = None,
) -> StructuredOutputMode:
    """Select best output mode for signature, provider, and adapter."""
    return factory.select_output_mode(signature, provider_type, adapter_format, preferences)


__all__ = [
    "ProviderFactory",
    "factory",
    "create_provider",
    "create_openai",
    "create_anthropic",
    "create_google",
    "get_best_provider_for_task",
    "create_optimized_provider",
    "select_adapter_format",
    "select_output_mode",
]
