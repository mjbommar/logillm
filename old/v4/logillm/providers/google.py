"""
LogiLLM v3 Google Provider

Google provider implementation using pydantic-ai for Gemini models including
the latest Gemini 2.5 series released in September 2025.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic_ai.models import Model as PydanticAIModel
from pydantic_ai.models import infer_model

from ..config.providers import GoogleConfig
from ..core.types import ProviderType, StructuredOutputMode
from ..exceptions.provider import ModelHTTPError, ProviderError
from ..logging import get_logger
from .base import BaseProvider
from .registry import get_model, registry

logger = get_logger(__name__)


class GoogleProvider(BaseProvider):
    """
    Google provider using pydantic-ai Gemini models.

    Supports all Gemini models including:
    - Gemini 2.5 Pro, 2.5 Flash (September 2025)
    - Gemini 2.0 Pro, 2.0 Flash (June 2025)
    - Gemini 1.5 Pro, Flash, Ultra (legacy)
    """

    def __init__(self, config: GoogleConfig, model: str | None = None, **kwargs: Any) -> None:
        """
        Initialize Google provider.

        Args:
            config: Google configuration
            model: Model name override
            **kwargs: Additional pydantic-ai model parameters
        """
        # Prefer native JSON structured output for Gemini
        super().__init__(config, model, default_output_mode=StructuredOutputMode.NATIVE, **kwargs)
        self._model_kwargs = kwargs

    def _init_provider_model(self, **kwargs: Any) -> None:
        """Initialize Google-specific model configuration."""
        # Extract API key - check multiple sources
        api_key = None
        if self.config.api_key:
            api_key = self.config.api_key.get_secret_value()
        else:
            # Check environment variables as fallback
            import os

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

        # Base model configuration
        self._model_config = {
            "api_key": api_key,
            "timeout": self.config.timeout,
        }

        # Add Google-specific parameters
        if hasattr(self.config, "project_id") and self.config.project_id:
            self._model_config["project"] = self.config.project_id

        if hasattr(self.config, "location") and self.config.location:
            self._model_config["location"] = self.config.location

        # Service account authentication
        self._use_service_account = False
        if hasattr(self.config, "service_account_file") and self.config.service_account_file:
            service_account_path = Path(self.config.service_account_file)
            if service_account_path.exists():
                self._use_service_account = True
                # Load service account credentials
                try:
                    from google.auth import load_credentials_from_file

                    credentials, project = load_credentials_from_file(
                        str(service_account_path),
                        scopes=["https://www.googleapis.com/auth/cloud-platform"],
                    )
                    self._model_config["credentials"] = credentials
                    # Override project if found in service account
                    if project and not self._model_config.get("project"):
                        self._model_config["project"] = project

                    logger.info(
                        "Service account credentials loaded",
                        service_account_file=str(service_account_path),
                        project=project,
                    )
                except ImportError as e:
                    logger.warning(
                        "google-auth package not available for service account authentication"
                    )
                    raise ValueError(
                        "google-auth package is required for service account authentication. "
                        "Install it with: pip install google-auth"
                    ) from e
                except Exception as e:
                    logger.error(
                        "Failed to load service account credentials",
                        error=str(e),
                        service_account_file=str(service_account_path),
                    )
                    raise ValueError(f"Failed to load service account credentials: {e}") from e
            else:
                raise ValueError(f"Service account file not found: {service_account_path}")

        # Add any additional kwargs
        self._model_config.update(kwargs)

        logger.info(
            "Google model configuration initialized",
            model=self.model,
            project=self._model_config.get("project") is not None,
            service_account=self._use_service_account,
            location=self._model_config.get("location"),
            auth_type="service_account" if self._use_service_account else "api_key",
        )

    def _get_model(self, model_name: str | None = None) -> PydanticAIModel:
        """
        Get pydantic-ai Gemini model instance.

        Args:
            model_name: Model name override

        Returns:
            Configured PydanticAIModel instance
        """
        target_model = model_name or self.model

        if target_model not in self._models:
            # Create provider-specific client and model
            try:
                # Prepare configuration for Google provider
                google_config = {}

                if self._use_service_account:
                    # Use service account authentication (Vertex AI)
                    google_config = {
                        k: v
                        for k, v in self._model_config.items()
                        if k in ["credentials", "project", "location"]
                    }
                    # Ensure vertexai is enabled for service account
                    google_config["vertexai"] = True
                else:
                    # Use API key authentication (AI Studio)
                    if self.config.api_key:
                        google_config["api_key"] = self.config.api_key.get_secret_value()
                    else:
                        # Check environment variables as fallback
                        import os

                        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get(
                            "GOOGLE_API_KEY"
                        )
                        if api_key:
                            google_config["api_key"] = api_key
                        else:
                            raise ValueError(
                                "Either api_key or service_account_file is required. "
                                "You can also set GEMINI_API_KEY or GOOGLE_API_KEY environment variables."
                            )

                    # Basic API key format sanity check to catch obvious invalid keys early (on predict, not init)
                    api_key_val = google_config.get("api_key")
                    if api_key_val:
                        try:
                            import re as _re

                            # Google API keys typically start with 'AIza' and are URL-safe base64-like
                            if not _re.match(r"^AIza[0-9A-Za-z_\-]{20,}$", str(api_key_val)):
                                raise ProviderError("Invalid Google API key format provided")
                        except ProviderError:
                            # Re-raise so tests catch ProviderError on use
                            raise

                # Import pydantic-ai's Google model
                from pydantic_ai.models.google import GoogleModel

                # Determine provider type based on authentication
                if self._use_service_account:
                    # Use Vertex AI for service account
                    provider_type = "google-vertex"
                else:
                    # Use Google AI Studio for API key
                    provider_type = "google-gla"

                # Create Google model with appropriate provider
                pydantic_model = GoogleModel(target_model, provider=provider_type)
                self._models[target_model] = pydantic_model

                logger.debug(
                    "Google model created",
                    model=target_model,
                    provider_type=provider_type,
                    auth_type="service_account" if self._use_service_account else "api_key",
                    model_type=type(pydantic_model).__name__,
                )

            except Exception as e:
                logger.error(f"Failed to create Google model {target_model}: {e}")
                # If this is a configuration/authentication error, do NOT fallback
                from ..exceptions.provider import ProviderError as _PE

                if isinstance(e, _PE) or isinstance(e, ValueError):
                    raise
                # Otherwise, fallback for testing/mocking environments
                try:
                    model_id = f"google-gla:{target_model}"
                    pydantic_model = infer_model(model_id)
                    self._models[target_model] = pydantic_model
                    logger.debug(f"Google model created with fallback: {model_id}")
                except Exception as e2:
                    logger.error(f"Fallback model creation failed: {e2}")
                    raise e from e2  # Re-raise original error with context

        return self._models[target_model]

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

    def _should_retry_exception(self, exception: Exception) -> bool:
        """Google-specific retry logic."""
        # Call parent method first
        if super()._should_retry_exception(exception):
            return True

        # Google-specific error patterns
        error_msg = str(exception).lower()
        google_transient_patterns = [
            "quota exceeded",
            "resource exhausted",
            "deadline exceeded",
            "service temporarily unavailable",
            "internal error",
            "model is currently unavailable",
            "gemini is currently overloaded",
            "rate limit exceeded",
        ]

        # Check for specific Google HTTP status codes
        if isinstance(exception, ModelHTTPError):
            google_retryable_codes = [429, 500, 502, 503, 504]
            if exception.status_code in google_retryable_codes:
                return True

        return any(pattern in error_msg for pattern in google_transient_patterns)

    def get_available_models(self) -> list[str]:
        """Get list of available Google models (registry-driven)."""
        if self.config.available_models:
            return self.config.available_models
        try:
            return [m.model_name for m in registry.get_models_by_provider(ProviderType.GOOGLE)]
        except Exception:
            return [
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "gemini-2.0-pro",
                "gemini-2.0-flash",
                "gemini-1.5-pro",
                "gemini-1.5-flash",
                "gemini-pro",
            ]

    def supports_model(self, model_name: str) -> bool:
        """Check if model is supported."""
        try:
            return get_model(model_name) is not None
        except Exception:
            return model_name in self.get_available_models()

    def supports_structured_output(self) -> bool:
        """Google Gemini supports native structured output on modern models.

        We consult the model registry capabilities to determine support,
        which marks Gemini 2.5/2.0 series with supports_json_mode=True.
        """
        try:
            from .registry import get_model as _get_model_entry

            entry = _get_model_entry(self.model)
            if entry is not None:
                return bool(entry.capabilities.supports_json_mode)
        except Exception:
            # Be conservative if registry lookup fails
            pass
        # Default to False when uncertain
        return False

    def supports_function_calling(self) -> bool:
        """Return whether function/tool calling is supported by the model.

        For Gemini 2.5/2.0 models, the registry advertises function calling support.
        """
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
                provider="google",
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

            # Add Gemini-specific capability analysis
            model_family = "unknown"
            generation = "unknown"

            model_lower = target_model.lower()
            if "2.5" in model_lower:
                generation = "2.5"
            elif "2.0" in model_lower:
                generation = "2.0"
            elif "1.5" in model_lower:
                generation = "1.5"
            elif "1.0" in model_lower or model_lower == "gemini-pro":
                generation = "1.0"

            if "pro" in model_lower:
                model_family = "pro"
            elif "flash" in model_lower:
                model_family = "flash"
            elif "ultra" in model_lower:
                model_family = "ultra"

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
                "model_family": model_family,
                "model_generation": generation,
                "tier": registry_entry.tier.value,
                # Gemini-specific features
                "massive_context": (capabilities.max_context_tokens or 0) >= 1_000_000,
                "multimodal_advanced": len(capabilities.supported_video_formats or []) > 0,
                "supports_pdf": "pdf" in (capabilities.supported_image_formats or []),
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

        logger.info("Model switched", old_model=old_model, new_model=model_name, provider="google")

    def get_model_family_info(self, model_name: str | None = None) -> dict[str, Any]:
        """
        Get Gemini model family information.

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

        # Determine generation
        if "2.5" in model_lower:
            generation_info = {
                "generation": "2.5",
                "release_date": "2025-09",
                "key_features": [
                    "Massive 2M+ token context window",
                    "Advanced multimodal capabilities",
                    "Improved reasoning and analysis",
                    "Enhanced code understanding",
                    "Better multilingual support",
                ],
            }
        elif "2.0" in model_lower:
            generation_info = {
                "generation": "2.0",
                "release_date": "2025-06",
                "key_features": [
                    "Large context windows",
                    "Multimodal capabilities",
                    "Strong reasoning",
                    "Code generation",
                    "Efficient processing",
                ],
            }
        else:
            generation_info = {
                "generation": "1.x",
                "release_date": "2024",
                "key_features": [
                    "General language understanding",
                    "Basic multimodal support",
                    "Text generation",
                    "Code assistance",
                ],
            }

        # Determine family characteristics
        if "pro" in model_lower:
            family_info = {
                "family": "pro",
                "description": "Most capable Gemini model for complex tasks",
                "strengths": [
                    "Complex reasoning and analysis",
                    "Advanced multimodal understanding",
                    "Long context processing",
                    "Research and synthesis",
                    "Creative tasks",
                ],
                "use_cases": [
                    "Research and analysis",
                    "Complex document processing",
                    "Multimodal content creation",
                    "Advanced coding tasks",
                    "Scientific computing",
                ],
                "tier": "ultra" if "2.5" in model_lower else "large",
                "relative_speed": "slower",
                "relative_cost": "higher",
            }
        elif "flash" in model_lower:
            family_info = {
                "family": "flash",
                "description": "Fast, efficient Gemini model optimized for speed",
                "strengths": [
                    "Fast response times",
                    "Efficient processing",
                    "Good multimodal support",
                    "Balanced capabilities",
                    "High throughput",
                ],
                "use_cases": [
                    "Real-time applications",
                    "High-volume processing",
                    "Interactive applications",
                    "Content generation",
                    "API services",
                ],
                "tier": "standard",
                "relative_speed": "fastest",
                "relative_cost": "moderate",
            }
        elif "ultra" in model_lower:
            family_info = {
                "family": "ultra",
                "description": "Highest capability Gemini model for complex reasoning",
                "strengths": [
                    "Exceptional reasoning",
                    "Complex problem solving",
                    "Advanced analysis",
                    "Creative capabilities",
                    "Research tasks",
                ],
                "use_cases": [
                    "Research and development",
                    "Complex analysis",
                    "Strategic planning",
                    "Academic work",
                    "Creative projects",
                ],
                "tier": "ultra",
                "relative_speed": "slowest",
                "relative_cost": "highest",
            }
        else:
            family_info = {
                "family": "standard",
                "description": "General purpose Gemini model",
                "tier": registry_entry.tier.value,
            }

        return {**generation_info, **family_info}


def create_google_provider(
    api_key: str | None = None,
    model: str = "gemini-2.5-flash",
    project_id: str | None = None,
    location: str = "us-central1",
    service_account_file: str | None = None,
    **kwargs: Any,
) -> GoogleProvider:
    """
    Create a Google provider with convenient configuration.

    Args:
        api_key: Google API key (for AI Studio) - if not provided, checks
                GEMINI_API_KEY or GOOGLE_API_KEY environment variables
        model: Model name to use
        project_id: Google Cloud project ID
        location: Google Cloud location
        service_account_file: Path to service account JSON file
        **kwargs: Additional configuration parameters

    Returns:
        Configured Google provider
    """
    import os

    from pydantic import SecretStr

    from .credentials import load_dotenv_if_missing

    # Load .env into environment (no-op if already set)
    try:
        load_dotenv_if_missing()
    except Exception:
        pass

    # Check environment variables if api_key not provided
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    # Validate authentication
    if not api_key and not service_account_file:
        raise ValueError(
            "Either api_key or service_account_file must be provided for Google authentication. "
            "You can also set GEMINI_API_KEY or GOOGLE_API_KEY environment variables."
        )

    # Validate service account file if provided
    if service_account_file:
        service_account_path = Path(service_account_file)
        if not service_account_path.exists():
            raise ValueError(f"Service account file not found: {service_account_file}")
        if not service_account_path.suffix == ".json":
            logger.warning(
                "Service account file should typically be a JSON file", file=service_account_file
            )

        # If using service account, project_id is recommended
        if not project_id:
            logger.warning("project_id is recommended when using service account authentication")

    config_kwargs = {
        "default_model": model,
        "project_id": project_id,
        "location": location,
        **kwargs,
    }

    if api_key:
        config_kwargs["api_key"] = SecretStr(api_key)

    if service_account_file:
        config_kwargs["service_account_file"] = Path(service_account_file)

    config = GoogleConfig(**config_kwargs)

    return GoogleProvider(config=config, model=model)


__all__ = ["GoogleProvider", "create_google_provider"]
