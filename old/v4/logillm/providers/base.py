"""
LogiLLM v3 Provider Base Classes

This module provides the base provider implementation that wraps pydantic-ai agents
and integrates with LogiLLM's signature-based approach.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model as PydanticAIModel

from ..config.providers import BaseProviderConfig
from ..core.adapters.base import BaseAdapter
from ..core.adapters.factory import AdapterFactory
from ..core.retry import RetryConfig, RetryHandler
from ..core.signatures.base import Signature
from ..core.streaming import StreamingHandler
from ..core.types import (
    AdapterFormat,
    ExecutionTrace,
    FieldValue,
    ModuleState,
    Prediction,
    StreamedPrediction,
    StructuredOutputMode,
    Usage,
)
from ..exceptions import (
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    UsageLimitExceeded,
)
from ..logging import get_logger
from .credentials import load_dotenv_if_missing

logger = get_logger(__name__)


def _get_signature_name(signature: type[Signature] | Signature) -> str:
    """Get the name of a signature class or instance."""
    if isinstance(signature, type):
        return signature.__name__
    else:
        return signature.__class__.__name__


class BaseProvider(ABC):
    """
    Base provider class that wraps pydantic-ai agents.

    This class provides the bridge between LogiLLM's signature-based approach
    and pydantic-ai's agent-based execution model.
    """

    def __init__(
        self,
        config: BaseProviderConfig,
        model: str | None = None,
        default_adapter_format: AdapterFormat = AdapterFormat.JSON,
        default_output_mode: StructuredOutputMode = StructuredOutputMode.TOOL,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the provider.

        Args:
            config: Provider configuration
            model: Model name override
            default_adapter_format: Default format for adapters
            default_output_mode: Default structured output mode
            **kwargs: Additional provider-specific arguments
        """
        self.config = config
        self.model = model or config.default_model
        self.provider_type = config.provider_type
        self.default_adapter_format = default_adapter_format
        self.default_output_mode = default_output_mode

        self._agents: dict[str, Agent] = {}
        self._models: dict[str, PydanticAIModel] = {}
        self._adapters: dict[str, BaseAdapter] = {}
        self._prediction_cache: dict[str, Prediction] = {}
        self.cache_enabled: bool = bool(kwargs.get("cache_enabled", True))

        # Initialize adapter factory
        self._adapter_factory = AdapterFactory()

        # Initialize retry handler with provider-specific configuration
        retry_config = self._create_retry_config()
        self._retry_handler = RetryHandler(
            config=retry_config, provider_name=self.provider_type.value
        )

        # Initialize streaming handler
        self._streaming_handler = StreamingHandler(
            enable_progressive_validation=kwargs.get("enable_progressive_validation", True),
            enable_error_recovery=kwargs.get("enable_error_recovery", True),
            buffer_size_limit=kwargs.get("buffer_size_limit", 10_000),
            validation_interval_chunks=kwargs.get("validation_interval_chunks", 5),
            adaptive_buffering=kwargs.get("adaptive_buffering", True),
        )

        # Ensure environment credentials are available by loading .env if needed
        try:
            load_dotenv_if_missing()  # no-op if .env missing; does not overwrite
        except Exception:
            # Never let dotenv parsing break provider init
            pass

        # Check pydantic-ai compatibility
        try:
            import pydantic_ai

            version = getattr(pydantic_ai, "__version__", "unknown")
            logger.info(f"Using pydantic-ai version {version}")
            # pydantic-ai v1 is now stable and fully supported
        except ImportError:
            logger.error("pydantic-ai not found; ensure it's installed")

        # Initialize provider-specific model
        self._init_provider_model(**kwargs)

        logger.info(
            "Provider initialized",
            provider_type=self.provider_type.value,
            model=self.model,
            config_type=type(self.config).__name__,
            retry_config={
                "max_retries": retry_config.max_retries,
                "base_delay": retry_config.base_delay,
                "max_delay": retry_config.max_delay,
            },
        )

    @abstractmethod
    def _init_provider_model(self, **kwargs: Any) -> None:
        """Initialize provider-specific model implementation."""
        pass

    @abstractmethod
    def _get_model(self, model_name: str | None = None) -> PydanticAIModel:
        """Get pydantic-ai model instance."""
        pass

    def _create_retry_config(self) -> RetryConfig:
        """Create retry configuration from provider config."""
        return RetryConfig(
            max_retries=self.config.max_retries,
            base_delay=self.config.base_delay,
            max_delay=self.config.max_delay,
            exponential_base=self.config.exponential_base,
            jitter=self.config.retry_jitter,
            rate_limit_multiplier=self.config.rate_limit_multiplier,
            retryable_status_codes=[429, 500, 502, 503, 504]
            if self.config.retry_on_server_error
            else [429]
            if self.config.retry_on_rate_limit
            else [],
            retryable_exceptions=[
                RateLimitError if self.config.retry_on_rate_limit else None,
                ModelHTTPError if self.config.retry_on_server_error else None,
                ProviderError,
            ],
        )

    def _normalize_model_settings(
        self, generation_params: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Normalize generic generation params to model settings for pydantic-ai.

        - Pass through common keys (temperature, top_p, seed).
        - Map `max_tokens` -> `max_output_tokens` when appropriate.
        """
        if not generation_params:
            return None
        gp = dict(generation_params)
        if "max_tokens" in gp and "max_output_tokens" not in gp:
            gp["max_output_tokens"] = gp["max_tokens"]
        return gp

    def _should_retry_exception(self, exception: Exception) -> bool:
        """Determine if an exception should be retried."""
        # Check against configured retryable exceptions
        for exc_type in self._retry_handler.config.retryable_exceptions:
            if exc_type and isinstance(exception, exc_type):
                return True

        # Check HTTP status codes for ModelHTTPError
        if isinstance(exception, ModelHTTPError):
            return exception.status_code in self._retry_handler.config.retryable_status_codes

        # Check for transient network/connection errors
        error_msg = str(exception).lower()
        transient_patterns = [
            "timeout",
            "connection",
            "network",
            "temporary",
            "overloaded",
            "throttled",
            "capacity",
        ]

        # Treat empty model response as transient
        empty_response_patterns = [
            "empty model response",
            "received empty response",
        ]

        return any(pattern in error_msg for pattern in transient_patterns + empty_response_patterns)

    def get_adapter(
        self,
        signature: type[Signature],
        adapter_format: AdapterFormat | None = None,
        **adapter_kwargs: Any,
    ) -> BaseAdapter:
        """
        Get or create an adapter for the given signature.

        Args:
            signature: LogiLLM signature class
            adapter_format: Format for the adapter (defaults to provider default)
            **adapter_kwargs: Additional adapter configuration

        Returns:
            Configured adapter instance
        """
        format_type = adapter_format or self.default_adapter_format

        # Create cache key
        cache_key = (
            _get_signature_name(signature),
            format_type.value,
            tuple(sorted(adapter_kwargs.items())),
        )
        cache_key_str = str(hash(cache_key))

        if cache_key_str not in self._adapters:
            # Create signature instance to get adapter
            # Handle both class and instance
            if isinstance(signature, type):
                sig_instance = signature()
            else:
                sig_instance = signature
            adapter = self._adapter_factory.create(
                signature=sig_instance, adapter_format=format_type, **adapter_kwargs
            )
            self._adapters[cache_key_str] = adapter

            logger.debug(
                "Adapter created and cached",
                signature=_get_signature_name(signature),
                format=format_type.value,
                cache_key=cache_key_str,
            )

        return self._adapters[cache_key_str]

    def _select_output_mode(
        self, adapter: BaseAdapter, override_mode: StructuredOutputMode | None = None
    ) -> StructuredOutputMode:
        """
        Select the best structured output mode for the given adapter.

        Args:
            adapter: The adapter to use
            override_mode: Override mode if specified

        Returns:
            Selected output mode
        """
        if override_mode:
            return override_mode

        # Check provider capabilities
        if self.supports_structured_output() and adapter.adapter_format in [
            AdapterFormat.JSON,
            AdapterFormat.XML,
        ]:
            return StructuredOutputMode.NATIVE
        elif self.supports_function_calling():
            return StructuredOutputMode.TOOL
        else:
            return StructuredOutputMode.PROMPTED

    def _select_output_mode_info(
        self,
        adapter: BaseAdapter,
        override_mode: StructuredOutputMode | None = None,
        *,
        streaming: bool = False,
    ) -> tuple[StructuredOutputMode, str, dict[str, Any]]:
        """Select mode with reason and any clamp decisions.

        Returns (mode, reason, limit_clamps) for observability.
        """
        limit_clamps: dict[str, Any] = {}

        if override_mode is not None:
            return override_mode, f"override: {override_mode.value}", limit_clamps

        if self.supports_structured_output() and adapter.adapter_format in [
            AdapterFormat.JSON,
            AdapterFormat.XML,
        ]:
            mode = StructuredOutputMode.NATIVE
            reason = "native structured output supported"
        elif self.supports_function_calling():
            mode = StructuredOutputMode.TOOL
            reason = "function/tool calling available"
        else:
            mode = StructuredOutputMode.PROMPTED
            reason = "no native structured output or tools"

        if streaming and mode == StructuredOutputMode.NATIVE:
            try:
                can_stream = adapter.supports_streaming()
            except Exception:
                can_stream = False
            if not can_stream:
                # Prefer prompted text streaming for consistency across providers/tests
                limit_clamps = {
                    "from": "native",
                    "to": "prompted",
                    "reason": "adapter_no_streaming",
                }
                mode = StructuredOutputMode.PROMPTED
                reason = reason + "; clamped native->prompted for streaming"

        return mode, reason, limit_clamps

    def supports_structured_output(self) -> bool:
        """
        Check if provider supports native structured output.

        Returns:
            True if provider supports structured output
        """
        return False

    def supports_function_calling(self) -> bool:
        """
        Check if provider supports function/tool calling.

        Returns:
            True if provider supports function calling
        """
        return False

    def _get_agent_with_adapter(
        self,
        adapter: BaseAdapter,
        output_mode: StructuredOutputMode,
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        *,
        model_settings: dict[str, Any] | None = None,
    ) -> Agent:
        """
        Get agent configured with adapter-based tools and prompts.

        Args:
            adapter: The adapter to use
            output_mode: Structured output mode
            system_prompt: System prompt override
            tools: Additional tools

        Returns:
            Configured pydantic-ai Agent
        """
        # Use adapter's system prompt if not overridden
        effective_system_prompt = system_prompt or adapter.get_system_prompt()

        # Configure tools based on output mode
        effective_tools = list(tools or [])

        if output_mode == StructuredOutputMode.TOOL:
            # Add adapter's pydantic tool
            try:
                adapter_tool = adapter.get_pydantic_tool()
                effective_tools.append(adapter_tool)
            except Exception as e:
                logger.warning(
                    "Failed to create adapter tool, falling back to prompted mode",
                    error=str(e),
                    adapter=adapter.__class__.__name__,
                )
                output_mode = StructuredOutputMode.PROMPTED
            else:
                # Encourage explicit tool use in system prompt
                try:
                    effective_system_prompt = (effective_system_prompt or "") + (
                        "\n\nUse the provided tool to produce the final structured result. "
                        "Return only the tool's outputs; do not reply with free text."
                    )
                except Exception:
                    pass

        # Wrap and coerce tools into pydantic-ai Tools, while recording calls
        coerced_tools, tool_call_log = self._wrap_tools_for_recording(effective_tools)

        # Create agent configuration
        agent_config = {
            "model": self._get_model(),
            "system_prompt": effective_system_prompt,
            "tools": coerced_tools,
        }
        if model_settings:
            agent_config["model_settings"] = dict(model_settings)

        # Add structured output for native mode
        if output_mode == StructuredOutputMode.NATIVE:
            result_type = adapter.get_result_model()
            agent_config["output_type"] = result_type

        # Add retry configuration for pydantic-ai
        if hasattr(self._retry_handler, "create_wait_retry_after"):
            # Custom retry-after handler for rate limits
            def wait_retry_after_handler(attempt_context):
                """Handle retry-after delays in pydantic-ai."""
                exception = attempt_context.outcome.exception()
                if exception:
                    retry_after = self._retry_handler.create_wait_retry_after(exception)
                    return retry_after
                return None

            agent_config["retries"] = self._retry_handler.config.max_retries

        # Create cache key
        cache_key = str(
            hash(
                (
                    adapter.__class__.__name__,
                    adapter.signature.__class__.__name__,
                    output_mode.value,
                    effective_system_prompt,
                    tuple(str(t) for t in effective_tools),
                    tuple(sorted((model_settings or {}).items())),
                )
            )
        )

        if cache_key not in self._agents:
            self._agents[cache_key] = Agent(**agent_config)
            # Attach a per-agent tool call log for this cached agent instance
            try:
                self._agents[cache_key]._logillm_tool_log = tool_call_log
            except Exception:
                pass
            logger.debug(
                "Adapter-integrated agent created",
                cache_key=cache_key,
                output_mode=output_mode.value,
                tools_count=len(effective_tools),
                retry_enabled=True,
                max_retries=self._retry_handler.config.max_retries,
            )

        return self._agents[cache_key]

    def _collect_multimodal_parts(self, inputs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        """Collect multimodal content parts for pydantic-ai and sanitize inputs for prompting.

        Returns (attachments, sanitized_inputs) where attachments is a list of
        pydantic-ai content parts (e.g., ImageUrl, BinaryContent) and sanitized_inputs
        replaces binary content with placeholders or URLs.
        """
        try:
            from pydantic_ai import (
                AudioUrl as _AudioUrl,
            )
            from pydantic_ai import (
                BinaryContent as _BinaryContent,
            )
            from pydantic_ai import (
                ImageUrl as _ImageUrl,
            )
        except Exception:
            # If pydantic-ai doesn't expose these, return inputs unchanged
            return [], dict(inputs or {})

        attachments: list[Any] = []
        sanitized: dict[str, Any] = {}

        from ..core.adapters.types.models import (
            AudioInput as _AudioInput,
        )
        from ..core.adapters.types.models import (
            ImageInput as _ImageInput,
        )

        for k, v in (inputs or {}).items():
            try:
                # Image
                if isinstance(v, _ImageInput):
                    if v.url:
                        attachments.append(_ImageUrl(url=v.url))
                        sanitized[k] = v.url
                    elif v.data:
                        mt = v.media_type or "image/png"
                        attachments.append(_BinaryContent(data=v.data, media_type=mt))
                        sanitized[k] = f"[[image bytes: {mt}]]"
                    else:
                        sanitized[k] = "[[image missing]]"
                    continue
                # Audio
                if isinstance(v, _AudioInput):
                    if v.url:
                        attachments.append(_AudioUrl(url=v.url))
                        sanitized[k] = v.url
                    elif v.data:
                        mt = v.media_type or "audio/mpeg"
                        attachments.append(_BinaryContent(data=v.data, media_type=mt))
                        sanitized[k] = f"[[audio bytes: {mt}]]"
                    else:
                        sanitized[k] = "[[audio missing]]"
                    continue
            except Exception:
                # Fallback to raw value on any error
                sanitized[k] = v
                continue

            sanitized[k] = v

        return attachments, sanitized

    def _wrap_tools_for_recording(self, tools: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
        """Wrap provided tools so that invocations are recorded.

        Returns coerced pydantic-ai Tool list and a shared log list.
        """
        from pydantic_ai.tools import Tool as _PAITool  # local import

        coerced: list[Any] = []
        call_log: list[dict[str, Any]] = []

        def _wrap_callable(name: str, fn: Any):
            async def _awaiter(value):  # helper to await coroutines
                return await value

            def _log_and_call(*args: Any, **kwargs: Any):
                entry = {"name": name, "args": dict(kwargs)}
                try:
                    res = fn(*args, **kwargs)
                    # Support async tool functions transparently
                    if hasattr(res, "__await__"):
                        # Return an awaitable that records the result after awaiting
                        async def _await_and_record():
                            try:
                                out = await res  # type: ignore[misc]
                                try:
                                    entry["result"] = (
                                        out
                                        if isinstance(out, (str, int, float, bool, dict, list))
                                        else str(out)
                                    )
                                except Exception:
                                    entry["result"] = str(out)
                            except Exception as e:  # noqa: BLE001
                                entry["error"] = str(e)
                                raise
                            finally:
                                call_log.append(entry)
                            return out

                        return _await_and_record()
                    else:
                        try:
                            entry["result"] = (
                                res
                                if isinstance(res, (str, int, float, bool, dict, list))
                                else str(res)
                            )
                        except Exception:
                            entry["result"] = str(res)
                        return res
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                    raise
                finally:
                    # Append entry only for sync path; async path appends after awaiting
                    if "result" in entry or "error" in entry:
                        call_log.append(entry)

            _log_and_call.__name__ = name
            try:
                _log_and_call.__doc__ = fn.__doc__
            except Exception:
                pass
            return _log_and_call

        for t in tools or []:
            try:
                # Our Tool adapter type
                from ..core.adapters.types.tool import Tool as _LogiTool

                if isinstance(t, _LogiTool):
                    wrapped = _wrap_callable(t.name, t.func)
                    ptool = _PAITool(wrapped)
                    try:
                        ptool._logillm_wrapped_fn = wrapped
                        ptool._logillm_call_log = call_log
                    except Exception:
                        pass
                    coerced.append(ptool)
                    continue
            except Exception:
                pass

            # pydantic-ai Tool (cannot easily unwrap) -> keep as-is (no recording)
            try:
                from pydantic_ai.tools import Tool as _PToolClass

                if isinstance(t, _PToolClass):
                    coerced.append(t)
                    continue
            except Exception:
                pass

            # Plain callable -> wrap and coerce
            if callable(t):
                name = getattr(t, "__name__", t.__class__.__name__)
                wrapped = _wrap_callable(name, t)
                ptool = _PAITool(wrapped)
                try:
                    ptool._logillm_wrapped_fn = wrapped
                    ptool._logillm_call_log = call_log
                except Exception:
                    pass
                coerced.append(ptool)
            else:
                # Unknown type; pass through unmodified
                coerced.append(t)

        return coerced, call_log

    def get_agent(
        self,
        signature: type[Signature],
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        **agent_kwargs: Any,
    ) -> Agent:
        """
        Get or create a pydantic-ai agent for the given signature.

        DEPRECATED: Use get_adapter() and _get_agent_with_adapter() for better integration.

        Args:
            signature: LogiLLM signature class
            system_prompt: System prompt override
            tools: Tools to provide to the agent
            **agent_kwargs: Additional agent configuration

        Returns:
            Configured pydantic-ai Agent
        """
        logger.warning(
            "get_agent is deprecated, use get_adapter() and _get_agent_with_adapter() instead",
            signature=_get_signature_name(signature),
        )

        # Create cache key
        cache_key = (
            _get_signature_name(signature),
            system_prompt,
            tuple(sorted(agent_kwargs.items())),
            tuple(str(t) for t in (tools or [])),
        )
        cache_key_str = str(hash(cache_key))

        if cache_key_str not in self._agents:
            # Create result type from signature output fields
            result_type = self._create_result_type(signature)

            # Create agent
            agent = Agent(
                model=self._get_model(),
                output_type=result_type,
                system_prompt=system_prompt or self._build_system_prompt(signature),
                tools=tools or [],  # Ensure tools is a list
                **agent_kwargs,
            )

            self._agents[cache_key_str] = agent
            logger.debug(
                "Legacy agent created and cached",
                signature=_get_signature_name(signature),
                cache_key=cache_key_str,
                result_type=result_type.__name__
                if hasattr(result_type, "__name__")
                else str(result_type),
            )

        return self._agents[cache_key_str]

    def _create_result_type(self, signature: type[Signature]) -> type[BaseModel]:
        """
        Create a pydantic result type from signature output fields.

        Args:
            signature: LogiLLM signature

        Returns:
            Pydantic model class for results
        """
        # Create signature instance to analyze fields
        sig_instance = signature() if isinstance(signature, type) else signature
        output_fields = sig_instance.get_output_fields()

        if not output_fields:
            # No output fields, use a simple response wrapper
            class SimpleResponse(BaseModel):
                response: str

            return SimpleResponse

        # Build field definitions for Pydantic model
        field_definitions = {}
        annotations = {}

        for field_name, field_info in output_fields.items():
            field_type = field_info["type"]
            annotations[field_name] = field_type

            # Create field with description and default
            from pydantic import Field

            field_definitions[field_name] = Field(
                description=field_info.get("description"),
                default=field_info.get("default") if not field_info.get("required", True) else ...,
            )

        # Create dynamic result class
        class_name = f"{_get_signature_name(signature)}Result"
        from typing import cast

        result_class = type(
            class_name, (BaseModel,), {"__annotations__": annotations, **field_definitions}
        )

        return cast(type[BaseModel], result_class)

    def _build_system_prompt(self, signature: type[Signature]) -> str:
        """
        Build system prompt from signature.

        Args:
            signature: LogiLLM signature

        Returns:
            System prompt string
        """
        sig_instance = signature() if isinstance(signature, type) else signature

        # Start with signature instructions if available
        prompt_parts = []

        if sig_instance.instructions:
            prompt_parts.append(sig_instance.instructions)

        # Add field descriptions
        input_fields = sig_instance.get_input_fields()
        output_fields = sig_instance.get_output_fields()

        if input_fields:
            prompt_parts.append("\nInput fields:")
            for field_name, field_info in input_fields.items():
                description = field_info.get("description", "")
                required = field_info.get("required", True)
                req_str = " (required)" if required else " (optional)"
                prompt_parts.append(f"- {field_name}: {description}{req_str}")

        if output_fields:
            prompt_parts.append("\nOutput fields:")
            for field_name, field_info in output_fields.items():
                description = field_info.get("description", "")
                prompt_parts.append(f"- {field_name}: {description}")

        prompt_parts.append("\nProvide your response in the specified output format.")

        return "\n".join(prompt_parts)

    async def _async_predict(
        self,
        signature: type[Signature],
        inputs: dict[str, FieldValue] | None = None,
        adapter: BaseAdapter | None = None,
        adapter_format: AdapterFormat | None = None,
        output_mode: StructuredOutputMode | None = None,
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        stream: bool = False,
        generation_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Prediction | AsyncIterator[Prediction]:
        """
        Execute prediction using the signature with adapter integration.

        Args:
            signature: LogiLLM signature class
            inputs: Input values
            adapter: Adapter to use (auto-created if not provided)
            adapter_format: Format for adapter (if auto-creating)
            output_mode: Structured output mode to use
            system_prompt: System prompt override
            tools: Tools to provide
            stream: Whether to stream responses
            **kwargs: Additional execution parameters

        Returns:
            Prediction result or async iterator for streaming
        """
        from datetime import datetime, timezone

        start_time = datetime.now(timezone.utc)

        # If inputs not provided, collect from kwargs
        if inputs is None:
            # Extract inputs from kwargs that match signature fields
            # Handle both class and instance
            if isinstance(signature, type):
                sig_instance = signature()
            else:
                sig_instance = signature
            input_fields = sig_instance.get_input_fields()
            inputs = {}
            for field_name in input_fields:
                if field_name in kwargs:
                    inputs[field_name] = kwargs.pop(field_name)

        # Get or create adapter
        if adapter is None:
            adapter = self.get_adapter(signature=signature, adapter_format=adapter_format)

        # Validate inputs using adapter
        try:
            validated_inputs = adapter.validate_inputs(inputs)
        except Exception as e:
            logger.error("Input validation failed", error=str(e), inputs=inputs)
            return Prediction(
                success=False,
                error=f"Input validation failed: {e}",
                trace=ExecutionTrace(
                    module_name=self.__class__.__name__,
                    signature_name=_get_signature_name(signature),
                    start_time=start_time,
                    state=ModuleState.FAILED,
                    inputs=inputs,
                    error=str(e),
                ),
            )

        # Select output mode with telemetry info
        selected_output_mode, mode_reason, limit_clamps = self._select_output_mode_info(
            adapter, output_mode, streaming=False
        )

        # Build effective system prompt (consider override)
        try:
            effective_system_prompt = system_prompt or adapter.get_system_prompt()
        except Exception:
            effective_system_prompt = system_prompt  # may be None; cache key handles None

        # Get agent with adapter integration
        # Don't pass kwargs to agent creation - they're for the signature
        # Map generation params to model settings (provider-agnostic with light normalization)
        model_settings = self._normalize_model_settings(generation_params)

        agent = self._get_agent_with_adapter(
            adapter=adapter,
            output_mode=selected_output_mode,
            system_prompt=effective_system_prompt,
            tools=tools,
            model_settings=model_settings,
        )

        # Build message using adapter with sanitized multimodal placeholders
        attachments, sanitized_inputs = self._collect_multimodal_parts(validated_inputs)
        message = adapter.format_user_prompt(sanitized_inputs)
        content = [message, *attachments] if attachments else message

        # Cache handling (non-streaming only)
        effective_cache = self.cache_enabled and (
            kwargs.pop("use_cache", None) if "use_cache" in kwargs else True
        )
        cache_key: str | None = None
        if not stream and effective_cache:
            cache_key = self._build_cache_key(
                signature=signature,
                adapter=adapter,
                inputs=validated_inputs,
                generation_params=generation_params,
                system_prompt=effective_system_prompt,
            )
            if cache_key in self._prediction_cache:
                cached = self._clone_prediction(self._prediction_cache[cache_key])
                cached.metadata = cached.metadata or {}
                cached.metadata.update(
                    {
                        "cache_enabled": True,
                        "cache": {"hit": True, "key": cache_key},
                    }
                )
                return cached

        try:
            if stream:
                return self._predict_stream(
                    agent,
                    content,
                    signature,
                    validated_inputs,
                    adapter,
                    start_time,
                    generation_params=generation_params,
                    mode_info=(selected_output_mode, mode_reason, limit_clamps),
                )
            else:
                try:
                    pred = await self._predict_single(
                        agent,
                        content,
                        signature,
                        validated_inputs,
                        adapter,
                        start_time,
                        generation_params=generation_params,
                    )
                except Exception as e:
                    msg = str(e)
                    # Graceful fallback when tool-argument validation or required-field errors occur.
                    # This commonly happens when models do not actually emit a tool call with all fields.
                    if (
                        "Tool argument validation failed" in msg
                        or "Required output field" in msg
                        or "validation failed" in msg.lower()
                    ) and selected_output_mode == StructuredOutputMode.TOOL:
                        try:
                            from ..core.adapters.factory import AdapterFactory as _AF
                            from ..core.types import AdapterFormat as _AFmt

                            # Build a JSON adapter for robust text parsing
                            fallback_adapter = _AF.create(
                                signature=signature() if isinstance(signature, type) else signature,
                                adapter_format=_AFmt.JSON,
                            )
                            # Force PROMPTED mode (no tools) and re-run once
                            fallback_agent = self._get_agent_with_adapter(
                                adapter=fallback_adapter,
                                output_mode=StructuredOutputMode.PROMPTED,
                                system_prompt=fallback_adapter.get_system_prompt(),
                                tools=[],
                                model_settings=self._normalize_model_settings(generation_params),
                            )
                            fb_attachments, fb_inputs = self._collect_multimodal_parts(
                                validated_inputs
                            )
                            fb_message = fallback_adapter.format_user_prompt(fb_inputs)
                            fb_content = (
                                [fb_message, *fb_attachments] if fb_attachments else fb_message
                            )
                            pred = await self._predict_single(
                                fallback_agent,
                                fb_content,
                                signature,
                                validated_inputs,
                                fallback_adapter,
                                start_time,
                                generation_params=generation_params,
                            )
                            # Annotate fallback metadata
                            pred.metadata = pred.metadata or {}
                            pred.metadata.update(
                                {
                                    "fallback": "tool_to_prompted",
                                    "fallback_reason": "tool_args_validation",
                                    "original_adapter": adapter.__class__.__name__,
                                }
                            )
                        except Exception:
                            # If fallback fails, re-raise original
                            raise
                    else:
                        raise
                # Attach mode metadata
                if pred.metadata is None:
                    pred.metadata = {}
                pred.metadata.update(
                    {
                        "output_mode": selected_output_mode.value,
                        "mode_reason": mode_reason,
                        "limit_clamps": limit_clamps,
                        "provider": self.provider_type.value,
                        "model": self.model,
                        "adapter_name": adapter.__class__.__name__,
                        "adapter_format": adapter.adapter_format.value,
                    }
                )
                # Record cache metadata and store if enabled and successful
                if effective_cache:
                    pred.metadata["cache_enabled"] = True
                    pred.metadata["cache"] = {"hit": False, "key": cache_key}
                    if pred.success and cache_key:
                        self._prediction_cache[cache_key] = self._clone_prediction(pred)
                else:
                    pred.metadata["cache_enabled"] = False

                # Record simple mutation telemetry
                mutations: list[dict[str, Any]] = []
                if generation_params:
                    mutations.append(
                        {
                            "type": "ChangeHyperparameters",
                            "keys": sorted(generation_params.keys()),
                        }
                    )
                if adapter_format is not None and adapter_format != self.default_adapter_format:
                    mutations.append(
                        {
                            "type": "ChangeAdapterFormat",
                            "from": self.default_adapter_format.value,
                            "to": adapter_format.value,
                        }
                    )
                if selected_output_mode != self.default_output_mode:
                    mutations.append(
                        {
                            "type": "ChangeStructuredMode",
                            "from": self.default_output_mode.value,
                            "to": selected_output_mode.value,
                            "reason": mode_reason,
                        }
                    )
                if mutations:
                    pred.metadata["mutations"] = mutations
                if generation_params:
                    pred.metadata.setdefault("generation_params", {})
                    pred.metadata["generation_params"].update(generation_params)
                return pred

        except Exception as e:
            logger.error(
                "Prediction failed", error=str(e), signature=_get_signature_name(signature)
            )
            return await self._handle_prediction_error(e, signature, validated_inputs, start_time)

    def _build_cache_key(
        self,
        signature: type[Signature] | Signature,
        adapter: BaseAdapter,
        inputs: dict[str, FieldValue],
        generation_params: dict[str, Any] | None,
        *,
        system_prompt: str | None = None,
    ) -> str:
        import json

        sig_name = _get_signature_name(signature)
        instr = None
        try:
            sig_inst = signature() if isinstance(signature, type) else signature
            instr = getattr(sig_inst, "instructions", None)
        except Exception:
            instr = None
        # Hash the effective system prompt to capture instruction/schema changes
        sp_hash: str | None = None
        try:
            if system_prompt:
                sp_hash = str(hash(system_prompt))
            else:
                # Fallback to adapter-computed system prompt
                try:
                    sp_hash = str(hash(adapter.get_system_prompt()))
                except Exception:
                    sp_hash = None
        except Exception:
            sp_hash = None

        key_obj = {
            "provider": self.provider_type.value,
            "model": self.model,
            "signature": sig_name,
            # Keep legacy instructions field for compatibility, but prefer sp_hash
            "instructions": instr,
            "system_prompt_hash": sp_hash,
            "adapter_format": adapter.adapter_format.value,
            "inputs": inputs,
            "gen_params": {
                k: (generation_params or {}).get(k)
                for k in ("temperature", "top_p", "max_tokens", "seed", "max_output_tokens")
            },
        }
        try:
            return str(hash(json.dumps(key_obj, sort_keys=True, default=str)))
        except Exception:
            # Fallback to a less strict key
            return str(
                hash(
                    (
                        sig_name,
                        self.model,
                        adapter.adapter_format.value,
                        tuple(sorted((inputs or {}).items())),
                        sp_hash,
                    )
                )
            )

    def _clone_prediction(self, pred: Prediction) -> Prediction:
        return Prediction(
            outputs=dict(pred.outputs or {}),
            success=pred.success,
            error=pred.error,
            usage=pred.usage,
            trace=pred.trace,
            metadata=dict(pred.metadata or {}),
            agent_result=None,
        )

    async def stream(
        self,
        signature: type[Signature] | str,
        inputs: dict[str, FieldValue] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Prediction]:
        """
        Stream prediction results with enhanced streaming support.

        This method provides advanced streaming capabilities including progressive
        validation, error recovery, and adaptive buffering.

        Args:
            signature: LogiLLM signature or string
            inputs: Input values
            **kwargs: Additional arguments including:
                - enable_progressive_validation: Real-time validation
                - enable_error_recovery: Error recovery during streaming
                - stream_id: Custom stream identifier
                - buffer_size_limit: Maximum buffer size

        Returns:
            Async iterator of predictions with enhanced streaming features
        """
        # Handle string signature conversion
        if isinstance(signature, str):
            # This would need signature registry lookup in a full implementation
            raise ValueError(f"String signature lookup not implemented: {signature}")

        # Extract streaming-specific kwargs
        {
            "enable_progressive_validation": kwargs.pop("enable_progressive_validation", None),
            "enable_error_recovery": kwargs.pop("enable_error_recovery", None),
            "stream_id": kwargs.pop("stream_id", None),
            "buffer_size_limit": kwargs.pop("buffer_size_limit", None),
            "validation_interval_chunks": kwargs.pop("validation_interval_chunks", None),
        }

        # We need to prepare the inputs and agent similar to _async_predict
        # but call _predict_stream directly to avoid the coroutine wrapper

        # Handle inputs
        if not inputs:
            inputs = {}

        # Always check kwargs for input fields, even if inputs was provided
        if isinstance(signature, type):
            sig_instance = signature()
        else:
            sig_instance = signature
            signature = type(signature)

        input_fields = sig_instance.get_input_fields()

        # Move ALL kwargs that match input fields to inputs
        for field_name in input_fields:
            if field_name in kwargs:
                inputs[field_name] = kwargs.pop(field_name)

        # Validate inputs
        sig_instance = signature() if isinstance(signature, type) else signature
        validated_inputs = sig_instance.validate_inputs(**inputs)

        # Get or create adapter
        adapter_format = kwargs.pop("adapter_format", self.default_adapter_format)
        adapter = self.get_adapter(signature, adapter_format)

        # Get output mode + telemetry for streaming (may clamp)
        output_mode = kwargs.pop("output_mode", self.default_output_mode)
        selected_output_mode, mode_reason, limit_clamps = self._select_output_mode_info(
            adapter, output_mode, streaming=True
        )

        # Get agent with adapter integration
        # Don't pass remaining kwargs as they might be signature fields
        agent = self._get_agent_with_adapter(
            adapter=adapter,
            output_mode=selected_output_mode,
            system_prompt=kwargs.pop("system_prompt", None),
            tools=kwargs.pop("tools", None),
        )

        # Build message using adapter with sanitized multimodal placeholders
        attachments, sanitized_inputs = self._collect_multimodal_parts(validated_inputs)
        message = adapter.format_user_prompt(sanitized_inputs)

        # Call _predict_stream directly to get the async generator
        from datetime import datetime, timezone

        start_time = datetime.now(timezone.utc)
        # Pass multimodal content parts if present
        content = [message, *attachments] if attachments else message
        async for prediction in self._predict_stream(
            agent,
            content,
            signature,
            validated_inputs,
            adapter,
            start_time,
            generation_params=kwargs.pop("generation_params", None),
            mode_info=(selected_output_mode, mode_reason, limit_clamps),
        ):
            # Attach mode and generation params metadata
            if prediction.metadata is None:
                prediction.metadata = {}
            prediction.metadata.update(
                {
                    "output_mode": selected_output_mode.value,
                    "mode_reason": mode_reason,
                    "limit_clamps": limit_clamps,
                }
            )
            yield prediction

    # Alias for backward compatibility - tests expect predict_stream
    predict_stream = stream

    def predict_sync(
        self, signature: type[Signature], inputs: dict[str, FieldValue] | None = None, **kwargs: Any
    ) -> Prediction:
        """
        Synchronous version of predict for backwards compatibility.

        Args:
            signature: LogiLLM signature class
            inputs: Input values matching signature input fields
            **kwargs: Additional arguments passed to predict

        Returns:
            Prediction result
        """
        import asyncio

        # Handle kwargs as inputs for backward compatibility
        if not inputs:
            # Extract signature input fields from kwargs
            # Handle both class and instance
            if isinstance(signature, type):
                sig_instance = signature()
            else:
                sig_instance = signature
                signature = type(signature)  # Get the class for later use
            input_fields = sig_instance.get_input_fields()
            inputs = {}
            # Move any kwarg that matches an input field to inputs
            for field_name in input_fields:
                if field_name in kwargs:
                    inputs[field_name] = kwargs.pop(field_name)

        # Get or create event loop
        try:
            loop = asyncio.get_running_loop()
            # We're already in an async context, can't use sync version
            raise RuntimeError(
                "predict_sync cannot be called from an async context. Use await predict() instead."
            )
        except RuntimeError:
            # No running loop, we can create one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(
                    self._async_predict(signature=signature, inputs=inputs, **kwargs)
                )
            finally:
                loop.close()

    # For backward compatibility, alias predict to predict_sync if available
    # This allows tests to call provider.predict() in sync context
    def predict(self, *args, **kwargs):
        """
        Smart predict that handles both sync and async contexts.

        This wrapper automatically uses predict_sync in synchronous contexts
        and the async version in async contexts for backward compatibility.
        """
        import asyncio

        # Check if we're in an async context
        try:
            asyncio.get_running_loop()
            # We're in async context, return the coroutine
            return self._async_predict(*args, **kwargs)
        except RuntimeError:
            # We're in sync context, use predict_sync
            return self.predict_sync(*args, **kwargs)

    async def _predict_single(
        self,
        agent: Agent,
        message: Any,
        signature: type[Signature],
        inputs: dict[str, FieldValue],
        adapter: BaseAdapter,
        start_time: datetime,
        *,
        generation_params: dict[str, Any] | None = None,
    ) -> Prediction:
        """Execute single prediction with retry logic."""

        async def _run_agent_with_retry():
            """Inner function to run agent with tenacity retry logic."""
            try:
                # Run agent (do not pass raw generation params; handled by model settings)
                result = await agent.run(message)
                return result
            except Exception as e:
                # Check if we should convert to ModelRetry for pydantic-ai
                if self._should_retry_exception(e):
                    # Calculate retry-after delay if applicable
                    retry_delay = self._retry_handler.create_wait_retry_after(e)
                    if retry_delay:
                        # Use pydantic-ai's retry mechanism (without delay kw for compatibility)
                        from pydantic_ai.exceptions import ModelRetry

                        raise ModelRetry(f"Rate limited: {str(e)}") from e
                    else:
                        # Use standard retry conversion
                        raise RetryHandler.convert_to_model_retry(e) from e
                else:
                    # Don't retry, re-raise original exception
                    raise

        try:
            # Execute with retry logic directly
            result = await self._retry_handler.wrap_operation(_run_agent_with_retry, "agent_run")()

            # Parse result using adapter - pydantic-ai uses .output not .data
            raw_payload = result.output if hasattr(result, "output") else result
            prediction = adapter.parse_result(raw_payload, result)

            # If initial parse failed, attempt a minimal auto-repair by forcing
            # a JSON adapter parse on the same payload when possible. This does
            # not incur an extra model call and aims to salvage JSON embedded
            # in conversational outputs.
            if not prediction.success:
                try:
                    from ..core.adapters.factory import AdapterFactory
                    from ..core.types import AdapterFormat as _AF

                    # Only attempt when payload is textual or dict-like
                    if isinstance(raw_payload, (str, dict)):
                        json_adapter = AdapterFactory.create(
                            signature=signature() if isinstance(signature, type) else signature,
                            adapter_format=_AF.JSON,
                        )
                        repaired = json_adapter.parse_result(raw_payload, result)
                        if repaired and repaired.success:
                            # Merge minimal repair metadata
                            repaired.metadata = repaired.metadata or {}
                            repaired.metadata.update(
                                {
                                    "repair_attempts": 1,
                                    "repair_strategy": "forced_json_parse",
                                    "repaired_from_adapter": adapter.__class__.__name__,
                                }
                            )
                            prediction = repaired
                except Exception:
                    # Swallow repair errors; original prediction will carry failure
                    pass

            # Calculate usage
            usage = self._calculate_usage(result)

            # Update prediction with provider-specific data
            prediction.usage = usage
            prediction.agent_result = result

            # Attach recorded tool calls, if any
            try:
                tool_log = getattr(agent, "_logillm_tool_log", None)
            except Exception:
                tool_log = None
            if tool_log:
                # If signature expects a ToolCalls output, populate it; otherwise metadata
                try:
                    from ..core.adapters.types.tool import ToolCalls as _ToolCalls

                    out_fields = adapter.signature.get_output_fields()
                    target_field: str | None = None
                    for fname, spec in out_fields.items():
                        if spec.get("type") is _ToolCalls:
                            target_field = fname
                            break
                    if target_field:
                        try:
                            prediction.outputs[target_field] = _ToolCalls(calls=list(tool_log))
                        except Exception:
                            prediction.metadata = prediction.metadata or {}
                            prediction.metadata["tool_calls"] = list(tool_log)
                    else:
                        prediction.metadata = prediction.metadata or {}
                        prediction.metadata["tool_calls"] = list(tool_log)
                except Exception:
                    # Fallback to metadata if anything goes wrong
                    prediction.metadata = prediction.metadata or {}
                    try:
                        prediction.metadata["tool_calls"] = list(tool_log) if tool_log else []
                    except Exception:
                        pass

            # Build trace if not already present
            if not prediction.trace:
                prediction.trace = ExecutionTrace(
                    module_name=self.__class__.__name__,
                    signature_name=_get_signature_name(signature),
                    start_time=start_time,
                    end_time=datetime.now(timezone.utc),
                    state=ModuleState.COMPLETED,
                    success=True,
                    inputs=inputs,
                    outputs=prediction.outputs,
                    usage=usage,
                )

            return prediction

        except Exception as e:
            return await self._handle_prediction_error(e, signature, inputs, start_time)

    async def _predict_stream(
        self,
        agent: Agent,
        message: str | list[Any],
        signature: type[Signature],
        inputs: dict[str, FieldValue],
        adapter: BaseAdapter,
        start_time: datetime,
        *,
        generation_params: dict[str, Any] | None = None,
        mode_info: tuple[StructuredOutputMode, str, dict[str, Any]] | None = None,
    ) -> AsyncIterator[Prediction]:
        """Execute streaming prediction with enhanced streaming handler."""

        logger.debug(
            "Starting enhanced streaming prediction",
            signature=_get_signature_name(signature),
            message_length=len(message),
            adapter=adapter.__class__.__name__,
        )

        # Determine if this is text-only (exactly one string output field)
        sig_instance = signature() if isinstance(signature, type) else signature
        output_fields = sig_instance.get_output_fields()
        only_field_name: str | None = None
        is_text_only = False
        if len(output_fields) == 1:
            only_field_name = next(iter(output_fields.keys()))
            try:
                only_field_info = next(iter(output_fields.values()))
                is_text_only = only_field_info.get("type") is str
            except Exception:
                is_text_only = False

        try:
            # For text-only, we need a different agent with str output type
            if is_text_only:
                # Create a text-only agent for pure text streaming
                # Use the adapter's system prompt for consistency
                text_agent_kwargs = {
                    "model": self._get_model(),
                    "output_type": str,  # Use str for text streaming
                    "system_prompt": adapter.get_system_prompt(),
                }
                if generation_params:
                    text_agent_kwargs["model_settings"] = self._normalize_model_settings(
                        generation_params
                    )
                text_agent = Agent(**text_agent_kwargs)
                stream_context = text_agent.run_stream(message)
            else:
                stream_context = agent.run_stream(message)

            # Start streaming with pydantic-ai - need to use as context manager
            async with stream_context as stream_result:
                # Use a monotonic timestamp for uniqueness
                stream_id = f"stream_{id(agent)}_{int(start_time.timestamp())}"

                if is_text_only:
                    # For text-only signatures, stream text directly
                    accumulated_content = ""
                    previous_accumulated = ""
                    chunk_count = 0

                    async for chunk_text in stream_result.stream_output():
                        chunk_count += 1
                        # stream_output returns accumulated text; compute delta for convenience
                        delta_text = (
                            chunk_text[len(previous_accumulated) :]
                            if chunk_text and previous_accumulated is not None
                            else chunk_text
                        )
                        previous_accumulated = chunk_text
                        accumulated_content = chunk_text

                        # Create prediction and mark partial content via metadata
                        prediction = Prediction(
                            success=True,
                            outputs={
                                (only_field_name or "response"): accumulated_content,
                                "content": delta_text or "",
                                "delta": delta_text or "",
                                "is_complete": False,
                            },
                            metadata={
                                "provider": self.provider_type.value,
                                "model": self.model,
                                "stream_id": stream_id,
                                "chunk_count": chunk_count,
                                "is_partial": True,
                                "is_complete": False,
                                "content_preview": chunk_text[:200] if chunk_text else None,
                            },
                        )
                        yield prediction

                    # Create final prediction with accumulated content
                    final_prediction = Prediction(
                        success=True,
                        outputs={
                            (only_field_name or "response"): accumulated_content,
                            "content": accumulated_content,
                            "delta": "",
                            "is_complete": True,
                        },
                        metadata={
                            "provider": self.provider_type.value,
                            "model": self.model,
                            "stream_id": stream_id,
                            "total_chunks": chunk_count,
                            "is_final": True,
                        },
                    )
                    # Attach mode and generation params metadata
                    if mode_info:
                        _mode, _reason, _clamps = mode_info
                        final_prediction.metadata.update(
                            {
                                "output_mode": _mode.value,
                                "mode_reason": _reason,
                                "limit_clamps": _clamps,
                            }
                        )
                    if generation_params:
                        final_prediction.metadata.setdefault("generation_params", {})
                        final_prediction.metadata["generation_params"].update(generation_params)
                    final_prediction.metadata.update(
                        {
                            "is_complete": True,
                            "content_preview": accumulated_content[:200]
                            if accumulated_content
                            else None,
                        }
                    )

                    # Get usage from the stream result
                    try:
                        usage = stream_result.usage()
                        if usage:
                            from ..core.types import Usage

                            final_prediction.usage = Usage(
                                prompt_tokens=usage.input_tokens
                                if hasattr(usage, "input_tokens")
                                else 0,
                                completion_tokens=usage.output_tokens
                                if hasattr(usage, "output_tokens")
                                else 0,
                                total_tokens=usage.total_tokens
                                if hasattr(usage, "total_tokens")
                                else 0,
                            )
                    except Exception:
                        pass  # Usage may not be available yet

                    yield final_prediction
                else:
                    # For structured output, use enhanced handler
                    # which can handle tool calls and structured data
                    async for prediction in self._streaming_handler.stream_prediction(
                        streamed_result=stream_result,
                        signature=signature,
                        adapter=adapter,
                        inputs=inputs,
                        stream_id=stream_id,
                    ):
                        # Add provider-specific metadata
                        if prediction.metadata is None:
                            prediction.metadata = {}

                        prediction.metadata.update(
                            {
                                "provider": self.provider_type.value,
                                "model": self.model,
                                "enhanced_streaming": True,
                                "stream_id": stream_id,
                            }
                        )

                        # For structured output, mark is_complete in metadata if not set
                        if prediction.metadata is None:
                            prediction.metadata = {}
                        prediction.metadata.setdefault("is_complete", False)

                        # Attach mode/generation param metadata
                        if mode_info:
                            _mode, _reason, _clamps = mode_info
                            prediction.metadata.update(
                                {
                                    "output_mode": _mode.value,
                                    "mode_reason": _reason,
                                    "limit_clamps": _clamps,
                                }
                            )
                        if generation_params:
                            prediction.metadata.setdefault("generation_params", {})
                            prediction.metadata["generation_params"].update(generation_params)

                        yield prediction

        except Exception as e:
            logger.error(
                "Enhanced streaming prediction failed",
                error=str(e),
                signature=_get_signature_name(signature),
                provider=self.provider_type.value,
            )

            error_prediction = await self._handle_prediction_error(e, signature, inputs, start_time)
            yield error_prediction

    def _build_message(self, inputs: dict[str, FieldValue], signature_instance: Signature) -> str:
        """
        Build message from inputs (deprecated - use adapters instead).

        Args:
            inputs: Validated input values
            signature_instance: Signature instance

        Returns:
            Message string for the agent
        """
        logger.warning(
            "_build_message is deprecated, use adapters for message formatting",
            signature=signature_instance.__class__.__name__,
        )

        if not inputs:
            return "Please provide a response."

        if len(inputs) == 1:
            # Single input - use value directly
            return str(list(inputs.values())[0])

        # Multiple inputs - format as structured text
        message_parts = []
        input_fields = signature_instance.get_input_fields()

        for field_name, value in inputs.items():
            field_info = input_fields.get(field_name, {})
            description = field_info.get("description", field_name)
            message_parts.append(f"{description}: {value}")

        return "\n".join(message_parts)

    def _extract_outputs(
        self, result: Any, signature: type[Signature], partial: bool = False
    ) -> dict[str, FieldValue]:
        """
        Extract outputs from pydantic-ai result (deprecated - use adapters instead).

        Args:
            result: Pydantic-ai result
            signature: LogiLLM signature
            partial: Whether this is a partial result

        Returns:
            Output dictionary
        """
        logger.warning(
            "_extract_outputs is deprecated, use adapters for result parsing",
            signature=_get_signature_name(signature),
        )

        if hasattr(result, "data"):
            # Standard pydantic-ai result
            data = (
                result.output
                if hasattr(result, "output")
                else result.data
                if hasattr(result, "data")
                else result
            )
            if isinstance(data, BaseModel):
                return data.model_dump()
            elif isinstance(data, dict):
                return data
            else:
                return {"response": str(data)}
        else:
            # Fallback - treat as simple response
            return {"response": str(result)}

    def _calculate_usage(self, result: Any) -> Usage:
        """
        Calculate usage from pydantic-ai result.

        Args:
            result: Pydantic-ai result

        Returns:
            Usage information
        """
        usage = Usage(model=self.model, provider=self.provider_type.value)

        if hasattr(result, "usage"):
            # In pydantic-ai, usage is a method, not a property
            ai_usage = result.usage() if callable(result.usage) else result.usage
            if ai_usage:
                # pydantic-ai uses input_tokens/output_tokens
                usage.prompt_tokens = getattr(ai_usage, "input_tokens", 0)
                usage.completion_tokens = getattr(ai_usage, "output_tokens", 0)
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

                # Calculate costs using model pricing
                model_info = self._get_model_info()
                if (
                    model_info
                    and "input_price_per_1m" in model_info
                    and "output_price_per_1m" in model_info
                ):
                    usage.prompt_cost = (usage.prompt_tokens / 1_000_000) * model_info[
                        "input_price_per_1m"
                    ]
                    usage.completion_cost = (usage.completion_tokens / 1_000_000) * model_info[
                        "output_price_per_1m"
                    ]
                    usage.total_cost = usage.prompt_cost + usage.completion_cost

        return usage

    async def _handle_prediction_error(
        self,
        error: Exception,
        signature: type[Signature],
        inputs: dict[str, FieldValue],
        start_time: float,
    ) -> Prediction:
        """Handle prediction errors and convert to LogiLLM exceptions."""
        error_msg = str(error)

        # Convert pydantic-ai errors to LogiLLM errors
        if "rate limit" in error_msg.lower() or "429" in error_msg:
            raise RateLimitError(
                f"Rate limit exceeded: {error_msg}",
                provider=self.provider_type.value,
                model=self.model,
            )
        elif "quota" in error_msg.lower() or "billing" in error_msg.lower():
            raise QuotaExceededError(
                f"Quota exceeded: {error_msg}", provider=self.provider_type.value, model=self.model
            )
        elif "token" in error_msg.lower() and "limit" in error_msg.lower():
            raise UsageLimitExceeded(
                f"Token limit exceeded: {error_msg}",
                provider=self.provider_type.value,
                model=self.model,
                limit_type="tokens",
            )
        else:
            # Generic provider error
            raise ProviderError(
                f"Prediction failed: {error_msg}",
                provider=self.provider_type.value,
                model=self.model,
            )

    @abstractmethod
    def _get_model_info(self) -> dict[str, Any] | None:
        """Get model information for usage calculation."""
        pass

    async def stream_with_accumulation(
        self, signature: type[Signature], inputs: dict[str, FieldValue], **kwargs: Any
    ) -> StreamedPrediction:
        """
        Stream predictions with automatic accumulation and progress tracking.

        This method provides a high-level interface for streaming that accumulates
        results and provides progress tracking without requiring manual iteration.

        Args:
            signature: LogiLLM signature class
            inputs: Input values
            **kwargs: Additional execution parameters

        Returns:
            StreamedPrediction with accumulated results and metadata
        """
        stream_id = kwargs.get(
            "stream_id", f"streamed_{id(signature)}_{int(datetime.now(timezone.utc).timestamp())}"
        )

        # Initialize streamed prediction
        streamed_pred = StreamedPrediction(
            stream_id=stream_id,
            signature_name=_get_signature_name(signature),
            start_time=datetime.now(timezone.utc),
        )

        logger.info(
            "Starting streaming with accumulation",
            stream_id=stream_id,
            signature=_get_signature_name(signature),
        )

        try:
            # Stream predictions and accumulate
            async for prediction in self.stream(signature=signature, inputs=inputs, **kwargs):
                streamed_pred.add_prediction(prediction)

                # Early termination if complete
                if prediction.metadata and prediction.metadata.get("is_final", False):
                    break

            logger.info(
                "Streaming with accumulation completed",
                stream_id=stream_id,
                total_predictions=streamed_pred.total_predictions,
                completion_percentage=streamed_pred.get_completion_percentage(),
            )

            return streamed_pred

        except Exception as e:
            logger.error("Streaming with accumulation failed", stream_id=stream_id, error=str(e))

            # Add error to streamed prediction
            error_prediction = Prediction(
                success=False, error=str(e), metadata={"stream_error": True}
            )
            streamed_pred.add_prediction(error_prediction)

            return streamed_pred

    def sync_predict(
        self, signature: type[Signature], inputs: dict[str, FieldValue], **kwargs: Any
    ) -> Prediction:
        """
        Synchronous prediction wrapper.

        Args:
            signature: LogiLLM signature class
            inputs: Input values
            **kwargs: Additional execution parameters

        Returns:
            Prediction result
        """
        return asyncio.run(self.predict(signature, inputs, **kwargs))

    def __repr__(self) -> str:
        """String representation of provider."""
        return f"{self.__class__.__name__}(provider={self.provider_type.value}, model={self.model})"


__all__ = ["BaseProvider"]
