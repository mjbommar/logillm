"""Predict module — the core execution engine.

Provides a consistent, hardened orchestration layer that turns a signature +
inputs into a provider request via an adapter, then parses the response back
into structured outputs. Predict centralizes:

- Signature-aware prompt formatting via adapters
- Provider calls with retry, streaming, and structured-output hints
- Optional tool/function calling handoff for capable providers
- Debug capture of full request/response payloads

Design notes:
- Input/output validation is handled by ``Module.__call__``. ``forward``
  receives inputs already validated unless validation is disabled.
- Adapters may provide provider-specific kwargs (e.g., response_format for
  structured outputs). Explicit call-time config takes precedence over
  adapter hints.
- Tools are optional. When provided, Predict passes OpenAI-style tool schemas
  to providers that support function calling, but does not execute tools —
  for agentic execution loops, use ``Avatar``.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..exceptions import ModuleError
from .adapters import Adapter, ChatAdapter, create_adapter
from .demos import Demo, DemoManager
from .modules import Module, Parameter
from .providers import Provider, get_provider
from .signatures import Signature, parse_signature_string
from .types import AdapterFormat, Configuration, Metadata, Prediction


class Predict(Module):
    """Core prediction module that orchestrates LLM calls.

    High-level flow:
    1) Adapter formats inputs + demos according to the signature.
    2) Provider is called with merged config (module + call-time + adapter hints).
    3) Adapter parses the provider's text output to structured outputs.

    Predict does not manage an agent loop nor perform tool execution. It only
    forwards tool schemas to capable providers so that downstream consumers can
    inspect tool_calls in the provider metadata.
    """

    def __init__(
        self,
        signature: Signature | str,
        *,
        provider: Provider | None = None,
        adapter: Adapter | AdapterFormat | str | None = None,
        tools: Iterable[Any] | Any | None = None,
        max_demos: int = 5,
        config: Configuration | None = None,
        metadata: Metadata | None = None,
        debug: bool | None = None,
    ):
        """Initialize Predict module.

        Args:
            signature: Input/output specification
            provider: LLM provider (uses default if None)
            adapter: Format adapter (defaults to ChatAdapter)
            tools: Optional tools or registry. Accepts:
                - Iterable of tool objects exposing ``format_for_llm()``
                - A registry exposing ``format_for_llm()`` (e.g. ToolRegistry)
            max_demos: Maximum number of demonstrations to keep
            config: Additional configuration
            metadata: Module metadata
            debug: Enable debug mode to capture prompts (overrides environment variable)
        """
        super().__init__(signature=signature, config=config, metadata=metadata, debug=debug)

        # Provider setup
        self.provider = provider

        # Adapter setup
        if adapter is None:
            # Use JSON adapter for structured outputs with multiple fields or list fields
            if signature and hasattr(signature, 'output_fields'):
                # Check if we have structured outputs (multiple fields or lists)
                has_lists = False
                for field in signature.output_fields.values():
                    field_type = getattr(field, 'python_type', None) or getattr(field, 'annotation', None)
                    if field_type:
                        from typing import get_origin
                        origin = get_origin(field_type)
                        if origin is list or field_type is list:
                            has_lists = True
                            break
                
                # Use JSON for multiple output fields or any list fields
                if len(signature.output_fields) > 1 or has_lists:
                    from .adapters.json_adapter import JSONAdapter
                    self.adapter = JSONAdapter()
                else:
                    self.adapter = ChatAdapter()
            else:
                self.adapter = ChatAdapter()
        elif isinstance(adapter, (AdapterFormat, str)):
            if isinstance(adapter, str):
                adapter = AdapterFormat(adapter)
            self.adapter = create_adapter(adapter)
        else:
            self.adapter = adapter

        # Optional tools (forwarded to providers that support function calling)
        self._tools = tools

        # Demo management
        self.demo_manager = DemoManager(max_demos=max_demos)
        self.parameters["demos"] = Parameter(
            value=self.demo_manager, learnable=True, metadata={"type": "demonstrations"}
        )

    def set_tools(self, tools: Iterable[Any] | Any | None) -> None:
        """Set or update tools to forward to capable providers.

        Accepts either an iterable of Tool-like objects (with
        ``format_for_llm``) or a registry exposing ``format_for_llm``.
        """
        self._tools = tools

    def add_demo(self, demo: Demo | dict[str, Any]) -> None:
        """Add a demonstration example."""
        self.demo_manager.add(demo)

    def add_demos(self, demos: list[Demo | dict[str, Any]]) -> None:
        """Add multiple demonstration examples."""
        for demo in demos:
            self.demo_manager.add(demo)

    def clear_demos(self) -> None:
        """Clear all demonstrations."""
        self.demo_manager.clear()

    # ---- Internal helpers -------------------------------------------------
    def _tool_schemas(self) -> list[dict[str, Any]]:
        """Return provider tool schemas if tools are configured.

        Supports either an iterable of Tool-like objects or a registry-like
        object exposing ``format_for_llm()``. Unknown objects are ignored.
        """
        schemas: list[dict[str, Any]] = []
        tools = self._tools
        if not tools:
            return schemas

        try:
            # Registry-like
            if hasattr(tools, "format_for_llm") and callable(tools.format_for_llm):  # type: ignore[attr-defined]
                result = tools.format_for_llm()  # type: ignore[call-arg]
                if isinstance(result, list):
                    schemas.extend([s for s in result if isinstance(s, dict)])
                return schemas

            # Iterable of tools
            if isinstance(tools, Iterable) and not isinstance(tools, (str, bytes, dict)):
                for t in tools:  # type: ignore[assignment]
                    if hasattr(t, "format_for_llm") and callable(t.format_for_llm):  # type: ignore[attr-defined]
                        try:
                            schema = t.format_for_llm()  # type: ignore[call-arg]
                            if isinstance(schema, dict):
                                schemas.append(schema)
                        except Exception:
                            continue
            return schemas
        except Exception:
            return []

    async def _prepare_messages_and_config(
        self,
        provider: Provider,
        validated_inputs: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        """Format messages via adapter and produce provider config.

        Returns a tuple of (messages, provider_config, demos_as_dicts).
        """
        # Prepare demos for adapter
        demo_dicts: list[dict[str, Any]] = []
        for demo in self.demo_manager.get_best():
            demo_dicts.append({"inputs": demo.inputs, "outputs": demo.outputs})

        # Format prompt/messages using adapter (supports async adapters)
        import inspect
        if inspect.iscoroutinefunction(self.adapter.format):
            messages = await self.adapter.format(  # type: ignore[call-arg]
                signature=self.signature,
                inputs=validated_inputs,
                demos=demo_dicts,
            )
        else:
            messages = self.adapter.format(
                signature=self.signature,
                inputs=validated_inputs,
                demos=demo_dicts,
            )

        # Build provider configuration with clear precedence
        from .config_utils import merge_provider_config

        try:
            adapter_kwargs = self.adapter.provider_kwargs(
                signature=self.signature,
                inputs=validated_inputs,
                demos=demo_dicts,
                provider=provider,
            )
        except Exception:
            adapter_kwargs = {}

        provider_config = merge_provider_config(
            signature=self.signature,
            inputs=validated_inputs,
            module_config=self.config,
            adapter_kwargs=adapter_kwargs,
            provider=provider,
            tools_schemas=self._tool_schemas(),
        )

        return messages, provider_config, demo_dicts

    async def forward(self, **inputs: Any) -> Prediction:
        """Execute prediction with the current adapter and provider.

        Assumes inputs have already been validated by ``Module.__call__``
        unless validation is disabled.
        """
        # Resolve provider
        provider = self.provider or get_provider()

        # Inputs arrive already validated from Module.__call__
        validated_inputs = inputs

        # Prepare messages and provider config
        try:
            messages, provider_config, demo_dicts = await self._prepare_messages_and_config(
                provider, validated_inputs
            )
        except Exception as e:
            raise ModuleError(
                f"Adapter formatting failed: {e}",
                module_name="Predict",
                execution_stage="format",
                context={"inputs": validated_inputs},
            ) from e

        # Call provider
        try:
            completion = await provider.complete_with_retry(messages=messages, **provider_config)
        except Exception as e:
            raise ModuleError(
                f"Provider call failed: {e}",
                module_name="Predict",
                execution_stage="complete",
                context={"messages": messages},
            ) from e

        # Parse outputs
        import inspect
        try:
            if inspect.iscoroutinefunction(self.adapter.parse):
                parsed_outputs = await self.adapter.parse(
                    self.signature, completion.text, inputs=validated_inputs
                )
            else:
                parsed_outputs = self.adapter.parse(
                    self.signature, completion.text, inputs=validated_inputs
                )
        except Exception:
            text = completion.text
            if inspect.iscoroutine(text):
                text = await text
            parsed_outputs = {"output": text}

        # Do NOT perform output validation here — Module.__call__ will apply it

        # Metadata and optional debug payloads
        metadata = {
            "provider": provider.name,
            "model": provider.model,
            "adapter": self.adapter.format_type.value,
            "demos_used": len(demo_dicts),
            **self.metadata,
        }

        prompt_info = None
        request_info = None
        response_info = None
        if self._debug_mode:
            prompt_info = {
                "messages": messages,
                "adapter": self.adapter.format_type.value,
                "demos_count": len(demo_dicts),
                "provider": provider.name,
                "model": provider.model,
            }
            metadata["prompt"] = messages
            request_info = {
                "messages": messages,
                "provider": provider.name,
                "model": provider.model,
                "adapter": self.adapter.format_type.value,
                "demos_count": len(demo_dicts),
                "provider_config": provider_config,
                "timestamp": completion.usage.timestamp.isoformat()
                if completion.usage and completion.usage.timestamp
                else None,
            }
            response_info = {
                "text": completion.text,
                "usage": {
                    "input_tokens": completion.usage.tokens.input_tokens
                    if completion.usage and completion.usage.tokens
                    else 0,
                    "output_tokens": completion.usage.tokens.output_tokens
                    if completion.usage and completion.usage.tokens
                    else 0,
                    "cached_tokens": completion.usage.tokens.cached_tokens
                    if completion.usage and completion.usage.tokens
                    else 0,
                    "reasoning_tokens": completion.usage.tokens.reasoning_tokens
                    if completion.usage and completion.usage.tokens
                    else 0,
                    "total_tokens": completion.usage.tokens.total_tokens
                    if completion.usage and completion.usage.tokens
                    else 0,
                }
                if completion.usage and completion.usage.tokens
                else {},
                "cost": completion.usage.cost if completion.usage else None,
                "latency": completion.usage.latency if completion.usage else None,
                "finish_reason": completion.finish_reason,
                "model": completion.model,
                "provider": completion.provider,
                "metadata": completion.metadata,
                "timestamp": completion.usage.timestamp.isoformat()
                if completion.usage and completion.usage.timestamp
                else None,
            }

        return Prediction(
            outputs=parsed_outputs or {},
            usage=completion.usage,
            metadata=metadata,
            success=True,
            prompt=prompt_info,
            request=request_info,
            response=response_info,
        )

    async def stream(self, **inputs: Any):
        """Stream raw text tokens from the provider.

        Returns raw text chunks only. For structured results, accumulate
        and parse at the end using the adapter.
        """
        provider = self.provider or get_provider()

        # Inputs arrive already validated from Module.__call__ (stream is called directly by users)
        validated_inputs = inputs

        messages, provider_config, _ = await self._prepare_messages_and_config(provider, validated_inputs)

        async for chunk in provider.stream(messages=messages, **provider_config):
            yield chunk

    async def progressive_stream(self, **inputs: Any):
        """Progressively parse streaming output if adapter supports it.

        Falls back to `stream` if adapter has no progressive parser.
        Yields partial output dicts as they become available.
        """
        provider = self.provider or get_provider()
        validated_inputs = inputs
        messages, provider_config, _ = await self._prepare_messages_and_config(provider, validated_inputs)

        # If adapter overrides BaseAdapter.parse_stream, use it; else fall back to raw chunks
        try:
            from .adapters.base import BaseAdapter
            is_override = (
                getattr(self.adapter.__class__, "parse_stream", None)
                is not BaseAdapter.parse_stream
            )
        except Exception:
            is_override = False

        if is_override and hasattr(self.adapter, "parse_stream") and callable(getattr(self.adapter, "parse_stream")):
            # Wrap provider stream into adapter's parse_stream
            async def _chunk_iter():
                async for c in provider.stream(messages=messages, **provider_config):
                    yield c

            parser = self.adapter.parse_stream(self.signature, _chunk_iter(), inputs=validated_inputs)
            # Support both async and sync generators
            try:
                # If async generator
                async for partial in parser:  # type: ignore[misc]
                    yield partial
            except TypeError:
                # Not async iterable; try sync
                for partial in parser:  # type: ignore[misc]
                    yield partial
        else:
            async for c in self.stream(**inputs):
                yield c

    def compile(self, optimizer: Any | None = None) -> Predict:
        """Compile the module for optimization."""
        compiled = super().compile(optimizer)

        # Copy demos to compiled version
        if isinstance(compiled, Predict):
            compiled.demo_manager.from_list(self.demo_manager.to_list())

        return compiled

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        data = super().to_dict()
        data.update(
            {
                "adapter_type": self.adapter.format_type.value,
                "max_demos": self.demo_manager.max_demos,
                "demos": self.demo_manager.to_list(),
            }
        )
        if self.provider:
            data["provider"] = {
                "name": self.provider.name,
                "model": self.provider.model,
            }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Predict:
        """Deserialize from dictionary."""
        # Extract Predict-specific data
        adapter_type = data.pop("adapter_type", "chat")
        max_demos = data.pop("max_demos", 5)
        demos = data.pop("demos", [])
        data.pop("provider", None)

        # Reconstruct signature if it's a dict
        from .signatures import BaseSignature

        signature_data = data.get("signature")
        if isinstance(signature_data, dict):
            signature = BaseSignature.from_dict(signature_data)
        else:
            signature = signature_data

        # Create instance
        instance = cls(
            signature=signature,
            adapter=adapter_type,
            max_demos=max_demos,
            config=data.get("config", {}),
            metadata=data.get("metadata", {}),
        )

        # Restore demos
        instance.demo_manager.from_list(demos)

        # Note: Provider would need to be restored separately
        # as we don't serialize the full provider instance

        return instance


class ChainOfThought(Predict):
    """Chain of Thought module - adds reasoning before the answer."""

    def __init__(self, signature: Signature | str, reasoning_field: str = "reasoning", **kwargs):
        """Initialize ChainOfThought module.

        Args:
            signature: Input/output specification
            reasoning_field: Name of the reasoning field to add
            **kwargs: Additional arguments for Predict
        """
        # Parse signature if it's a string
        if isinstance(signature, str):
            parsed_sig = parse_signature_string(signature)
            signature = parsed_sig  # type: ignore[assignment] # Now signature is BaseSignature, not str

        # Add reasoning field to signature
        from .signatures import BaseSignature, FieldSpec
        from .types import FieldType

        # Create new output fields with reasoning
        new_output_fields = {
            reasoning_field: FieldSpec(
                name=reasoning_field,
                field_type=FieldType.OUTPUT,
                python_type=str,
                description="Let's think step by step to solve this problem.",
                required=True,
            )
        }

        # Add original output fields after reasoning
        # Convert all fields to FieldSpec for consistency
        if signature and hasattr(signature, "output_fields"):
            for field_name, field_spec in signature.output_fields.items():  # type: ignore[attr-defined]
                # Handle both BaseSignature FieldSpec and EnhancedSignature FieldInfo
                if hasattr(field_spec, "python_type"):
                    # BaseSignature FieldSpec - already in correct format
                    if field_spec.python_type is float and not field_spec.description:
                        # Add a description to help the model output decimals
                        from .signatures import FieldSpec

                        enhanced_spec = FieldSpec(
                            name=field_spec.name,
                            field_type=field_spec.field_type,
                            python_type=field_spec.python_type,
                            description="Provide the numeric answer as a decimal value",
                            required=field_spec.required,
                        )
                        new_output_fields[field_name] = enhanced_spec
                    else:
                        new_output_fields[field_name] = field_spec
                elif hasattr(field_spec, "annotation"):
                    # EnhancedSignature FieldInfo (Pydantic) - convert to FieldSpec
                    from .signatures import FieldSpec
                    from .types import FieldType
                    
                    # Extract description from json_schema_extra if available
                    desc = ""
                    if hasattr(field_spec, "json_schema_extra") and field_spec.json_schema_extra:
                        desc = field_spec.json_schema_extra.get("desc", "")
                    
                    # Create FieldSpec with proper type information
                    new_spec = FieldSpec(
                        name=field_name,
                        field_type=FieldType.OUTPUT,
                        python_type=field_spec.annotation,
                        description=desc or f"The {field_name}",
                        required=getattr(field_spec, "is_required", lambda: True)() if callable(getattr(field_spec, "is_required", None)) else True,
                    )
                    new_output_fields[field_name] = new_spec
                else:
                    # Unknown field type, pass through
                    new_output_fields[field_name] = field_spec

        # Create modified signature
        modified_signature = BaseSignature(
            input_fields=signature.input_fields
            if signature and hasattr(signature, "input_fields")
            else {},  # type: ignore[attr-defined]
            output_fields=new_output_fields,
            instructions=signature.instructions
            if signature and hasattr(signature, "instructions")
            else None,  # type: ignore[attr-defined]
            metadata=getattr(signature, "metadata", {}) if signature else {},
        )

        # Increase max_tokens for ChainOfThought since we're adding reasoning
        # Default is 4000, we bump it to 6000 for CoT unless user specified
        if 'config' not in kwargs:
            kwargs['config'] = {}
        if 'max_tokens' not in kwargs['config']:
            kwargs['config']['max_tokens'] = 6000  # More space for reasoning + outputs
        
        super().__init__(signature=modified_signature, **kwargs)
        self.reasoning_field = reasoning_field

    async def forward(self, **inputs: Any) -> Prediction:
        """Execute with chain of thought reasoning."""
        # Call parent forward
        prediction = await super().forward(**inputs)

        # The reasoning is already in the outputs due to our modified signature
        # We could do additional processing here if needed

        return prediction


__all__ = [
    "Predict",
    "ChainOfThought",
]
