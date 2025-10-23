"""
LogiLLM v3 Adapter Factory

Factory for creating and configuring adapters based on format types and requirements.
Provides a clean API for adapter instantiation with reasonable defaults.
"""

from __future__ import annotations

from typing import Any

from ...exceptions import ConfigurationError
from ..signatures.base import Signature
from ..types import AdapterFormat
from .base import BaseAdapter
from .chat import ChatAdapter
from .json_adapter import JSONAdapter
from .markdown_adapter import MarkdownAdapter
from .two_step import TwoStepAdapter
from .xml_adapter import XMLAdapter
from .yaml_adapter import YAMLAdapter


class AdapterFactory:
    """
    Factory for creating LogiLLM adapters.

    Provides a clean interface for creating adapters with appropriate defaults
    based on the signature and desired output format.
    """

    # Registry of available adapter classes
    _ADAPTER_REGISTRY: dict[AdapterFormat, type[BaseAdapter]] = {
        AdapterFormat.JSON: JSONAdapter,
        AdapterFormat.CHAT: ChatAdapter,
        AdapterFormat.MARKDOWN: MarkdownAdapter,
        AdapterFormat.XML: XMLAdapter,
        AdapterFormat.YAML: YAMLAdapter,
    }

    # Default configurations for each adapter type
    _DEFAULT_CONFIGS: dict[AdapterFormat, dict[str, Any]] = {
        AdapterFormat.JSON: {
            "json_format_strict": True,
            "include_field_descriptions": True,
            "should_validate_outputs": True,
        },
        AdapterFormat.CHAT: {
            "conversation_style": "assistant",
            "structured_output": None,
            "should_validate_outputs": True,
        },
        AdapterFormat.MARKDOWN: {
            "markdown_format_strict": False,
            "should_validate_outputs": True,
        },
        AdapterFormat.XML: {
            "xml_format_strict": True,
            "root_tag": "response",
            "should_validate_outputs": True,
        },
        AdapterFormat.YAML: {
            "yaml_format_strict": True,
            "should_validate_outputs": True,
        },
    }

    @classmethod
    def create(
        cls, signature: Signature, adapter_format: AdapterFormat | str, **kwargs: Any
    ) -> BaseAdapter:
        """
        Create an adapter for the given signature and format.

        Args:
            signature: LogiLLM signature to adapt
            adapter_format: Format type (AdapterFormat enum or string)
            **kwargs: Additional configuration options

        Returns:
            Configured adapter instance

        Raises:
            ConfigurationError: If adapter format is not supported

        Example:
            ```python
            # Create JSON adapter
            adapter = AdapterFactory.create(signature, "json")

            # Create chat adapter with custom settings
            adapter = AdapterFactory.create(
                signature,
                AdapterFormat.CHAT,
                conversation_style="expert",
                structured_output=True
            )
            ```
        """
        # Normalize format
        if isinstance(adapter_format, str):
            try:
                adapter_format = AdapterFormat(adapter_format.lower())
            except ValueError as e:
                raise ConfigurationError(f"Unsupported adapter format: {adapter_format}") from e

        # Get adapter class
        adapter_class = cls._ADAPTER_REGISTRY.get(adapter_format)
        if not adapter_class:
            raise ConfigurationError(f"No adapter available for format: {adapter_format.value}")

        # Get default configuration
        default_config = cls._DEFAULT_CONFIGS.get(adapter_format, {}).copy()

        # Merge with provided configuration
        config = {**default_config, **kwargs}

        # Create adapter
        return adapter_class(signature, **config)

    @classmethod
    def create_json(
        cls,
        signature: Signature,
        strict: bool = True,
        include_descriptions: bool = True,
        **kwargs: Any,
    ) -> JSONAdapter:
        """
        Create a JSON adapter with common configuration options.

        Args:
            signature: LogiLLM signature to adapt
            strict: Whether to enforce strict JSON formatting
            include_descriptions: Whether to include field descriptions
            **kwargs: Additional configuration options

        Returns:
            Configured JSONAdapter instance
        """
        config = {
            "json_format_strict": strict,
            "include_field_descriptions": include_descriptions,
            **kwargs,
        }
        from typing import cast

        return cast(JSONAdapter, cls.create(signature, AdapterFormat.JSON, **config))

    @classmethod
    def create_chat(
        cls,
        signature: Signature,
        style: str = "assistant",
        structured: bool | None = None,
        **kwargs: Any,
    ) -> ChatAdapter:
        """
        Create a chat adapter with common configuration options.

        Args:
            signature: LogiLLM signature to adapt
            style: Conversation style ("assistant", "character", "expert")
            structured: Whether to use structured output format
            **kwargs: Additional configuration options

        Returns:
            Configured ChatAdapter instance
        """
        config = {"conversation_style": style, "structured_output": structured, **kwargs}
        from typing import cast

        return cast(ChatAdapter, cls.create(signature, AdapterFormat.CHAT, **config))

    @classmethod
    def create_markdown(
        cls,
        signature: Signature,
        strict: bool = False,
        **kwargs: Any,
    ) -> MarkdownAdapter:
        """Create a Markdown adapter with common configuration options."""
        config = {
            "markdown_format_strict": strict,
            **kwargs,
        }
        from typing import cast

        return cast(MarkdownAdapter, cls.create(signature, AdapterFormat.MARKDOWN, **config))

    @classmethod
    def create_xml(
        cls,
        signature: Signature,
        strict: bool = True,
        root_tag: str = "response",
        **kwargs: Any,
    ) -> XMLAdapter:
        """Create an XML adapter with common configuration options."""
        config = {
            "xml_format_strict": strict,
            "root_tag": root_tag,
            **kwargs,
        }
        from typing import cast

        return cast(XMLAdapter, cls.create(signature, AdapterFormat.XML, **config))

    @classmethod
    def create_two_step(
        cls,
        signature: Signature,
        extraction_model: Any,
        **kwargs: Any,
    ) -> TwoStepAdapter:
        """Create a TwoStepAdapter (not tied to AdapterFormat registry)."""
        return TwoStepAdapter(signature=signature, extraction_model=extraction_model, **kwargs)

    @classmethod
    def create_yaml(
        cls,
        signature: Signature,
        strict: bool = True,
        **kwargs: Any,
    ) -> YAMLAdapter:
        """Create a YAML adapter with common configuration options."""
        config = {
            "yaml_format_strict": strict,
            **kwargs,
        }
        from typing import cast

        return cast(YAMLAdapter, cls.create(signature, AdapterFormat.YAML, **config))

    @classmethod
    def register_adapter(
        cls,
        adapter_format: AdapterFormat,
        adapter_class: type[BaseAdapter],
        default_config: dict[str, Any] | None = None,
    ) -> None:
        """
        Register a custom adapter class.

        Args:
            adapter_format: Format type for this adapter
            adapter_class: Adapter class to register
            default_config: Default configuration for this adapter
        """
        cls._ADAPTER_REGISTRY[adapter_format] = adapter_class
        if default_config:
            cls._DEFAULT_CONFIGS[adapter_format] = default_config

    @classmethod
    def get_available_formats(cls) -> list[AdapterFormat]:
        """
        Get list of available adapter formats.

        Returns:
            List of supported AdapterFormat values
        """
        return list(cls._ADAPTER_REGISTRY.keys())

    @classmethod
    def detect_best_format(
        cls, signature: Signature, prefer_structured: bool = True
    ) -> AdapterFormat:
        """
        Detect the best adapter format for a signature.

        Args:
            signature: LogiLLM signature to analyze
            prefer_structured: Whether to prefer structured formats

        Returns:
            Recommended AdapterFormat
        """
        input_fields = signature.get_input_fields()
        output_fields = signature.get_output_fields()

        # Analyze signature characteristics
        has_multiple_outputs = len(output_fields) > 1
        # Complex/nested if lists, dicts, or non-primitive base types
        primitives = (str, int, float, bool)

        def is_nested_or_complex(info: dict) -> bool:
            ti = info.get("type_info")
            if not ti:
                return info.get("type") not in primitives
            return bool(
                ti.get("is_list") or ti.get("is_dict") or (ti.get("base_type") not in primitives)
            )

        has_complex_types = any(is_nested_or_complex(info) for info in output_fields.values())

        # Check for conversational indicators
        conversational_indicators = ["message", "conversation", "chat", "dialogue", "response"]

        is_conversational = any(
            indicator in name.lower()
            for name in input_fields.keys()
            for indicator in conversational_indicators
        ) or any(
            indicator in name.lower()
            for name in output_fields.keys()
            for indicator in conversational_indicators
        )

        # Decision logic
        if is_conversational and not has_multiple_outputs and not has_complex_types:
            return AdapterFormat.CHAT
        elif has_multiple_outputs or has_complex_types or prefer_structured:
            return AdapterFormat.JSON
        else:
            # Default to JSON for structured data
            return AdapterFormat.JSON

    @classmethod
    def create_auto(
        cls, signature: Signature, prefer_structured: bool = True, **kwargs: Any
    ) -> BaseAdapter:
        """
        Create an adapter with automatic format detection.

        Args:
            signature: LogiLLM signature to adapt
            prefer_structured: Whether to prefer structured formats
            **kwargs: Additional configuration options

        Returns:
            Automatically configured adapter instance
        """
        best_format = cls.detect_best_format(signature, prefer_structured)
        return cls.create(signature, best_format, **kwargs)


# Convenience functions for common use cases
def create_json_adapter(signature: Signature, strict: bool = True, **kwargs: Any) -> JSONAdapter:
    """
    Convenience function to create a JSON adapter.

    Args:
        signature: LogiLLM signature to adapt
        strict: Whether to enforce strict JSON formatting
        **kwargs: Additional configuration options

    Returns:
        Configured JSONAdapter instance
    """
    return AdapterFactory.create_json(signature, strict=strict, **kwargs)


def create_chat_adapter(
    signature: Signature, style: str = "assistant", **kwargs: Any
) -> ChatAdapter:
    """
    Convenience function to create a chat adapter.

    Args:
        signature: LogiLLM signature to adapt
        style: Conversation style
        **kwargs: Additional configuration options

    Returns:
        Configured ChatAdapter instance
    """
    return AdapterFactory.create_chat(signature, style=style, **kwargs)


def create_markdown(
    signature: Signature,
    strict: bool = False,
    **kwargs: Any,
) -> MarkdownAdapter:
    """
    Convenience function to create a Markdown adapter.

    Args:
        signature: LogiLLM signature to adapt
        strict: Whether to enforce strict section matching
        **kwargs: Additional configuration options

    Returns:
        Configured MarkdownAdapter instance
    """
    return AdapterFactory.create_markdown(signature, strict=strict, **kwargs)


def create_xml(
    signature: Signature,
    strict: bool = True,
    root_tag: str = "response",
    **kwargs: Any,
) -> XMLAdapter:
    """
    Convenience function to create an XML adapter.

    Args:
        signature: LogiLLM signature to adapt
        strict: Whether to enforce strict XML child elements
        root_tag: Root tag name to wrap fields under
        **kwargs: Additional configuration options

    Returns:
        Configured XMLAdapter instance
    """
    return AdapterFactory.create_xml(signature, strict=strict, root_tag=root_tag, **kwargs)


def create_yaml(
    signature: Signature,
    strict: bool = True,
    **kwargs: Any,
) -> YAMLAdapter:
    """
    Convenience function to create a YAML adapter.

    Args:
        signature: LogiLLM signature to adapt
        strict: Whether to enforce strict YAML keys
        **kwargs: Additional configuration options

    Returns:
        Configured YAMLAdapter instance
    """
    return AdapterFactory.create_yaml(signature, strict=strict, **kwargs)


def create_adapter(
    signature: Signature, format_type: AdapterFormat | str, **kwargs: Any
) -> BaseAdapter:
    """
    Convenience function to create any adapter.

    Args:
        signature: LogiLLM signature to adapt
        format_type: Adapter format type
        **kwargs: Additional configuration options

    Returns:
        Configured adapter instance
    """
    return AdapterFactory.create(signature, format_type, **kwargs)


def auto_adapter(signature: Signature, **kwargs: Any) -> BaseAdapter:
    """
    Convenience function to create an adapter with automatic format detection.

    Args:
        signature: LogiLLM signature to adapt
        **kwargs: Additional configuration options

    Returns:
        Automatically configured adapter instance
    """
    return AdapterFactory.create_auto(signature, **kwargs)


__all__ = [
    "AdapterFactory",
    "create_json_adapter",
    "create_chat_adapter",
    "create_markdown",
    "create_xml",
    "create_adapter",
    "auto_adapter",
]
