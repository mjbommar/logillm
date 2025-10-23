"""
LogiLLM v3 Adapter System

Comprehensive adapter system for bridging LogiLLM signatures with pydantic-ai tools.
Provides multiple output formats and seamless integration with the pydantic-ai ecosystem.

Key Components:
- BaseAdapter: Abstract base for all adapters
- JSONAdapter: Structured JSON output formatting
- ChatAdapter: Conversational interaction formatting
- AdapterFactory: Factory for creating configured adapters

Example Usage:
    ```python
    from logillm.core.adapters import create_json_adapter, create_chat_adapter
    from logillm.core.signatures import Signature
    from logillm.core.signatures.fields import Input, Output

    # Define a signature
    class SummarizeSignature(Signature):
        text: str = Input(description="Text to summarize")
        summary: str = Output(description="Generated summary")
        confidence: float = Output(description="Confidence score")

    # Create adapters
    json_adapter = create_json_adapter(SummarizeSignature())
    chat_adapter = create_chat_adapter(SummarizeSignature(), style="expert")

    # Use with pydantic-ai
    agent = json_adapter.create_agent("gpt-4")
    prediction = json_adapter.run_with_agent(agent, {"text": "Long text..."})
    ```
"""

from __future__ import annotations

# Types and enums (re-exported for convenience)
from ..types import AdapterFormat

# Core adapter classes and factory (sorted alphabetically by module)
from .base import BaseAdapter, StructuredAdapter
from .chat import ChatAdapter
from .factory import (
    AdapterFactory,
    auto_adapter,
    create_adapter,
    create_chat_adapter,
    create_json_adapter,
    create_markdown,
    create_xml,
    create_yaml,
)
from .json_adapter import JSONAdapter
from .markdown_adapter import MarkdownAdapter
from .two_step import TwoStepAdapter
from .xml_adapter import XMLAdapter
from .yaml_adapter import YAMLAdapter

__version__ = "3.0.0"

__all__ = [
    # Core classes
    "BaseAdapter",
    "StructuredAdapter",
    "JSONAdapter",
    "ChatAdapter",
    "MarkdownAdapter",
    "XMLAdapter",
    "YAMLAdapter",
    "TwoStepAdapter",
    # Factory and utilities
    "AdapterFactory",
    "create_json_adapter",
    "create_chat_adapter",
    "create_markdown",
    "create_yaml",
    "create_xml",
    "create_adapter",
    "auto_adapter",
    # Types
    "AdapterFormat",
]

# Module metadata
__doc_title__ = "LogiLLM v3 Adapter System"
__doc_description__ = (
    "Bridge LogiLLM signatures with pydantic-ai tools for structured AI interactions."
)
