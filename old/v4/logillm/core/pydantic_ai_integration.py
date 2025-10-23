"""
LogiLLM v3 Pydantic-AI Integration

High-level wrapper for easy LogiLLM usage with pydantic-ai.
Provides a simple interface for common tasks.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent

from ..config.providers import OpenAIConfig
from ..providers.factory import ProviderFactory
from .signatures import create_signature
from .adapters import create_chat_adapter


class LogiLLMAgent:
    """
    High-level wrapper for LogiLLM that simplifies common usage patterns.

    Example:
        agent = LogiLLMAgent("name: str -> greeting: str")
        result = agent.run({"name": "World"})
        print(result.greeting)
    """

    def __init__(
        self,
        signature_str: str,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        adapter_format: str = "chat",
        **kwargs: Any,
    ):
        """
        Initialize LogiLLMAgent.

        Args:
            signature_str: Signature definition as a string
            provider: Provider type ("openai", "anthropic", "google")
            model: Model name
            adapter_format: Adapter format ("chat", "json")
            **kwargs: Additional configuration options
        """
        self.signature = create_signature(signature_str)
        self.provider = ProviderFactory.create_provider(
            provider, config=OpenAIConfig(api_key=None, default_model=model), model=model
        )
        if adapter_format == "chat":
            self.adapter = create_chat_adapter(self.signature, **kwargs)
        else:
            from .adapters import create_json_adapter

            self.adapter = create_json_adapter(self.signature, **kwargs)
        self.agent = self.adapter.create_agent(self.provider._get_model())

    def run(self, inputs: dict[str, Any], **run_kwargs: Any) -> Any:
        """
        Run the agent with inputs.

        Args:
            inputs: Input values
            **run_kwargs: Additional run arguments

        Returns:
            Prediction object with outputs accessible as attributes
        """
        prediction = self.adapter.run_with_agent(self.agent, inputs, **run_kwargs)
        if not prediction.success:
            raise RuntimeError(f"Agent run failed: {prediction.error}")
        return prediction

    def run_sync(self, inputs: dict[str, Any], **run_kwargs: Any) -> Any:
        """Alias for run() for consistency."""
        return self.run(inputs, **run_kwargs)
