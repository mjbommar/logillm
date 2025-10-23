"""
Predict: A simple, intuitive signature runner for LogiLLM v3.

This is the core user-facing API for running LLM predictions. It provides:
- Synchronous execution by default (simple cases are simple)
- Explicit async execution with .acall() when needed
- Auto-detection of providers from environment
- Smart defaults for everything

Design principles:
- Sync by default: predict() returns results, not coroutines
- Explicit async: Use .acall() when you need async
- Progressive disclosure: Simple API with advanced options
- DSPy compatibility: Similar patterns for easy migration
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any, Union, cast

from ..core.adapters.base import BaseAdapter
from ..core.types import AdapterFormat, Prediction, StructuredOutputMode
from ..providers import (
    BaseProvider,
    create_anthropic_provider,
    create_google_provider,
    create_openai_provider,
)
from .signatures import DynamicSignature, Signature, create_signature, ensure_signature

SignatureInput = Union[str, type[Signature], Signature, DynamicSignature]


class Predict:
    """
    Simple, intuitive prediction interface for LogiLLM.

    Examples:
        # Simple string signature - synchronous by default
        predict = Predict("question -> answer")
        result = predict(question="What is 2+2?")
        print(result.outputs['answer'])

        # Async when you need it
        result = await predict.acall(question="What is 2+2?")

        # Class-based signature
        class QA(Signature):
            question: str
            answer: str

        predict = Predict(QA)
        result = predict(question="Capital of France?")
        print(result.outputs['answer'])

    The key insight: Simple things should be simple.
    - Sync by default for scripts and notebooks
    - Async available when you need concurrency
    - All the same powerful features either way
    """

    def __init__(
        self,
        signature: SignatureInput,
        *,
        provider: BaseProvider | None = None,
        model: str | None = None,
        adapter: BaseAdapter | None = None,
        adapter_format: AdapterFormat | None = None,
        output_mode: StructuredOutputMode | None = None,
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        generation_params: dict[str, Any] | None = None,
        n: int | None = None,
        # Common convenience overrides
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        cache: bool | None = None,
        demos: list[dict[str, Any]] | None = None,
    ) -> None:
        """
        Initialize Predict with a signature and optional configuration.

        Args:
            signature: The signature specification (string, class, or instance)
            provider: Optional provider (auto-detected from env if not set)
            model: Optional model override
            adapter: Optional adapter instance
            adapter_format: Optional adapter format
            output_mode: Optional structured output mode
            system_prompt: Optional system prompt override
            tools: Optional list of tools
            generation_params: Optional generation parameters
            n: Optional number of completions to generate
            temperature: Optional temperature (merged into generation_params)
            top_p: Optional top_p (merged into generation_params)
            max_tokens: Optional max tokens (merged into generation_params)
            seed: Optional seed (merged into generation_params)
            cache: Optional cache override
            demos: Optional list of demonstration examples
        """
        # Normalize signature
        sig_obj: Signature | DynamicSignature | type[Signature]
        if isinstance(signature, str):
            sig_obj = create_signature(signature)
        elif isinstance(signature, type) and issubclass(signature, Signature):
            sig_obj = signature
        elif isinstance(signature, (Signature, DynamicSignature)):
            sig_obj = signature
        else:
            sig_obj = ensure_signature(signature)
        self._signature = sig_obj

        self._provider = provider
        self._model_override = model
        self._adapter = adapter
        self._adapter_format = adapter_format
        self._output_mode = output_mode
        self._system_prompt = system_prompt
        self._tools = tools or []
        self._n = int(n) if n is not None else None

        # Merge convenience params into generation params
        gp = dict(generation_params or {})
        if temperature is not None:
            gp["temperature"] = temperature
        if top_p is not None:
            gp["top_p"] = top_p
        if max_tokens is not None:
            gp["max_tokens"] = max_tokens
        if seed is not None:
            gp["seed"] = seed
        self._generation_params = gp
        self._use_cache_override = cache
        self._demos = list(demos or [])

    # -----------------------------
    # Core execution - SYNC FIRST!
    # -----------------------------

    def __call__(self, /, **inputs: Any) -> Prediction:
        """
        Execute prediction synchronously (the default, simple case).

        This is the primary API - sync by default for simplicity.
        Use .acall() if you need async execution.

        Args:
            **inputs: Input values as keyword arguments

        Returns:
            Prediction object with results

        Examples:
            predict = Predict("question -> answer")
            result = predict(question="What is 2+2?")  # Sync, simple!
            print(result.outputs['answer'])
        """
        provider_or_config = self._provider or self._get_provider_with_defaults()

        # Extract actual provider and generation params if wrapped in DefaultProviderConfig
        default_generation_params = {}
        if hasattr(provider_or_config, 'provider'):
            provider = provider_or_config.provider
            default_generation_params = provider_or_config.generation_params or {}
        else:
            provider = provider_or_config

        # Apply model override if provided
        if self._model_override:
            try:
                provider.model = self._model_override
            except Exception:
                pass

        # Get adapter if needed
        adapter = self._get_adapter(provider)

        # Get signature for call
        sig_for_call = self._get_signature_for_call()

        # Merge generation params (default config params + instance params)
        merged_generation = self._merge_default_generation_params(self._generation_params)
        if default_generation_params:
            if merged_generation:
                # Merge: default config params < instance params < per-call params
                merged_generation = {**default_generation_params, **merged_generation}
            else:
                merged_generation = default_generation_params

        # Handle n>1 case
        n = self._n or 1
        if n == 1:
            # Single prediction - the common case
            return provider.predict(
                signature=sig_for_call,
                inputs=inputs or None,
                adapter=adapter,
                adapter_format=self._adapter_format,
                output_mode=self._output_mode,
                system_prompt=self._system_prompt,
                tools=self._tools,
                generation_params=merged_generation,
                use_cache=self._use_cache_override,
            )
        else:
            # Multiple predictions - still sync but internally may use async
            results = []
            for _ in range(n):
                result = provider.predict(
                    signature=sig_for_call,
                    inputs=inputs or None,
                    adapter=adapter,
                    adapter_format=self._adapter_format,
                    output_mode=self._output_mode,
                    system_prompt=self._system_prompt,
                    tools=self._tools,
                    generation_params=merged_generation,
                    use_cache=self._use_cache_override,
                )
                results.append(result)

            # Use first result as base and attach completions
            base = results[0]
            try:
                base.completions = [r.outputs for r in results]
                base.metadata = dict(base.metadata or {})
                base.metadata["completions"] = base.completions
            except Exception:
                pass
            return base

    async def acall(self, /, **inputs: Any) -> Prediction:
        """
        Execute prediction asynchronously (explicit async).

        This is the async version of __call__ for when you need concurrency.

        Args:
            **inputs: Input values as keyword arguments

        Returns:
            Prediction object with results

        Examples:
            predict = Predict("question -> answer")
            result = await predict.acall(question="What is 2+2?")  # Explicit async
            print(result.outputs['answer'])
        """
        provider_or_config = self._provider or self._get_provider_with_defaults()

        # Extract actual provider and generation params if wrapped in DefaultProviderConfig
        default_generation_params = {}
        if hasattr(provider_or_config, 'provider'):
            provider = provider_or_config.provider
            default_generation_params = provider_or_config.generation_params or {}
        else:
            provider = provider_or_config

        # Apply model override if provided
        if self._model_override:
            try:
                provider.model = self._model_override
            except Exception:
                pass

        # Get adapter if needed
        adapter = self._get_adapter(provider)

        # Get signature for call
        sig_for_call = self._get_signature_for_call()

        # Merge generation params (default config params + instance params)
        merged_generation = self._merge_default_generation_params(self._generation_params)
        if default_generation_params:
            if merged_generation:
                # Merge: default config params < instance params < per-call params
                merged_generation = {**default_generation_params, **merged_generation}
            else:
                merged_generation = default_generation_params

        # Handle n>1 case
        n = self._n or 1
        if n == 1:
            # Single prediction
            result = await provider._async_predict(
                signature=sig_for_call,
                inputs=inputs or None,
                adapter=adapter,
                adapter_format=self._adapter_format,
                output_mode=self._output_mode,
                system_prompt=self._system_prompt,
                tools=self._tools,
                generation_params=merged_generation,
                use_cache=self._use_cache_override,
            )
            return cast(Prediction, result)
        else:
            # Multiple predictions concurrently
            import asyncio as _asyncio

            async def _one_call() -> Prediction:
                return cast(
                    Prediction,
                    await provider._async_predict(
                        signature=sig_for_call,
                        inputs=inputs or None,
                        adapter=adapter,
                        adapter_format=self._adapter_format,
                        output_mode=self._output_mode,
                        system_prompt=self._system_prompt,
                        tools=self._tools,
                        generation_params=merged_generation,
                        use_cache=self._use_cache_override,
                    ),
                )

            results = await _asyncio.gather(*[_one_call() for _ in range(n)])

            # Use first result as base and attach completions
            base = results[0]
            try:
                base.completions = [r.outputs for r in results]
                base.metadata = dict(base.metadata or {})
                base.metadata["completions"] = base.completions
            except Exception:
                pass
            return base

    def run(self, /, **inputs: Any) -> Prediction:
        """
        Backward compatibility method - just calls __call__.

        This method exists for backward compatibility with code that
        explicitly called .run() for sync execution.

        Args:
            **inputs: Input values as keyword arguments

        Returns:
            Prediction object with results
        """
        return self(**inputs)

    async def stream(self, /, **inputs: Any) -> AsyncIterator[Prediction]:
        """
        Stream results asynchronously.

        Args:
            **inputs: Input values as keyword arguments

        Yields:
            Prediction objects as they become available
        """
        provider = self._provider or self._get_provider_with_defaults()

        # Apply model override
        if self._model_override:
            try:
                provider.model = self._model_override
            except Exception:
                pass

        sig_for_stream = self._signature_arg()
        return provider.stream(
            signature=sig_for_stream,
            inputs=inputs or None,
        )

    async def batch(
        self, items: list[dict[str, Any]], *, concurrency: int | None = None
    ) -> list[Prediction]:
        """
        Run multiple inputs concurrently.

        Args:
            items: List of input dicts keyed by input field names
            concurrency: Optional limit on concurrent requests

        Returns:
            List of Prediction objects
        """
        import asyncio as _asyncio

        if not items:
            return []

        sem = _asyncio.Semaphore(concurrency or len(items))

        async def _one(inp: dict[str, Any]) -> Prediction:
            async with sem:
                return await self.acall(**inp)

        return await _asyncio.gather(*[_one(i) for i in items])

    # -----------------------------
    # Public properties
    # -----------------------------

    @property
    def signature(self) -> Signature | DynamicSignature | type[Signature]:
        """The signature specification."""
        return self._signature

    @property
    def provider(self) -> BaseProvider | None:
        """The provider instance."""
        return self._provider

    # -----------------------------
    # Configuration methods
    # -----------------------------

    def with_demos(self, demos: list[dict[str, Any]]) -> Predict:
        """
        Return a copy with demonstration examples.

        Args:
            demos: List of demonstration examples

        Returns:
            New Predict instance with demos
        """
        return Predict(
            self._signature,
            provider=self._provider,
            model=self._model_override,
            adapter=self._adapter,
            adapter_format=self._adapter_format,
            output_mode=self._output_mode,
            system_prompt=self._system_prompt,
            tools=list(self._tools),
            generation_params=dict(self._generation_params),
            n=self._n,
            cache=self._use_cache_override,
            demos=list(demos),
        )

    def with_instructions(self, instructions: str) -> Predict:
        """
        Return a copy with updated instructions.

        Args:
            instructions: New instructions

        Returns:
            New Predict instance with instructions
        """
        sig = self._signature
        updated_sig: Signature | DynamicSignature | type[Signature]

        if isinstance(sig, type) and issubclass(sig, Signature):
            updated_sig = sig.with_instructions(instructions)
        else:
            # Instance or DynamicSignature
            try:
                import copy
                sig_copy = copy.copy(sig)
            except Exception:
                sig_copy = sig
            sig_copy.instructions = instructions
            updated_sig = sig_copy

        return Predict(
            updated_sig,
            provider=self._provider,
            model=self._model_override,
            adapter=self._adapter,
            adapter_format=self._adapter_format,
            output_mode=self._output_mode,
            system_prompt=self._system_prompt,
            tools=list(self._tools),
            generation_params=dict(self._generation_params),
            n=self._n,
            cache=self._use_cache_override,
            demos=list(self._demos),
        )

    # -----------------------------
    # Internal helpers
    # -----------------------------

    def _signature_class(self) -> type[Any]:
        """Return the signature class regardless of how it was provided."""
        sig = self._signature
        if isinstance(sig, type):
            return sig
        return type(sig)

    def _signature_arg(self) -> Any:
        """Return signature object to pass to provider."""
        return self._signature

    def _get_adapter(self, provider: BaseProvider) -> BaseAdapter | None:
        """Get or create adapter instance."""
        adapter = self._adapter

        # If demos present and no adapter, create one with demos
        if adapter is None and self._demos:
            from .adapters.factory import AdapterFactory as _AF

            sig_for_adapter = self._signature_arg()
            if isinstance(sig_for_adapter, type):
                sig_instance = sig_for_adapter()
            else:
                sig_instance = sig_for_adapter

            for demo in self._demos:
                if "input" in demo and "output" in demo:
                    sig_instance.add_example(**demo["input"], **demo["output"])
                else:
                    sig_instance.add_example(**demo)

            format_to_use = self._adapter_format or provider.default_adapter_format
            adapter = _AF.create(sig_instance, format_to_use)

        # If adapter format specified but no adapter, let provider create one
        elif adapter is None and self._adapter_format is not None:
            sig_for_adapter = self._signature_arg()
            adapter = provider.get_adapter(
                signature=sig_for_adapter,
                adapter_format=self._adapter_format,
            )

        return adapter

    def _get_signature_for_call(self) -> Any:
        """Get signature object for provider call."""
        if self._demos and not self._adapter:
            sig_for_call = self._signature_arg()
            if isinstance(sig_for_call, type):
                sig_instance = sig_for_call()
            else:
                import copy
                try:
                    sig_instance = copy.copy(sig_for_call)
                except Exception:
                    sig_instance = sig_for_call

            for demo in self._demos:
                if "input" in demo and "output" in demo:
                    sig_instance.add_example(**demo["input"], **demo["output"])
                else:
                    sig_instance.add_example(**demo)
            return sig_instance
        else:
            return self._signature_arg()

    def _merge_default_generation_params(
        self, params: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Merge default generation params with per-call params."""
        if not self._demos:
            return params
        default_params = {"temperature": 0.3 if len(self._demos) > 0 else 0.0}
        if params:
            return {**default_params, **params}
        return default_params

    def _get_provider_with_defaults(self) -> BaseProvider:
        """
        Get provider using explicit instance, default registry, or env detection.

        Priority: explicit instance → default registry → env detection
        """
        # Ensure environment variables are loaded
        try:
            from ..providers.credentials import load_dotenv_if_missing as _load_dotenv
            _load_dotenv()
        except Exception:
            pass

        # Try default registry first
        try:
            from ..providers.defaults import get_default as _get_default
            default_cfg = _get_default()
        except Exception:
            default_cfg = None

        if default_cfg is not None:
            # If default adapter_format is set and we don't have one, adopt it
            if self._adapter_format is None and hasattr(default_cfg, "adapter_format"):
                self._adapter_format = default_cfg.adapter_format
            # Return the default provider (it's an instance)
            return default_cfg

        # Auto-detect from environment
        if os.environ.get("OPENAI_API_KEY"):
            return create_openai_provider(api_key=os.environ.get("OPENAI_API_KEY"))
        elif os.environ.get("ANTHROPIC_API_KEY"):
            return create_anthropic_provider(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        elif os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            return create_google_provider(api_key=api_key)
        else:
            raise ValueError(
                "No provider specified and no API keys found in environment. "
                "Please set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY, "
                "or pass a provider explicitly."
            )

    def __repr__(self) -> str:
        """String representation."""
        sig_name = (
            self._signature.__name__
            if hasattr(self._signature, "__name__")
            else str(self._signature)
        )
        provider_name = (
            self._provider.__class__.__name__ if self._provider else "auto"
        )
        return f"Predict({sig_name}, provider={provider_name})"


# Convenience function for one-shot predictions
def predict(
    signature: SignatureInput,
    inputs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Prediction:
    """
    One-shot prediction function.

    Args:
        signature: Signature specification
        inputs: Input values as dict
        **kwargs: Either inputs (if inputs=None) or configuration

    Returns:
        Prediction object

    Examples:
        result = predict("question -> answer", {"question": "What is 2+2?"})
        result = predict("question -> answer", question="What is 2+2?")
    """
    if inputs:
        predictor = Predict(signature)
        return predictor(**inputs)
    else:
        # Assume kwargs are inputs
        predictor = Predict(signature)
        return predictor(**kwargs)