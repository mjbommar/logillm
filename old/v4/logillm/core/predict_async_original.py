"""
Predict: A simple, intuitive signature runner for LogiLLM v3.

Plain-English description:
- Predict wraps a signature and a provider so you can call it like a function.
- It keeps names obvious and behavior predictable.
- It validates inputs via the selected adapter and returns typed outputs in a
  Prediction object (attribute access works: result.answer).

Design alignment:
- Observability: delegates to provider which records ExecutionTrace and Usage.
- Composability: small, explicit wrapper you can compose in pipelines.
- Intuitive defaults: can auto-detect a provider from environment for quickstarts.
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
    Predict(signature, provider=..., adapter=...)

    A minimal, ergonomic runner for signatures. Examples:

        # String signature
        predict = Predict("question -> answer")
        result = await predict(question="1+1")

        # Class-based signature
        class QA(Signature):
            question: str
            answer: str

        predict = Predict(QA)
        out = await predict(question="Capital of France?")
        print(out.answer)

    Notes:
    - If no provider is passed, Predict will auto-detect one from environment
      (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY), to speed up quickstarts.
    - Adapters are selected by the provider if not specified.
    - All observability (trace, usage) is recorded by the provider.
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
        # Common convenience overrides (merged into generation_params if provided)
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        cache: bool | None = None,
        demos: list[dict[str, Any]] | None = None,
    ) -> None:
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
        # Merge convenience params into generation params without mutating caller dict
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

    def _signature_class(self) -> type[Any]:
        """Return the signature class regardless of how it was provided."""
        sig = self._signature
        if isinstance(sig, type):
            return sig
        return type(sig)

    # -----------------------------
    # Public properties
    # -----------------------------
    @property
    def signature(self) -> Signature | DynamicSignature | type[Signature]:
        return self._signature

    @property
    def provider(self) -> BaseProvider | None:
        return self._provider

    # -----------------------------
    # Core execution
    # -----------------------------
    def _signature_arg(self) -> Any:
        """Return signature object to pass to provider (class or instance)."""
        return self._signature

    async def __call__(self, /, **inputs: Any) -> Prediction:
        provider = self._provider or self._get_provider_with_defaults()

        # Apply per-call model override if provided
        if self._model_override:
            try:
                provider.model = self._model_override
            except Exception:
                # Allow provider to validate later; we avoid hard failure here
                pass

        # Prefer a provided adapter; otherwise let the provider pick one
        adapter = self._adapter
        # If demos present, build a fresh adapter with a signature instance carrying examples
        if adapter is None and self._demos:
            # Resolve adapter format: explicit or provider default
            from .adapters.factory import AdapterFactory as _AF

            # Create a signature instance (handle class or dynamic)
            sig_obj = self._signature
            sig_instance = sig_obj() if isinstance(sig_obj, type) else sig_obj
            # Attach demos as examples
            try:
                for ex in self._demos:
                    if isinstance(ex, dict) and "input" in ex and "output" in ex:
                        merged = dict(ex.get("input") or {})
                        merged.update(ex.get("output") or {})
                        sig_instance.add_example(**merged)
                    elif isinstance(ex, dict):
                        sig_instance.add_example(**ex)
            except Exception:
                pass
            adapter = _AF.create(
                signature=sig_instance,
                adapter_format=self._adapter_format or provider.default_adapter_format,
            )

        if adapter is None and self._adapter_format is not None:
            # Allow provider to create a matching adapter lazily
            sig_for_adapter = self._signature_arg()
            adapter = provider.get_adapter(
                signature=sig_for_adapter,
                adapter_format=self._adapter_format,
            )

        sig_for_call = self._signature_arg()
        # Merge default generation params from default registry (if any)
        merged_generation = self._merge_default_generation_params(self._generation_params)
        # Multi-sample: run N predictions and attach completions
        n = self._n or 1
        if n <= 1:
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

        # Run n calls concurrently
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

        import asyncio as _asyncio

        results = await _asyncio.gather(*[_one_call() for _ in range(n)])
        # Use the first result as the base and attach completions
        base = results[0]
        try:
            base.completions = [r.outputs for r in results]
            # Attach also in metadata for compatibility with aggregation helpers
            base.metadata = dict(base.metadata or {})
            base.metadata["completions"] = base.completions
        except Exception:
            pass
        return base

    async def stream(self, /, **inputs: Any) -> AsyncIterator[Prediction]:
        provider = self._provider or self._get_provider_with_defaults()
        # Apply per-call model override for streams too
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

    # -----------------------------
    # Sync convenience
    # -----------------------------
    def run(self, /, **inputs: Any) -> Prediction:
        """Synchronous convenience wrapper; mirrors __call__ but blocks.

        Uses provider.predict(...) which routes to a sync path in non-async
        contexts. Helpful for small scripts and quickstarts.
        """
        provider = self._provider or self._get_provider_with_defaults()
        # Apply model override for sync path too
        if self._model_override:
            try:
                provider.model = self._model_override
            except Exception:
                pass
        adapter = self._adapter
        if adapter is None and self._adapter_format is not None:
            sig_for_adapter = self._signature_arg()
            adapter = provider.get_adapter(
                signature=sig_for_adapter,
                adapter_format=self._adapter_format,
            )
        sig_for_call = self._signature_arg()
        merged_generation = self._merge_default_generation_params(self._generation_params)
        # Delegate to provider.predict which handles sync/async appropriately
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

    # -----------------------------
    # Demos convenience
    # -----------------------------
    def with_demos(self, demos: list[dict[str, Any]]) -> Predict:
        """Return a copy of this Predict with demos attached to the signature instance.

        Each demo is expected to be a dict with either keys {input: {...}, output: {...}}
        or merged input+output field keys.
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
            demos=list(demos or []),
        )

    # -----------------------------
    # Batch convenience
    # -----------------------------
    async def batch(
        self,
        items: list[dict[str, Any]],
        *,
        concurrency: int | None = None,
    ) -> list[Prediction]:
        """Run multiple inputs concurrently and return a list of Predictions.

        - `items` is a list of input dicts keyed by input field names.
        - `concurrency` optionally limits concurrent requests.
        """
        import asyncio as _asyncio

        if not items:
            return []

        sem = _asyncio.Semaphore(concurrency or len(items))

        async def _one(inp: dict[str, Any]) -> Prediction:
            async with sem:
                return await self(**inp)

        return await _asyncio.gather(*[_one(i) for i in items])

    def with_instructions(self, instructions: str) -> Predict:
        """
        Return a copy of this Predict with the signature updated to include
        default instructions (class-based) or instance-level instructions.
        """
        sig = self._signature
        updated_sig: Signature | DynamicSignature | type[Signature]

        if isinstance(sig, type) and issubclass(sig, Signature):
            updated_sig = sig.with_instructions(instructions)
        else:
            # Instance or DynamicSignature: set instance instructions
            # Make a shallow copy if possible to avoid mutating shared state
            try:
                import copy

                sig_copy = copy.copy(sig)
            except Exception:
                sig_copy = sig
            # Assign directly for clarity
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
        )

    # -----------------------------
    # Helpers
    # -----------------------------
    def _get_provider_with_defaults(self) -> BaseProvider:
        """
        Resolve provider using explicit instance, default registry, or env.
        Priority: explicit instance (already handled) → default registry → env
        """
        # Ensure environment variables from .env are available before detection
        try:
            from ..providers.credentials import load_dotenv_if_missing as _load_dotenv

            _load_dotenv()  # no-op if .env missing; does not overwrite existing env
        except Exception:
            # Never let dotenv parsing block provider resolution
            pass
        # First, try default registry
        try:
            from ..providers.defaults import get_default as _get_default

            default_cfg = _get_default()
        except Exception:
            default_cfg = None

        if default_cfg is not None:
            # If default adapter_format is set and we don't have one, adopt it
            if (
                self._adapter is None
                and self._adapter_format is None
                and default_cfg.adapter_format is not None
            ):
                self._adapter_format = default_cfg.adapter_format
            return default_cfg.provider

        # Fallback to env-based detection (quickstart path)
        # Lazy import to keep dependencies light for users who pass a provider
        if os.getenv("OPENAI_API_KEY"):
            from typing import cast as _cast

            # Prefer a stable, inexpensive default for quickstarts
            return create_openai_provider(
                api_key=_cast(str, os.getenv("OPENAI_API_KEY")), model="gpt-4o-mini"
            )
        if os.getenv("ANTHROPIC_API_KEY"):
            from typing import cast as _cast

            # Prefer a stable, cost-effective default
            return create_anthropic_provider(
                api_key=_cast(str, os.getenv("ANTHROPIC_API_KEY")), model="claude-sonnet-4-20250514"
            )
        if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
            from typing import cast as _cast

            # google helper can read GEMINI_API_KEY/GOOGLE_API_KEY internally; pass one if present
            return create_google_provider(
                api_key=_cast(str, os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                model="gemini-2.5-flash",
            )

        raise RuntimeError(
            "No provider available. Pass provider=..., call set_default(...), or set one of "
            "OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY/GEMINI_API_KEY in environment/.env"
        )

    def _merge_default_generation_params(self, local_params: dict[str, Any]) -> dict[str, Any]:
        """Merge generation params with defaults from the default registry, if any."""
        try:
            from ..providers.defaults import get_default as _get_default

            default_cfg = _get_default()
        except Exception:
            default_cfg = None

        if default_cfg and default_cfg.generation_params:
            merged = dict(default_cfg.generation_params)
            merged.update(local_params or {})
            return merged
        return dict(local_params or {})
