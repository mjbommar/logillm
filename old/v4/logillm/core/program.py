from __future__ import annotations

import asyncio
from typing import Any

from ..providers.base import BaseProvider
from .parallel import majority_of_n
from .predict import Predict
from .signatures.base import Signature
from .types import AdapterFormat, StructuredOutputMode


class Program:
    """Developer-friendly wrapper over Predict with reliability options.

    Examples:
        class QA(Signature):
            question: str
            answer: str

        prog = Program(QA, provider=my_provider).with_instructions("Be concise")
        out = prog.run(question="2+2?")  # sync convenience

        # Async majority-of-N for reliability
        out = await prog.call(question="List 3 animals", majority_n=3)
    """

    def __init__(
        self,
        signature: str | type[Signature] | Signature,
        *,
        provider: BaseProvider | None = None,
        model: str | None = None,
        adapter_format: AdapterFormat | None = None,
        output_mode: StructuredOutputMode | None = None,
        system_prompt: str | None = None,
        tools: list[Any] | None = None,
        generation_params: dict[str, Any] | None = None,
    ) -> None:
        # Prefer Chat adapter for developer ergonomics in Program unless explicitly specified
        from .types import AdapterFormat as _AF

        self._predict = Predict(
            signature,
            provider=provider,
            model=model,
            adapter_format=adapter_format or _AF.CHAT,
            output_mode=output_mode,
            system_prompt=system_prompt,
            tools=tools,
            generation_params=generation_params,
        )

    def with_instructions(self, instructions: str) -> Program:
        return Program.from_predict(self._predict.with_instructions(instructions))

    @classmethod
    def from_predict(cls, p: Predict) -> Program:
        obj = cls.__new__(cls)
        obj._predict = p
        return obj

    def run(self, /, **inputs: Any):
        """Sync convenience path; single pass (no parallel)."""
        return self._predict.run(**inputs)

    async def call(
        self,
        /,
        *,
        retries: int | None = None,
        majority_n: int | None = None,
        **inputs: Any,
    ):
        """Async call with optional retries and majority-of-N aggregation."""
        if majority_n and majority_n > 1:
            # Prefer parallel majority-of-N when requested. Ensure a sane
            # token budget so models can follow instructions even with empty inputs.
            base = self._predict
            try:
                # Create a shallow clone with a minimal max_tokens if unspecified
                gp = dict(getattr(base, "_generation_params", {}) or {})
                if "max_tokens" not in gp and "max_output_tokens" not in gp:
                    gp["max_tokens"] = 64
                from .types import AdapterFormat as _AF

                # Prefer a slightly stronger model for reliability if OpenAI
                _model_override = getattr(base, "_model_override", None)
                try:
                    from ..core.types import ProviderType as _PT
                    from ..providers.base import BaseProvider as _BP

                    if (
                        isinstance(base.provider, _BP)
                        and getattr(base.provider, "provider_type", None) == _PT.OPENAI
                    ):
                        _model_override = _model_override or "gpt-4o"
                except Exception:
                    pass

                clone = Predict(
                    base.signature,
                    provider=base.provider,
                    model=_model_override,
                    adapter=getattr(base, "_adapter", None),
                    # Prefer CHAT for majority voting to encourage natural text outputs
                    adapter_format=_AF.CHAT,
                    output_mode=getattr(base, "_output_mode", None),
                    system_prompt=getattr(base, "_system_prompt", None),
                    tools=list(getattr(base, "_tools", []) or []),
                    generation_params=gp,
                )
            except Exception:
                clone = base
            # If inputs are effectively empty, seed the first input with instructions
            eff_inputs = dict(inputs)
            try:

                def _is_empty(v: Any) -> bool:
                    return v is None or (isinstance(v, str) and not v.strip())

                if not eff_inputs or all(_is_empty(v) for v in eff_inputs.values()):
                    sig = getattr(base, "_signature", None)

                    def _extract_instructions(signature_obj: Any) -> str | None:
                        """Best-effort retrieval of default instructions from signature."""
                        try:
                            if signature_obj is None:
                                return None
                            if isinstance(signature_obj, type):
                                # Prefer explicit attribute, then model field default
                                direct = getattr(signature_obj, "instructions", None)
                                if direct:
                                    return direct
                                field_info = getattr(signature_obj, "model_fields", {}).get(
                                    "instructions"
                                )
                                if field_info is not None:
                                    return getattr(field_info, "default", None)
                                return None
                            # Instance path
                            direct = getattr(signature_obj, "instructions", None)
                            if direct:
                                return direct
                            field_info = getattr(signature_obj.__class__, "model_fields", {}).get(
                                "instructions"
                            )
                            if field_info is not None:
                                return getattr(field_info, "default", None)
                        except Exception:
                            return None
                        return None

                    instr = _extract_instructions(sig)

                    # Pick the first input field name
                    try:
                        if isinstance(sig, type):
                            input_fields = sig().get_input_fields()
                        else:
                            input_fields = sig.get_input_fields() if sig is not None else {}
                        first_name = next(iter(input_fields.keys()), None)
                    except Exception:
                        first_name = None
                    if first_name and instr and isinstance(instr, str) and instr.strip():
                        eff_inputs[first_name] = instr.strip()
            except Exception:
                pass

            target_field: str | None = None
            try:
                sig_for_field = getattr(base, "_signature", None)
                if sig_for_field is not None:
                    if isinstance(sig_for_field, type):
                        sig_instance = sig_for_field()
                    else:
                        sig_instance = sig_for_field
                    get_outputs = getattr(sig_instance, "get_output_fields", None)
                    if callable(get_outputs):
                        output_fields = get_outputs()
                        if output_fields:
                            target_field = next(reversed(output_fields.keys()))
            except Exception:
                target_field = None

            if target_field:
                return await majority_of_n(clone, n=majority_n, field=target_field, **eff_inputs)
            return await majority_of_n(clone, n=majority_n, **eff_inputs)

        attempts = max(1, int(retries or 1))
        last_exc: Exception | None = None
        for _ in range(attempts):
            try:
                return await self._predict(**inputs)
            except Exception as e:  # pragma: no cover - exercised in integration if any transient
                last_exc = e
                await asyncio.sleep(0.1)
        if last_exc:
            raise last_exc
        raise RuntimeError("Program.call failed without exception")


__all__ = ["Program"]
