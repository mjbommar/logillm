"""
Starter API: llm.text / llm.struct / llm.classify / llm.agent / llm.parallel

Lightweight, friendly helpers over Predict that keep common tasks simple.

Design:
- Sync-first functions that return plain Python values by default.
- Optional `return_prediction=True` to access full Prediction with telemetry.
- Provider/model/generation params pass-through for control when needed.
- Schema convenience: accept dataclasses, Pydantic models, or Signatures.
"""

from __future__ import annotations

import mimetypes
import os
from collections.abc import Iterable
from dataclasses import fields as dc_fields
from dataclasses import is_dataclass
from typing import Any, Tuple, Union

from .core.adapters.types.models import ImageInput
from .core.parallel import Parallel as _Parallel
from .core.predict import Predict
from .core.signatures import Signature
from .core.signatures.factory import SignatureFactory
from .core.types import AdapterFormat, Prediction
from .providers import BaseProvider
from .providers.defaults import (
    set_default as _set_default_default_provider,
)
from .providers.defaults import (
    with_default_provider as _with_default_provider,
)

_last_prediction: Prediction | None = None


def _remember(pred: Prediction) -> None:
    global _last_prediction
    _last_prediction = pred


def explain_last(pred: Prediction | None = None) -> str:
    """
    Return a compact, human-readable summary of the last Prediction.

    Includes: provider, model, output fields, success/error, tokens, tool_calls.
    """
    p = pred or _last_prediction
    if p is None:
        return "No prediction has been run in this session."

    md = p.metadata or {}
    usage = getattr(p, "usage", None)
    lines = []
    lines.append(f"success: {p.success}")
    if p.error:
        lines.append(f"error: {p.error}")
    prov = md.get("provider") or md.get("provider_name")
    model = md.get("model") or md.get("model_name")
    if prov:
        lines.append(f"provider: {prov}")
    if model:
        lines.append(f"model: {model}")
    out_mode = md.get("output_mode") or md.get("mode")
    if out_mode:
        lines.append(f"output_mode: {out_mode}")
    if p.outputs:
        try:
            keys = ", ".join(list(p.outputs.keys())[:6])
            lines.append(f"outputs: {keys}")
        except Exception:
            pass
    # Tool calls
    tcalls = md.get("tool_calls")
    if isinstance(tcalls, list):
        lines.append(f"tool_calls: {len(tcalls)}")
    # Usage
    if usage and hasattr(usage, "total_tokens"):
        try:
            lines.append(
                f"tokens: in={usage.prompt_tokens} out={usage.completion_tokens} total={usage.total_tokens}"
            )
        except Exception:
            pass
    return "\n".join(lines)


def _make_text_signature(output_name: str = "text"):
    """Create a simple signature: prompt -> <output_name>: str"""
    sf = SignatureFactory()
    return sf.create_simple(
        input_fields={"prompt": str},
        output_fields={output_name: str},
        instructions="You are a helpful assistant.",
    )


def _signature_from_schema(schema: Any, *, input_name: str = "text") -> Signature:
    """
    Build a Signature for structured extraction given a `schema`.

    Supported schemas:
    - LogiLLM Signature subclass/instance
    - Dataclass type
    - Pydantic BaseModel subclass
    - Dict[str, type] mapping (field name -> python type)
    """
    # If already a Signature (class or instance), return directly
    if isinstance(schema, type) and issubclass(schema, Signature):
        return schema
    if isinstance(schema, Signature):  # type: ignore[redundant-cast]
        return type(schema)

    sf = SignatureFactory()

    # Dataclass -> outputs are dataclass fields
    if isinstance(schema, type) and is_dataclass(schema):
        outputs: dict[str, type] = {f.name: f.type for f in dc_fields(schema)}  # type: ignore[arg-type]
        return sf.create_simple(
            input_fields={input_name: str},
            output_fields=outputs,
            instructions="Extract the requested structured fields from the input text.",
        )

    # Pydantic BaseModel subclass
    try:
        from pydantic import BaseModel as _PB

        if isinstance(schema, type) and issubclass(schema, _PB):  # type: ignore[arg-type]
            outputs = {}
            # model_fields available on v2+; fall back to __annotations__
            if hasattr(schema, "model_fields"):
                for name, finfo in schema.model_fields.items():  # type: ignore[attr-defined]
                    outputs[name] = getattr(finfo, "annotation", str) or str
            else:
                outputs = dict(getattr(schema, "__annotations__", {}) or {})
            # Normalize unknown annotations to str
            for k, v in list(outputs.items()):
                if v is None:
                    outputs[k] = str
            return sf.create_simple(
                input_fields={input_name: str},
                output_fields=outputs,
                instructions="Extract the requested structured fields from the input text.",
            )
    except Exception:
        pass

    # Dict[str, type]
    if isinstance(schema, dict):
        outputs = {str(k): (v or str) for k, v in schema.items()}
        return sf.create_simple(
            input_fields={input_name: str},
            output_fields=outputs,
            instructions="Extract the requested structured fields from the input text.",
        )

    # Fallback: single string output named "data"
    return sf.create_simple(
        input_fields={input_name: str},
        output_fields={"data": str},
        instructions="Extract structured information from the input text.",
    )


def text(
    prompt: str,
    *,
    provider: BaseProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    system_prompt: str | None = None,
    tools: list[Any] | None = None,
    return_prediction: bool = False,
) -> Union[str, Any]:
    """
    Generate text for a prompt.

    Returns plain string by default. Set return_prediction=True for full Prediction.
    """
    sig = _make_text_signature(output_name="text")
    predict = Predict(
        sig,
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        tools=tools,
    )
    try:
        pred = predict.run(prompt=prompt)
    except RuntimeError as e:
        msg = str(e)
        if "No provider available" in msg:
            raise RuntimeError(
                "No provider available. Set OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY or "
                "call providers.set_default(...)."
            ) from e
        raise
    _remember(pred)
    if return_prediction:
        return pred
    try:
        return pred.get_output("text")
    except Exception:
        # Fallback to first output field
        outs = pred.outputs or {}
        if outs:
            return next(iter(outs.values()))
        return ""


def struct(
    text_input: str,
    schema: Any,
    *,
    provider: BaseProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    instructions: str | None = None,
    return_prediction: bool = False,
) -> Any:
    """
    Extract structured data from `text_input` following `schema`.

    - schema can be a dataclass, Pydantic model class, Signature, or dict[name, type].
    - Returns an instance of the schema type (dataclass/pydantic) when possible,
      otherwise a dict of parsed fields. Use return_prediction=True to access
      the full Prediction.
    """
    sig = _signature_from_schema(schema, input_name="text")
    if instructions:
        try:
            sig = sig.with_instructions(instructions)  # type: ignore[attr-defined]
        except Exception:
            pass
    predict = Predict(
        sig,
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    try:
        pred = predict.run(text=text_input)
    except RuntimeError as e:
        msg = str(e)
        if "No provider available" in msg:
            raise RuntimeError(
                "No provider available. Set OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY or "
                "call providers.set_default(...)."
            ) from e
        raise
    _remember(pred)
    if return_prediction:
        return pred

    outputs = pred.outputs or {}

    # Attempt to coerce to requested schema type if possible
    if isinstance(schema, type) and is_dataclass(schema):
        try:
            return schema(**outputs)
        except Exception:
            return outputs

    try:
        from pydantic import BaseModel as _PB

        if isinstance(schema, type) and issubclass(schema, _PB):  # type: ignore[arg-type]
            try:
                return schema(**outputs)
            except Exception:
                return outputs
    except Exception:
        pass

    return outputs


def extract(
    text_input: str,
    schema: Any,
    **kwargs: Any,
) -> Any:
    """Alias for struct() for discoverability."""
    return struct(text_input, schema, **kwargs)


def classify(
    text_input: str,
    choices: Iterable[str],
    *,
    provider: BaseProvider | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    max_tokens: int | None = 32,
    return_prediction: bool = False,
) -> Union[str, Any]:
    """
    Simple classifier: returns the chosen label from `choices`.

    Set return_prediction=True to access full Prediction and confidence, etc.
    """
    sf = SignatureFactory()
    sig = sf.create_simple(
        input_fields={"text": str},
        output_fields={"label": str, "confidence": float},
        instructions=(
            "Classify the input text. Return label strictly from this set: "
            + ", ".join([repr(str(c)) for c in choices])
        ),
    )
    predict = Predict(
        sig,
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    try:
        pred = predict.run(text=text_input)
    except RuntimeError as e:
        msg = str(e)
        if "No provider available" in msg:
            raise RuntimeError(
                "No provider available. Set OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY or "
                "call providers.set_default(...)."
            ) from e
        raise
    _remember(pred)
    if return_prediction:
        return pred
    return pred.get_output("label")


def agent(
    prompt: str,
    *,
    tools: list[Any] | None = None,
    provider: BaseProvider | None = None,
    model: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    system_prompt: str | None = None,
    return_prediction: bool = False,
) -> Union[str, Any]:
    """
    Tool-using agent for a prompt. Returns answer text by default.
    """
    sf = SignatureFactory()
    sig = sf.create_simple(
        input_fields={"task": str},
        output_fields={"answer": str},
        instructions="Use tools when helpful; otherwise answer directly.",
    )
    predict = Predict(
        sig,
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        tools=tools or [],
    )
    try:
        pred = predict.run(task=prompt)
    except RuntimeError as e:
        msg = str(e)
        if "No provider available" in msg:
            raise RuntimeError(
                "No provider available. Set OPENAI_API_KEY/ANTHROPIC_API_KEY/GOOGLE_API_KEY or "
                "call providers.set_default(...)."
            ) from e
        raise
    _remember(pred)
    if return_prediction:
        return pred
    return pred.get_output("answer")


def parallel(
    exec_pairs: Iterable[Tuple[Any, Any]],
    *,
    concurrency: int | None = None,
    return_failed_examples: bool = False,
) -> Any:
    """
    Convenience wrapper around core.Parallel().run.
    Accepts an iterable of (module_or_callable, example) pairs.
    """
    par = _Parallel(concurrency=concurrency, return_failed_examples=return_failed_examples)
    return par(exec_pairs)


__all__ = [
    "text",
    "struct",
    "extract",
    "classify",
    "agent",
    "parallel",
    "explain_last",
]


def _to_image_input(image: Any) -> ImageInput:
    """Normalize various image inputs (url/path/bytes/ImageInput) to ImageInput."""
    if isinstance(image, ImageInput):
        return image
    if isinstance(image, (bytes, bytearray)):
        return ImageInput(data=bytes(image), media_type="image/png")
    if isinstance(image, str):
        s = image.strip()
        if s.lower().startswith(("http://", "https://")):
            return ImageInput(url=s)
        # treat as path if exists
        if os.path.exists(s) and os.path.isfile(s):
            with open(s, "rb") as f:
                data = f.read()
            mt, _ = mimetypes.guess_type(s)
            return ImageInput(data=data, media_type=mt or "image/png")
        # fallback assume URL
        return ImageInput(url=s)
    raise TypeError("Unsupported image argument; expected url/path/bytes/ImageInput")


def image_caption(
    image: Any,
    *,
    question: str | None = None,
    provider: BaseProvider | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    max_tokens: int | None = 96,
    return_prediction: bool = False,
) -> Union[str, Any]:
    """Describe an image using a vision-capable model.

    image may be a URL, path, bytes, or ImageInput.
    """
    sf = SignatureFactory()
    sig = sf.create_simple(
        input_fields={"prompt": str, "image": ImageInput},
        output_fields={"caption": str},
        instructions="You are a vision assistant. Use the attached image to answer the prompt concisely.",
    )
    predict = Predict(
        sig,
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    img = _to_image_input(image)
    q = question or "Describe the image."
    pred = predict.run(prompt=q, image=img)
    _remember(pred)
    if return_prediction:
        return pred
    return pred.get_output("caption")


def configure(
    provider: BaseProvider | str,
    model: str | None = None,
    *,
    adapter: AdapterFormat | None = None,
    generation_params: dict[str, Any] | None = None,
) -> None:
    """Set the process-wide default provider and options for quickstarts.

    Example:
        llm.configure('openai', model='gpt-4o-mini')
    """
    _set_default_default_provider(
        provider, model, adapter=adapter, generation_params=generation_params
    )


def with_default(
    provider: BaseProvider | str,
    model: str | None = None,
    *,
    adapter: AdapterFormat | None = None,
    generation_params: dict[str, Any] | None = None,
):
    """Context manager to temporarily set a default provider for calls inside the block."""
    return _with_default_provider(
        provider, model, adapter=adapter, generation_params=generation_params
    )
