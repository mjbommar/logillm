"""
Program Serialization (v1)

Robust, versioned save/load for LogiLLM programs. Focuses on Predict as the
primary ergonomic entry-point, with a schema that avoids secrets and supports
forward compatibility.

Design choices:
- Versioned schema with graceful unknown-field tolerance.
- Secret-free provider spec: only provider name and model. Keys are resolved
  from environment/.env at load time.
- Signature embedded via signature.to_dict() and reconstructed as DynamicSignature.
- Adapter format and output mode stored as enums' values.
- Tools are not auto-reconstructed (callables aren’t serializable by default);
  we persist names/hints if provided and leave an extension point for resolvers.
- Generation params (temperature/top_p/max_tokens/seed, etc.) are persisted.

APIs:
- save_program(obj, path): Persist a supported program (currently Predict)
- load_program(path): Load back a working object
- serialize_predict/deserialize_predict: Lower-level helpers
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.types import AdapterFormat, StructuredOutputMode
from ..exceptions import ProviderError
from ..providers import BaseProvider
from ..providers.factory import ProviderFactory
from .signatures.base import Signature
from .signatures.factory import default_factory as signature_factory

if TYPE_CHECKING:  # pragma: no cover
    from .predict import Predict

SCHEMA_VERSION = "1"


@dataclass
class ProviderSpec:
    provider: str
    model: str | None = None


@dataclass
class AdapterSpec:
    format: str
    name: str | None = None
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class PersistedProgram:
    version: str
    program_type: str  # e.g., "Predict"
    class_path: str | None
    signature: dict[str, Any]
    provider: ProviderSpec | None
    adapter: AdapterSpec | None
    output_mode: str | None
    system_prompt: str | None
    tools: list[dict[str, Any]]
    generation_params: dict[str, Any]
    model_override: str | None
    use_cache: bool | None

    def to_json(self) -> str:
        def _to_dict(obj: Any) -> Any:
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            if isinstance(obj, dict):
                return {k: _to_dict(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_dict(v) for v in obj]
            return obj

        return json.dumps(_to_dict(self), ensure_ascii=False, indent=2)


def _class_path(obj: Any) -> str:
    return f"{obj.__class__.__module__}.{obj.__class__.__qualname__}"


def _build_provider_from_spec(spec: ProviderSpec) -> BaseProvider:
    name = (spec.provider or "").lower()
    model = spec.model

    if name == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("OPENAI_API_KEY not set for provider reconstruction")
        return ProviderFactory.create_openai(api_key=api_key, model=model)
    if name == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderError("ANTHROPIC_API_KEY not set for provider reconstruction")
        return ProviderFactory.create_anthropic(api_key=api_key, model=model)
    if name == "google":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        # google provider also supports service-account auth; if no API key, still try
        return ProviderFactory.create_google(api_key=api_key, model=model)

    raise ProviderError(f"Unknown provider in spec: {name}")


def serialize_predict(predict: Predict, include_provider: bool = True) -> PersistedProgram:  # noqa: F821
    # Import locally to avoid heavy deps at import time
    from .predict import Predict  # circular-safe

    if not isinstance(predict, Predict):
        raise TypeError("serialize_predict expects a Predict instance")

    # Normalize signature to a dict representation
    sig_any = predict.signature
    if isinstance(sig_any, type) and issubclass(sig_any, Signature):
        sig_inst = sig_any()
    else:
        sig_inst = sig_any  # Signature or DynamicSignature instance
    sig_dict = sig_inst.to_dict()

    # Provider (secret-free spec)
    provider_spec: ProviderSpec | None = None
    if include_provider and predict.provider is not None:
        pt = getattr(predict.provider, "provider_type", None)
        pname = getattr(pt, "value", None)
        provider_spec = ProviderSpec(
            provider=str(pname) if pname else "", model=predict.provider.model
        )

    # Adapter and mode
    adapter_fmt = getattr(predict, "_adapter_format", None)
    adapter_spec = AdapterSpec(format=adapter_fmt.value) if adapter_fmt else None

    output_mode = getattr(predict, "_output_mode", None)
    system_prompt = getattr(predict, "_system_prompt", None)
    # Persist tool names if present and name-like attribute exists
    tools_list = list(getattr(predict, "_tools", []) or [])
    tools: list[dict[str, Any]] = []
    for t in tools_list:
        name = None
        dotted = None
        # common conventions: name attribute or __name__ for simple callables
        if hasattr(t, "name") and isinstance(t.name, str):
            name = t.name
        elif hasattr(t, "__name__") and isinstance(t.__name__, str):
            name = t.__name__
        # dotted path if available
        try:
            if hasattr(t, "__module__") and hasattr(t, "__name__"):
                dotted = f"{t.__module__}.{t.__name__}"
        except Exception:
            dotted = None
        if name or dotted:
            spec: dict[str, Any] = {}
            if name:
                spec["name"] = name
            if dotted:
                spec["dotted"] = dotted
            tools.append(spec)

    return PersistedProgram(
        version=SCHEMA_VERSION,
        program_type="Predict",
        class_path=_class_path(predict),
        signature=sig_dict,
        provider=provider_spec,
        adapter=adapter_spec,
        output_mode=output_mode.value if output_mode else None,
        system_prompt=system_prompt,
        tools=tools,
        generation_params=dict(getattr(predict, "_generation_params", {}) or {}),
        model_override=getattr(predict, "_model_override", None),
        use_cache=getattr(predict, "_use_cache_override", None),
    )


def deserialize_predict(data: dict[str, Any]) -> Predict:  # noqa: F821
    from .predict import Predict  # circular-safe

    # Shallow schema validation with tolerance for unknown fields
    version = str(data.get("version", "1"))
    if version != SCHEMA_VERSION:
        # Forward-compat: best effort
        pass

    sig_dict = data.get("signature") or {}
    signature = signature_factory.from_dict(sig_dict)

    adapter_fmt_val = (data.get("adapter") or {}).get("format")
    adapter_format = AdapterFormat(adapter_fmt_val) if adapter_fmt_val else None
    output_mode_val = data.get("output_mode")
    output_mode = StructuredOutputMode(output_mode_val) if output_mode_val else None

    # Provider reconstruction (optional)
    provider_obj: BaseProvider | None = None
    prov_data = data.get("provider")
    if prov_data:
        provider_obj = _build_provider_from_spec(ProviderSpec(**prov_data))

    generation_params = data.get("generation_params") or {}
    model_override = data.get("model_override")
    system_prompt = data.get("system_prompt")
    use_cache = data.get("use_cache")

    # Reconstruct tools via resolver, if names are provided
    from .tools_resolver import resolve_tool_specs as _resolve_tool_specs

    tool_specs = [t for t in (data.get("tools") or []) if isinstance(t, dict)]
    resolved_tools = _resolve_tool_specs(tool_specs) if tool_specs else None

    return Predict(
        signature,
        provider=provider_obj,
        model=model_override,
        adapter=None,
        adapter_format=adapter_format,
        output_mode=output_mode,
        system_prompt=system_prompt,
        tools=resolved_tools,
        generation_params=generation_params,
        cache=use_cache,
    )


def save_program(obj: Any, path: str | Path, *, include_provider: bool = True) -> None:
    """Persist a supported program to JSON.

    Currently supports Predict. Extend in the future for other modules.
    """
    from .predict import Predict  # local import

    if isinstance(obj, Predict):
        payload = serialize_predict(obj, include_provider=include_provider)
    else:
        raise TypeError(f"Unsupported program type for serialization: {type(obj).__name__}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(payload.to_json())


def load_program(path: str | Path) -> Any:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    program_type = (data or {}).get("program_type")
    if program_type == "Predict":
        return deserialize_predict(data)
    raise TypeError(f"Unsupported program_type in persisted file: {program_type}")


__all__ = [
    "PersistedProgram",
    "ProviderSpec",
    "AdapterSpec",
    "save_program",
    "load_program",
    "serialize_predict",
    "deserialize_predict",
]
