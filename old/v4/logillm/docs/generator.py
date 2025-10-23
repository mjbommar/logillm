"""
Documentation generator for the Model Capability Matrix.

Generates Markdown and JSON summaries of the model registry so that
developers and optimizers can quickly review capabilities, modalities,
and token limits to choose the best provider/model per module.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from typing import Literal

from ..providers.registry import (
    ModelRegistryEntry,
    get_limits,
    get_modalities,
    registry,
)


def _iter_models(include_deprecated: bool = False) -> Iterable[ModelRegistryEntry]:
    """Iterate through models in the registry with optional filtering."""
    return registry.list_all_models(include_deprecated=include_deprecated)


def _bool_emoji(value: bool) -> str:
    return "✅" if value else "❌"


def generate_capability_matrix_md(include_deprecated: bool = False) -> str:
    """Generate a Markdown capability matrix from the registry.

    Columns include provider, model, tier, capabilities (tools/native-json/streaming),
    modalities, token limits, and pricing.
    """
    headers = [
        "Provider",
        "Model",
        "Display Name",
        "Tier",
        "Tools",
        "Native JSON",
        "Streaming",
        "Image In",
        "Audio In",
        "Audio Out",
        "Context",
        "Output",
        "Input $/1M",
        "Output $/1M",
        "Release",
        "Deprecated",
        "Beta",
    ]

    lines = [
        "# Model Capability Matrix",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for entry in _iter_models(include_deprecated=include_deprecated):
        caps = entry.capabilities
        mods = get_modalities(entry.model_name)
        limits = get_limits(entry.model_name)
        row = [
            entry.provider.value,
            entry.model_name,
            entry.display_name,
            entry.tier.value,
            _bool_emoji(bool(caps.supports_function_calling)),
            _bool_emoji(bool(caps.supports_json_mode)),
            _bool_emoji(bool(caps.supports_streaming)),
            _bool_emoji(bool(mods.get("image_input", False))),
            _bool_emoji(bool(mods.get("audio_input", False))),
            _bool_emoji(bool(mods.get("audio_output", False))),
            str(limits.get("max_context_tokens")),
            str(limits.get("max_output_tokens")),
            f"{entry.pricing.input_price_per_1m:.2f}",
            f"{entry.pricing.output_price_per_1m:.2f}",
            (entry.release_date or ""),
            _bool_emoji(bool(entry.deprecated)),
            _bool_emoji(bool(entry.beta)),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def generate_capability_matrix_json(include_deprecated: bool = False) -> str:
    """Generate a JSON capability matrix summary.

    Exposes fields useful for optimizers: capabilities, modalities, token limits,
    and pricing in a consistent machine-readable format.
    """
    import json

    records: list[dict] = []
    for entry in _iter_models(include_deprecated=include_deprecated):
        caps = entry.capabilities
        mods = get_modalities(entry.model_name)
        limits = get_limits(entry.model_name)
        record = {
            "provider": entry.provider.value,
            "model": entry.model_name,
            "display_name": entry.display_name,
            "tier": entry.tier.value,
            "capabilities": {
                "supports_tools": bool(caps.supports_tools),
                "supports_function_calling": bool(caps.supports_function_calling),
                "supports_native_structured_output": bool(caps.supports_json_mode),
                "supports_streaming": bool(caps.supports_streaming),
            },
            "modalities": mods,
            "limits": limits,
            "pricing": {
                "input_price_per_1m": entry.pricing.input_price_per_1m,
                "output_price_per_1m": entry.pricing.output_price_per_1m,
                "currency": entry.pricing.currency,
            },
            "release_date": entry.release_date,
            "deprecated": entry.deprecated,
            "beta": entry.beta,
            # Provide full capability detail for advanced tooling if needed
            "_capabilities_full": asdict(caps),
        }
        records.append(record)

    return json.dumps({"models": records}, indent=2)


def generate_capability_matrix(
    fmt: Literal["md", "json"] = "md",
    include_deprecated: bool = False,
) -> str:
    """Generate capability matrix in the requested format.

    Args:
        fmt: "md" for Markdown, "json" for JSON
        include_deprecated: Include deprecated models when True
    """
    if fmt == "md":
        return generate_capability_matrix_md(include_deprecated=include_deprecated)
    if fmt == "json":
        return generate_capability_matrix_json(include_deprecated=include_deprecated)
    raise ValueError("Unsupported format; use 'md' or 'json'")
