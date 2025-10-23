"""
Aggregation utilities for LogiLLM predictions.

This module provides simple ensembling helpers (e.g., majority vote) that are
useful when running multiple completions or comparing outputs from multiple
runs/modules.

Designed to be lightweight and not impose a specific pipeline structure.
"""

from __future__ import annotations

import string
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any, Callable

from .types import Prediction


def _default_normalize_text(s: str) -> str | None:
    """Basic normalization (inspired by commonly-used EM/F1 preprocessors).

    - Unicode NFD normalization
    - Lowercase
    - Remove punctuation
    - Collapse consecutive whitespace
    Returns None if the processed string is empty.
    """
    if s is None:
        return None
    try:
        s = unicodedata.normalize("NFD", s)
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = " ".join(s.split())
        return s or None
    except Exception:
        # Be defensive; if normalization fails, fall back to str
        try:
            s2 = str(s).strip()
            return s2 or None
        except Exception:
            return None


def _as_dict_list(
    item: Any,
) -> list[dict[str, Any]]:
    """Coerce various completion-like inputs into a list[dict].

    Accepts:
    - list[dict]
    - list[Prediction] (uses .outputs)
    - object with attribute `completions` that is list[dict]
    - Prediction with metadata['completions'] as list[dict]
    - Prediction (single) — treated as [prediction.outputs]
    """
    # Already a list of dicts
    if isinstance(item, list) and item and isinstance(item[0], dict):
        return item  # type: ignore[return-value]

    # List of Predictions
    if isinstance(item, list) and item and isinstance(item[0], Prediction):  # type: ignore[arg-type]
        return [p.outputs for p in item]

    # An object with a `.completions` attribute
    if hasattr(item, "completions"):
        comps = item.completions
        if isinstance(comps, list) and comps and isinstance(comps[0], dict):
            return comps

    # Prediction with completions in metadata
    if isinstance(item, Prediction):
        comps_meta = None
        try:
            comps_meta = (item.metadata or {}).get("completions")
        except Exception:
            comps_meta = None
        if isinstance(comps_meta, list) and comps_meta and isinstance(comps_meta[0], dict):
            return comps_meta
        # Fallback to single output as a list
        return [item.outputs]

    # Unsupported — try best-effort conversion
    if isinstance(item, Iterable):  # type: ignore[arg-type]
        try:
            lst = list(item)
            if lst and isinstance(lst[0], dict):
                return lst  # type: ignore[return-value]
        except Exception:
            pass

    raise TypeError(
        "Unsupported input type for aggregation. Expected list[dict], list[Prediction], "
        "Prediction (with optional metadata['completions']), or object with .completions."
    )


def majority(
    prediction_or_completions: Any,
    *,
    normalize: Callable[[str], str | None] | None = _default_normalize_text,
    field: str | None = None,
) -> Prediction:
    """Return a new Prediction representing the majority vote among completions.

    - `prediction_or_completions` may be a list[dict], list[Prediction], a Prediction
      (optionally with metadata['completions']), or an object with `.completions`.
    - `normalize` maps field values to a canonical form for voting (None to disable).
    - `field` chooses which output field to compare (defaults to the last key of first completion).

    Tie-breaking rule: earlier completions are prioritized.
    """
    completions = _as_dict_list(prediction_or_completions)
    if not completions:
        return Prediction(success=False, error="No completions provided")

    # Determine target field
    target_field = field
    if not target_field:
        try:
            # Prefer the last key to mirror common patterns (e.g., answer is final output)
            target_field = list(completions[0].keys())[-1]
        except Exception:
            target_field = None

    if not target_field:
        return Prediction(success=False, error="Could not determine target field for aggregation")

    # Normalize function
    norm_fn: Callable[[str], str | None]
    if normalize is None:
        norm_fn = lambda x: x  # type: ignore[assignment]
    else:
        norm_fn = normalize

    # Compute normalized values for voting; ignore None normalizations
    normalized_values: list[str | None] = []
    first_index: dict[str, int] = {}
    for idx, comp in enumerate(completions):
        val = comp.get(target_field)
        val_str = None if val is None else str(val)
        norm = norm_fn(val_str) if val_str is not None else None
        normalized_values.append(norm)
        if norm is not None and norm not in first_index:
            first_index[norm] = idx

    values_for_counting = [v for v in normalized_values if v is not None]
    if not values_for_counting:
        # Fall back to unnormalized values
        values_for_counting = [str(comp.get(target_field, "")) for comp in completions]

    counts = Counter(values_for_counting)
    majority_value = max(counts, key=counts.get)

    # Find first completion matching the majority
    chosen = None
    # Choose earliest completion index for the majority value (stable tie-breaking)
    if majority_value in first_index:
        chosen = completions[first_index[majority_value]]
    else:
        # Fallback: try positional scan (unlikely)
        for comp, norm in zip(completions, normalized_values):
            if norm == majority_value:
                chosen = comp
                break
    if chosen is None:
        # Fallback without normalization
        for comp in completions:
            if str(comp.get(target_field, "")) == majority_value:
                chosen = comp
                break
    chosen = chosen or completions[0]

    # Build a Prediction carrying the chosen outputs and provenance metadata
    pred = Prediction(
        success=True,
        outputs=dict(chosen),
        metadata={
            "aggregator": "majority",
            "target_field": target_field,
            "completions_count": len(completions),
        },
    )
    # Attach original completions for traceability
    try:
        pred.metadata["completions"] = completions
    except Exception:
        pass
    return pred


__all__ = [
    "majority",
]
