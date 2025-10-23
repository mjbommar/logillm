from __future__ import annotations

from typing import Any

from ...signatures.fields import Output


def _with_type_hint(default: Any, *, description: str | None, type_hint: str, **kwargs: Any):
    meta = kwargs.pop("metadata", {}) or {}
    meta["logillm_type_hint"] = type_hint
    return Output(default=default, description=description, metadata=meta, **kwargs)


def CitationOutput(default: Any = ..., *, description: str | None = None, **kwargs: Any):
    return _with_type_hint(default, description=description, type_hint="citation", **kwargs)


def DocumentOutput(default: Any = ..., *, description: str | None = None, **kwargs: Any):
    return _with_type_hint(default, description=description, type_hint="document", **kwargs)


def HistoryOutput(default: Any = ..., *, description: str | None = None, **kwargs: Any):
    return _with_type_hint(default, description=description, type_hint="history", **kwargs)


def CodeOutput(default: Any = ..., *, description: str | None = None, **kwargs: Any):
    return _with_type_hint(default, description=description, type_hint="code", **kwargs)


__all__ = [
    "CitationOutput",
    "DocumentOutput",
    "HistoryOutput",
    "CodeOutput",
]
