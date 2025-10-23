from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from typing import Any, Protocol

from .types import Prediction


class StreamingListener(Protocol):
    def on_start(self, info: dict[str, Any]) -> None: ...
    def on_chunk(self, chunk: Prediction) -> None: ...
    def on_complete(self, final: Prediction) -> None: ...
    def on_error(self, error: Exception) -> None: ...


class PrintListener:
    def on_start(self, info: dict[str, Any]) -> None:  # pragma: no cover
        pass

    def on_chunk(self, chunk: Prediction) -> None:  # pragma: no cover
        pass

    def on_complete(self, final: Prediction) -> None:  # pragma: no cover
        pass

    def on_error(self, error: Exception) -> None:  # pragma: no cover
        pass


async def stream_with_listeners(
    source: AsyncIterator[Prediction],
    listeners: Iterable[StreamingListener],
    *,
    start_info: dict[str, Any] | None = None,
) -> AsyncIterator[Prediction]:
    """Wrap an async stream of Prediction and notify listeners.

    Does not alter provider APIs; wrap provider.predict_stream(...) with this.
    """
    listeners = list(listeners)
    info = start_info or {}
    for l in listeners:
        try:
            l.on_start(info)
        except Exception:
            pass
    last: Prediction | None = None
    try:
        async for chunk in source:
            last = chunk
            for l in listeners:
                try:
                    l.on_chunk(chunk)
                except Exception:
                    pass
            yield chunk
        if last is not None:
            for l in listeners:
                try:
                    l.on_complete(last)
                except Exception:
                    pass
    except Exception as e:  # pragma: no cover - integration surfaced
        for l in listeners:
            try:
                l.on_error(e)
            except Exception:
                pass
        raise


__all__ = ["StreamingListener", "PrintListener", "stream_with_listeners"]
