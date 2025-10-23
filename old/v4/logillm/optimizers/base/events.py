from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..observability import OptimizationEvent, OptimizationEventType, OptimizationJSONLWriter


def component_id(obj: Any) -> str:
    """Return a stable component identifier 'module:qualname'."""
    mod = getattr(obj, "__module__", obj.__class__.__module__)
    name = getattr(obj, "__qualname__", obj.__class__.__qualname__)
    return f"{mod}:{name}"


@contextmanager
def stage_span(
    *,
    writer: OptimizationJSONLWriter,
    run_id: str,
    stage_type: str,
    component: Any,
    stage_id: str,
    config_snapshot: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Context manager to emit stage_start and stage_end events with component attribution."""
    writer.write(
        OptimizationEvent(
            event_type=OptimizationEventType.STAGE_START,
            run_id=run_id,
            stage_id=stage_id,
            data={
                "stage_type": stage_type,
                "component_id": component_id(component),
                "config": config_snapshot or {},
            },
        )
    )
    try:
        yield stage_id
    finally:
        writer.write(
            OptimizationEvent(
                event_type=OptimizationEventType.STAGE_END,
                run_id=run_id,
                stage_id=stage_id,
                data={
                    "stage_type": stage_type,
                    "component_id": component_id(component),
                },
            )
        )


__all__ = ["component_id", "stage_span"]
