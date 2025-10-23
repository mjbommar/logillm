from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .base import OptimizationResult, TrialResult


@dataclass
class OptimizationSession:
    """Minimal JSONL persistence for trials and best result."""

    path: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def _path(self) -> Path:
        return Path(self.path)

    def save(self, *, result: OptimizationResult) -> None:
        p = self._path()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best_fitness": result.best_fitness,
            "best_metrics": result.best_metrics,
            "trials": [self._trial_to_dict(t) for t in result.trials],
            "metadata": {**self.metadata, **result.metadata},
        }
        p.write_text(json.dumps(payload, indent=2))

    @staticmethod
    def _trial_to_dict(t: TrialResult) -> dict[str, Any]:
        def _mut_to_dict(m: Any) -> dict[str, Any]:
            try:
                return asdict(m)  # works if m is a dataclass or subclass instance
            except Exception:
                # Fallback for non-dataclass objects
                return {"kind": getattr(m, "kind", ""), "payload": getattr(m, "payload", {})}

        return {
            "trial": {
                "id": t.trial.id,
                "parent_id": t.trial.parent_id,
                "mutations": [_mut_to_dict(m) for m in t.trial.mutations],
                "metadata": t.trial.metadata,
            },
            "fitness": t.fitness,
            "metrics": t.metrics,
            "constraints": t.constraints,
            "duration_sec": t.duration_sec,
        }
