from __future__ import annotations

from typing import Any


class OptunaSearch:
    """Thin wrapper for Optuna to fit the suggest/observe pattern.

    Optional dependency. If `optuna` is not installed, initialization raises ImportError.
    """

    def __init__(self, space: dict[str, Any], *, study_name: str | None = None):
        try:
            import optuna  # noqa: F401
        except Exception as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "Optuna is not installed. Install with `pip install optuna` to use OptunaSearch."
            ) from e
        self.space = space
        self.study_name = study_name
        # A real implementation would configure an optuna study and map suggest/observe

    def suggest(self, n: int = 1) -> list[dict[str, Any]]:  # pragma: no cover - example stub
        # Placeholder: not implementing without optional dependency
        return []

