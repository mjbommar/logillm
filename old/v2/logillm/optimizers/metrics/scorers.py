from __future__ import annotations

from typing import Any


class ExactMatch:
    """Exact match scorer for dicts or scalars."""

    def __call__(
        self, *, y_pred: Any, y_true: Any | None, item: dict[str, Any] | None = None
    ) -> float:
        if y_true is None:
            return 0.0

        # Dicts: all keys and values must match
        if isinstance(y_pred, dict) and isinstance(y_true, dict):
            if set(y_pred.keys()) != set(y_true.keys()):
                return 0.0
            return 1.0 if all(y_pred.get(k) == y_true.get(k) for k in y_true) else 0.0
        # Scalars/strings
        return 1.0 if y_pred == y_true else 0.0


class F1:
    """Very small token-overlap F1 for strings."""

    def __call__(
        self, *, y_pred: Any, y_true: Any | None, item: dict[str, Any] | None = None
    ) -> float:
        if not isinstance(y_pred, str) or not isinstance(y_true, str):
            return 1.0 if y_pred == y_true else 0.0
        pred_tokens = set(y_pred.lower().split())
        true_tokens = set(y_true.lower().split())
        if not pred_tokens or not true_tokens:
            return 0.0
        inter = pred_tokens & true_tokens
        precision = len(inter) / len(pred_tokens)
        recall = len(inter) / len(true_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
