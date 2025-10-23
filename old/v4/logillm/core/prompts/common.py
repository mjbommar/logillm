from __future__ import annotations

from collections.abc import Iterable


def classification_json_instructions(categories: Iterable[str]) -> str:
    """Build robust, explicit JSON instructions for classification tasks.

    - Enumerates allowed labels
    - Requires a JSON object with field 'category'
    - Keeps language simple to reduce parse errors
    """
    cats = ", ".join(str(c) for c in categories)
    return (
        "You are a classifier. Label the support ticket into exactly one category.\n"
        f"Choose ONLY from: {cats}.\n"
        "Return a JSON object with field 'category' set to the chosen category."
    )


__all__ = ["classification_json_instructions"]
