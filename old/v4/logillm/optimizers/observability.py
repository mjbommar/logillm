from __future__ import annotations

import difflib
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from ..logging.llm import _mask_text_common


class OptimizationEventType(str, Enum):
    RUN_START = "optimization_run_start"
    STAGE_START = "stage_start"
    TRIAL_START = "trial_start"
    TRIAL_MUTATIONS = "trial_mutations_applied"
    TRIAL_PROGRESS = "trial_evaluation_progress"
    TRIAL_RESULT = "trial_evaluation_result"
    TRIAL_END = "trial_end"
    STAGE_END = "stage_end"
    RUN_END = "optimization_run_end"


@dataclass
class Mutation:
    change_id: str
    type: str
    target: str
    rationale: str | None = None
    source: str | None = None
    from_value: Any | None = None
    to_value: Any | None = None
    context: dict[str, Any] = field(default_factory=dict)


def make_change_provider_model(
    change_id: str,
    target: str,
    *,
    from_value: dict[str, Any] | None,
    to_value: dict[str, Any] | None,
    rationale: str | None = None,
    source: str | None = None,
    context: dict[str, Any] | None = None,
) -> Mutation:
    return Mutation(
        change_id=change_id,
        type="provider_model",
        target=target,
        rationale=rationale,
        source=source,
        from_value=from_value,
        to_value=to_value,
        context=context or {},
    )


def make_change_adapter_format(
    change_id: str,
    target: str,
    *,
    from_value: dict[str, Any] | None,
    to_value: dict[str, Any] | None,
    rationale: str | None = None,
    source: str | None = None,
    context: dict[str, Any] | None = None,
) -> Mutation:
    return Mutation(
        change_id=change_id,
        type="adapter_format",
        target=target,
        rationale=rationale,
        source=source,
        from_value=from_value,
        to_value=to_value,
        context=context or {},
    )


def make_change_hyperparameters(
    change_id: str,
    target: str,
    *,
    from_value: dict[str, Any] | None,
    to_value: dict[str, Any] | None,
    rationale: str | None = None,
    source: str | None = None,
    context: dict[str, Any] | None = None,
) -> Mutation:
    return Mutation(
        change_id=change_id,
        type="hyperparameters",
        target=target,
        rationale=rationale,
        source=source,
        from_value=from_value,
        to_value=to_value,
        context=context or {},
    )


def make_change_prompt_instructions(
    change_id: str,
    target: str,
    *,
    from_text: str | None,
    to_text: str | None,
    rationale: str | None = None,
    source: str | None = None,
) -> Mutation:
    return Mutation(
        change_id=change_id,
        type="prompt_instructions",
        target=target,
        rationale=rationale,
        source=source,
        from_value=masked_text(from_text),
        to_value=masked_text(to_text),
        context={"diff": masked_diff(from_text, to_text)},
    )


def make_change_examples(
    change_id: str,
    target: str,
    *,
    from_ref: dict[str, Any] | None,
    to_ref: dict[str, Any] | None,
    rationale: str | None = None,
    source: str | None = None,
) -> Mutation:
    return Mutation(
        change_id=change_id,
        type="examples",
        target=target,
        rationale=rationale,
        source=source,
        from_value=from_ref,
        to_value=to_ref,
        context={},
    )


@dataclass
class TrialCard:
    run_id: str
    stage_id: str | None
    trial_id: str
    parent_trial_id: str | None
    applied_changes: list[Mutation] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    fitness: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms_avg: float | None = None
    errors: dict[str, int] = field(default_factory=dict)
    provider: dict[str, Any] = field(default_factory=dict)  # provider, model
    adapter: str | None = None
    output_mode: str | None = None
    mode_reason: str | None = None
    limit_clamps: dict[str, Any] = field(default_factory=dict)
    notes: str | None = None
    generation_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationEvent:
    event_type: OptimizationEventType
    timestamp: float = field(default_factory=time.time)
    event_id: str | None = None
    run_id: str | None = None
    stage_id: str | None = None
    trial_id: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "event_type": self.event_type.value,
                "timestamp": self.timestamp,
                "event_id": self.event_id,
                "run_id": self.run_id,
                "stage_id": self.stage_id,
                "trial_id": self.trial_id,
                "data": self.data,
            },
            ensure_ascii=False,
        )


class OptimizationJSONLWriter:
    """Append-only JSONL writer for optimization events.

    Keeps things simple and safe. Mask free text before writing.
    """

    def __init__(self, path: str = "logs/optim.jsonl") -> None:
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, event: OptimizationEvent) -> None:
        line = event.to_json()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def masked_text(text: str | None) -> str | None:
    return _mask_text_common(text)


def masked_diff(old: str | None, new: str | None, *, n: int = 2) -> str | None:
    if not old and not new:
        return None
    old_m = (masked_text(old) or "").splitlines(keepends=False)
    new_m = (masked_text(new) or "").splitlines(keepends=False)
    diff_lines = list(difflib.unified_diff(old_m, new_m, lineterm="", n=n))
    return "\n".join(diff_lines) if diff_lines else None


# ------------------------- Reproducibility helpers -------------------------


def _sha256_text(text: str) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def compute_dataset_hash(dataset: list[dict[str, Any]] | list[Any]) -> str:
    """Compute a lightweight hash for a dataset.

    For dict items, it prefers 'id', then concatenates common fields like 'text' and 'category'.
    """
    joined = []
    for i, item in enumerate(dataset):
        if isinstance(item, dict):
            ident = str(item.get("id", i))
            text = str(item.get("text") or item.get("ticket") or item.get("message") or "")
            label = str(item.get("category") or item.get("label") or item.get("reference") or "")
            joined.append(f"{ident}|{text}|{label}")
        else:
            joined.append(str(item))
    return _sha256_text("\n".join(joined))


def build_reproduce_recipe(
    *,
    provider: Any,
    signature_name: str,
    adapter: str,
    instructions: str | None,
    dataset_hash: str,
    generation_params: dict[str, Any] | None = None,
    applied_changes: list[Mutation] | None = None,
) -> dict[str, Any]:
    """Create a compact recipe to reproduce a trial."""
    recipe = {
        "provider": getattr(provider, "provider_type", None).value
        if getattr(provider, "provider_type", None)
        else None,
        "model": getattr(provider, "model", None),
        "signature": signature_name,
        "adapter": adapter,
        "instructions_hash": _sha256_text(instructions or ""),
        "dataset_hash": dataset_hash,
    }
    if generation_params:
        recipe["generation_params"] = dict(generation_params)
    if applied_changes:
        recipe["applied_changes"] = [asdict(m) for m in applied_changes]
    return recipe
