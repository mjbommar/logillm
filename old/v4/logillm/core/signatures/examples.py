"""
LogiLLM v3 Examples System

First-class examples support with validation and management.
Examples are central to LogiLLM's few-shot learning approach.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from ...exceptions import DataValidationError
from .base import Signature


@dataclass
class Example:
    """A single input/output example for a signature."""

    input: dict[str, Any]
    output: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    example_id: str | None = None

    def __post_init__(self):
        if self.example_id is None:
            self.example_id = self._generate_id()

    def _generate_id(self) -> str:
        content = json.dumps({"input": self.input, "output": self.output}, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()[:8]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "output": self.output,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "example_id": self.example_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Example:
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.now()

        return cls(
            input=data["input"],
            output=data["output"],
            metadata=data.get("metadata", {}),
            created_at=created_at,
            example_id=data.get("example_id"),
        )

    def validate_against_signature(self, signature: Signature) -> list[str]:
        """Validate this example against a signature."""
        errors = []

        try:
            signature.validate_inputs(**self.input)
        except DataValidationError as e:
            errors.append(f"Input validation failed: {e}")

        try:
            signature.validate_outputs(**self.output)
        except DataValidationError as e:
            errors.append(f"Output validation failed: {e}")

        return errors

    def __str__(self) -> str:
        return (
            f"Example({self.example_id}): {list(self.input.keys())} -> {list(self.output.keys())}"
        )


class ExampleSet:
    """A collection of examples with utilities for management and analysis."""

    def __init__(self, examples: list[Example] | None = None):
        self.examples: list[Example] = examples or []

    def add(
        self,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> Example:
        """Add a new example."""
        example = Example(input=input_data, output=output_data, metadata=metadata or {})
        self.examples.append(example)
        return example

    def add_example(self, example: Example) -> None:
        """Add an existing Example object."""
        self.examples.append(example)

    def remove(self, example_id: str) -> bool:
        """Remove example by ID."""
        for i, example in enumerate(self.examples):
            if example.example_id == example_id:
                del self.examples[i]
                return True
        return False

    def get(self, example_id: str) -> Example | None:
        """Get example by ID."""
        for example in self.examples:
            if example.example_id == example_id:
                return example
        return None

    def filter(self, predicate: Callable[[Example], bool]) -> ExampleSet:
        """Filter examples using a predicate function."""
        filtered = [ex for ex in self.examples if predicate(ex)]
        return ExampleSet(filtered)

    def validate_all(self, signature: Signature) -> dict[str, list[str]]:
        """Validate all examples against a signature."""
        results = {}
        for example in self.examples:
            errors = example.validate_against_signature(signature)
            if errors:
                results[example.example_id] = errors
        return results

    def sample(self, n: int, random_state: int | None = None) -> ExampleSet:
        """Sample n examples randomly."""
        import random

        if random_state is not None:
            random.seed(random_state)

        if n >= len(self.examples):
            return ExampleSet(self.examples.copy())

        sampled = random.sample(self.examples, n)
        return ExampleSet(sampled)

    def split(
        self, train_ratio: float = 0.8, random_state: int | None = None
    ) -> tuple[ExampleSet, ExampleSet]:
        """Split into train/test sets."""
        import random

        if random_state is not None:
            random.seed(random_state)

        shuffled = self.examples.copy()
        random.shuffle(shuffled)

        split_idx = int(len(shuffled) * train_ratio)
        train_examples = shuffled[:split_idx]
        test_examples = shuffled[split_idx:]

        return ExampleSet(train_examples), ExampleSet(test_examples)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "examples": [ex.to_dict() for ex in self.examples],
            "metadata": {"count": len(self.examples), "created_at": datetime.now().isoformat()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExampleSet:
        """Create from dictionary format."""
        examples = [Example.from_dict(ex_data) for ex_data in data["examples"]]
        return cls(examples)

    def to_jsonl(self) -> str:
        """Export as JSONL format."""
        lines = []
        for example in self.examples:
            line = {"input": example.input, "output": example.output, "metadata": example.metadata}
            lines.append(json.dumps(line))
        return "\n".join(lines)

    @classmethod
    def from_jsonl(cls, jsonl_text: str) -> ExampleSet:
        """Import from JSONL format."""
        examples = []
        for line in jsonl_text.strip().split("\n"):
            if line.strip():
                data = json.loads(line)
                example = Example(
                    input=data["input"], output=data["output"], metadata=data.get("metadata", {})
                )
                examples.append(example)
        return cls(examples)

    def deduplicate(self) -> ExampleSet:
        """Remove duplicate examples based on input/output content."""
        seen_ids = set()
        unique_examples = []

        for example in self.examples:
            if example.example_id not in seen_ids:
                seen_ids.add(example.example_id)
                unique_examples.append(example)

        return ExampleSet(unique_examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __getitem__(self, index) -> Example:
        return self.examples[index]

    def __bool__(self) -> bool:
        return len(self.examples) > 0


def create_example(
    input_data: dict[str, Any], output_data: dict[str, Any], **metadata: Any
) -> Example:
    """Create a single example."""
    return Example(input=input_data, output=output_data, metadata=metadata)


def create_examples(examples_data: list[dict[str, Any]]) -> ExampleSet:
    """Create ExampleSet from list of example dictionaries."""
    example_set = ExampleSet()

    for data in examples_data:
        example_set.add(
            input_data=data["input"], output_data=data["output"], metadata=data.get("metadata", {})
        )

    return example_set


__all__ = ["Example", "ExampleSet", "create_example", "create_examples"]
