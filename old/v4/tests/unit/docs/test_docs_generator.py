"""Unit tests for the docs capability matrix generator."""

import json

import pytest

from logillm.docs.generator import (
    generate_capability_matrix_json,
    generate_capability_matrix_md,
)


@pytest.mark.unit
def test_generate_capability_matrix_md_basic():
    md = generate_capability_matrix_md()
    assert md.startswith("# Model Capability Matrix")
    # Should contain a header row for Provider and Model
    assert "| Provider | Model | Display Name |" in md
    # Should include at least one known model name
    assert "gpt-5" in md or "gemini-2.5" in md or "claude" in md


@pytest.mark.unit
def test_generate_capability_matrix_json_basic():
    data = generate_capability_matrix_json()
    parsed = json.loads(data)
    assert "models" in parsed and isinstance(parsed["models"], list)
    if parsed["models"]:
        first = parsed["models"][0]
        assert "provider" in first
        assert "model" in first
        assert "capabilities" in first
        assert "limits" in first
        assert "pricing" in first
