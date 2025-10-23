import pytest

from logillm.core.aggregation import majority
from logillm.core.types import Prediction


def test_majority_with_list_of_dicts():
    completions = [{"answer": "2"}, {"answer": "2"}, {"answer": "3"}]
    result = majority(completions)
    assert result.success is True
    assert result.outputs["answer"] == "2"
    assert result.metadata.get("completions_count") == 3


def test_majority_with_field_override():
    completions = [
        {"answer": "2", "other": "1"},
        {"answer": "2", "other": "1"},
        {"answer": "3", "other": "2"},
    ]
    result = majority(completions, field="other")
    assert result.outputs["other"] == "1"


def test_majority_with_normalization():
    # Values differ by whitespace/casing/punctuation
    completions = [
        {"answer": "  Two!"},
        {"answer": "two"},
        {"answer": "three"},
    ]
    result = majority(completions)  # uses default normalizer
    # Compare normalized value equals "two"
    from logillm.core.aggregation import _default_normalize_text

    assert _default_normalize_text(result.outputs["answer"]) == "two"


def test_majority_tie_returns_first():
    completions = [{"answer": "2"}, {"answer": "3"}, {"answer": "4"}]
    result = majority(completions)
    # In a tie, earlier completions are prioritized (here, "2")
    assert result.outputs["answer"] == "2"


def test_majority_with_prediction_list():
    preds = [
        Prediction(outputs={"answer": "A"}),
        Prediction(outputs={"answer": "B"}),
        Prediction(outputs={"answer": "A"}),
    ]
    result = majority(preds)
    # Ensure input completions captured in metadata and order preserved
    assert isinstance(result.metadata.get("completions"), list)
    assert result.metadata["completions"][0]["answer"] == "A"
    assert result.outputs["answer"] == "A"


def test_majority_with_prediction_completions_in_metadata():
    base = Prediction(outputs={"answer": "unused"})
    base.metadata["completions"] = [
        {"answer": "X"},
        {"answer": "Y"},
        {"answer": "X"},
    ]
    result = majority(base)
    assert result.outputs["answer"] == "X"


def test_majority_invalid_input_raises():
    with pytest.raises(TypeError):
        majority(object())
