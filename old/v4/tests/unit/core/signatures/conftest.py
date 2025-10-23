"""Shared fixtures for LogiLLM v3 signature system tests."""

from typing import Any, Dict, List
from unittest.mock import Mock

import pytest

from logillm.core.signatures.base import DynamicSignature, Signature
from logillm.core.signatures.examples import Example, ExampleSet
from logillm.core.signatures.fields import Input, Output


@pytest.fixture
def simple_signature():
    """Simple signature with basic input/output fields."""

    class SimpleSignature(Signature):
        text: str = Input(description="Input text to classify")
        sentiment: str = Output(description="Predicted sentiment")

    return SimpleSignature(instructions="Classify text sentiment")


@pytest.fixture
def complex_signature():
    """Complex signature with multiple fields and types."""

    class ComplexSignature(Signature):
        # Input fields
        text: str = Input(description="Input text", required=True)
        max_tokens: int = Input(100, description="Max response tokens", required=False)
        temperature: float = Input(0.7, description="Sampling temperature", required=False)
        include_confidence: bool = Input(
            False, description="Include confidence scores", required=False
        )

        # Output fields
        sentiment: str = Output(description="Predicted sentiment")
        confidence: float = Output(description="Confidence score", required=False)
        keywords: List[str] = Output([], description="Extracted keywords")

    return ComplexSignature(
        instructions="Analyze text with multiple outputs",
    )


@pytest.fixture
def dynamic_signature():
    """Dynamic signature built programmatically."""
    sig = DynamicSignature(instructions="Dynamic signature for testing")

    # Add input fields
    sig.add_input_field("text", str, description="Input text", required=True)
    sig.add_input_field("count", int, description="Count parameter", required=False, default=5)
    sig.add_input_field(
        "threshold", float, description="Threshold value", required=False, default=0.5
    )

    # Add output fields
    sig.add_output_field("result", str, description="Processing result", required=True)
    sig.add_output_field("score", float, description="Quality score", required=False, default=0.0)

    return sig


@pytest.fixture
def signature_with_examples():
    """Signature with example data."""

    class ExampleSignature(Signature):
        text: str = Input()
        sentiment: str = Output()

    sig = ExampleSignature(instructions="Classify sentiment")

    # Add examples using the signature's add_example method
    sig.add_example(text="I love this product!", sentiment="positive")
    sig.add_example(text="This is terrible.", sentiment="negative")
    sig.add_example(text="It's okay, nothing special.", sentiment="neutral")

    return sig


@pytest.fixture
def sample_examples():
    """Sample examples for testing."""
    return [
        Example(
            input={"text": "Great product!"},
            output={"sentiment": "positive"},
            metadata={"source": "test", "confidence": 0.9},
        ),
        Example(
            input={"text": "Terrible service"},
            output={"sentiment": "negative"},
            metadata={"source": "test", "confidence": 0.8},
        ),
        Example(
            input={"text": "Average quality"},
            output={"sentiment": "neutral"},
            metadata={"source": "test", "confidence": 0.6},
        ),
    ]


@pytest.fixture
def example_set(sample_examples):
    """ExampleSet with sample data."""
    return ExampleSet(sample_examples)


@pytest.fixture
def test_function():
    """Simple test function for decorator tests."""

    def classify_text(text: str, threshold: float = 0.5) -> str:
        """Classify text sentiment."""
        positive_words = ["good", "great", "excellent", "amazing", "love", "wonderful"]
        negative_words = ["bad", "terrible", "awful", "hate", "horrible", "disgusting"]

        text_lower = text.lower()
        positive_score = sum(1 for word in positive_words if word in text_lower)
        negative_score = sum(1 for word in negative_words if word in text_lower)

        confidence = abs(positive_score - negative_score) / max(len(text.split()), 1)

        if confidence >= threshold:
            return "positive" if positive_score > negative_score else "negative"
        else:
            return "neutral"

    return classify_text


@pytest.fixture
def test_class():
    """Simple test class for decorator tests."""

    class TextClassifier:
        """Text classification class."""

        def __init__(self, model_name: str = "default"):
            self.model_name = model_name

        def __call__(self, text: str, confidence_threshold: float = 0.5) -> str:
            """Classify text."""
            # Simple rule-based classification
            if any(word in text.lower() for word in ["good", "great", "love", "excellent"]):
                return "positive"
            elif any(word in text.lower() for word in ["bad", "terrible", "hate", "awful"]):
                return "negative"
            else:
                return "neutral"

        def analyze(self, text: str, detailed: bool = False) -> Dict[str, Any]:
            """Alternative classification method."""
            sentiment = self(text)
            result = {"sentiment": sentiment}
            if detailed:
                result["confidence"] = 0.85
                result["word_count"] = len(text.split())
            return result

    return TextClassifier


@pytest.fixture
def mock_callable():
    """Mock callable for testing."""
    mock = Mock()
    mock.return_value = "test_result"
    mock.__name__ = "mock_function"
    mock.__doc__ = "Mock function for testing"
    return mock


@pytest.fixture
def signature_strings():
    """Various signature string formats for parser testing."""
    return {
        # Method style
        "method_simple": "classify(text: str) -> sentiment: str",
        "method_complex": "analyze(text: str, max_tokens: int = 100, temperature: float = 0.7) -> sentiment: str, confidence: float, keywords: list",
        "method_no_output": "preprocess(text: str, clean: bool = True)",
        # Arrow style
        "arrow_simple": "text: str -> sentiment: str",
        "arrow_complex": "text: str, temperature: float = 0.7 -> sentiment: str, confidence: float",
        "arrow_out_prefix": "text: str -> out_sentiment: str, out_confidence: float",
        # Legacy style
        "legacy_simple": "text, context, max_tokens",
        # Complex types
        "complex_types": "data: list[str], config: dict[str, Any] -> result: Optional[str]",
        "union_types": "text: Union[str, None], count: int | float -> sentiment: str",
    }


@pytest.fixture
def invalid_signature_strings():
    """Invalid signature strings for error testing."""
    return [
        "invalid syntax here",
        "classify(text: str) -> -> sentiment: str",  # Double arrow
        "classify(123invalid: str) -> sentiment: str",  # Invalid field name
        "classify(text: str) -> 456invalid: str",  # Invalid output name
        "",  # Empty string
        "   ",  # Whitespace only
        "classify(text: str",  # Unclosed parenthesis
        "classify text: str) -> sentiment: str",  # Missing opening paren
        "text: -> result: str",  # Missing input type
        "text: str -> : str",  # Missing output name
    ]


@pytest.fixture
def validation_test_data():
    """Test data for validation scenarios."""
    return {
        "valid_inputs": {
            "text": "Hello world",
            "max_tokens": 100,
            "temperature": 0.7,
            "include_confidence": True,
        },
        "valid_outputs": {
            "sentiment": "positive",
            "confidence": 0.95,
            "keywords": ["hello", "world"],
        },
        "invalid_inputs": {
            "missing_required": {},  # Missing required field
            "wrong_type": {"text": 123},  # Wrong type
            "unexpected_field": {"text": "hello", "invalid_field": "value"},
        },
        "invalid_outputs": {
            "missing_required": {},  # Missing required output
            "wrong_type": {"sentiment": 123},  # Wrong type
            "unexpected_field": {"sentiment": "positive", "invalid_field": "value"},
        },
    }


@pytest.fixture
def custom_types():
    """Custom types for parser testing."""
    from typing import Dict, List, Optional, Union

    return {
        "CustomStr": str,
        "CustomList": List,
        "CustomDict": Dict,
        "Optional": Optional,
        "Union": Union,
        "List": List,
        "Dict": Dict,
    }


@pytest.fixture
def multimodal_signature():
    """Signature for multimodal (text + image) processing."""

    class MultimodalSignature(Signature):
        # Text inputs
        text_prompt: str = Input(description="Text prompt for analysis")

        # Image inputs (represented as bytes for testing)
        image_data: bytes = Input(description="Image data")

        # Configuration
        max_tokens: int = Input(100, description="Maximum tokens in response")
        temperature: float = Input(0.7, description="Sampling temperature")

        # Outputs
        description: str = Output(description="Image description")
        text_analysis: str = Output(description="Text analysis result")
        combined_insight: str = Output(description="Combined multimodal insight")
        confidence: float = Output(0.0, description="Overall confidence score")

    return MultimodalSignature(
        instructions="Analyze text and image together for comprehensive understanding"
    )


@pytest.fixture
def performance_signature():
    """Large signature for performance testing."""
    sig = DynamicSignature(instructions="Large signature for performance testing")

    # Add many fields
    for i in range(20):
        sig.add_input_field(
            f"input_param_{i}",
            str,
            description=f"Input parameter {i}",
            required=i % 3 == 0,
            default=f"default_{i}" if i % 3 != 0 else None,
        )

    for i in range(15):
        sig.add_output_field(
            f"output_field_{i}",
            str,
            description=f"Output field {i}",
            required=i < 10,  # First 10 are required
        )

    return sig


# Pytest markers for organizing tests
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.signature = pytest.mark.signature
pytest.mark.performance = pytest.mark.performance
