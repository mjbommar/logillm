"""Tests for LogiLLM v3 signature base classes."""

from typing import Dict, List

import pytest

from logillm.core.signatures.base import DynamicSignature, Signature
from logillm.core.signatures.fields import (
    Input,
    Output,
)
from logillm.exceptions import DataValidationError


@pytest.mark.unit
@pytest.mark.signature
class TestSignature:
    """Test core Signature functionality."""

    def test_create_empty_signature(self):
        """Test creating an empty signature."""
        sig = Signature()

        assert sig.instructions is None
        assert sig.get_input_fields() == {}
        assert sig.get_output_fields() == {}
        assert sig.get_all_fields() == {}

    def test_create_signature_with_instructions(self):
        """Test creating signature with instructions."""
        sig = Signature(instructions="Classify text sentiment")
        assert sig.instructions == "Classify text sentiment"

    def test_signature_class_definition(self):
        """Test creating signature through class definition."""

        class ClassifySignature(Signature):
            text: str = Input(description="Text to classify")
            sentiment: str = Output(description="Predicted sentiment")
            confidence: float = Output(description="Confidence score")

        sig = ClassifySignature()

        # Test field detection
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 2

        assert "text" in input_fields
        assert "sentiment" in output_fields
        assert "confidence" in output_fields

        # Test field information
        text_field = input_fields["text"]
        assert text_field["type"] == str
        assert text_field["description"] == "Text to classify"
        assert text_field["required"] is True

        sentiment_field = output_fields["sentiment"]
        assert sentiment_field["type"] == str
        assert sentiment_field["description"] == "Predicted sentiment"
        assert sentiment_field["required"] is True

    def test_signature_with_optional_fields(self):
        """Test signature with optional fields and defaults."""

        class AnalyzeSignature(Signature):
            text: str = Input(description="Text to analyze")
            max_tokens: int = Input(100, description="Maximum tokens")
            temperature: float = Input(0.7, description="Sampling temperature")
            summary: str = Output(description="Generated summary")
            keywords: List[str] = Output([], description="Extracted keywords")

        sig = AnalyzeSignature()

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Check required vs optional fields
        assert input_fields["text"]["required"] is True
        assert input_fields["max_tokens"]["required"] is False
        assert input_fields["temperature"]["required"] is False

        # Check defaults
        assert input_fields["max_tokens"]["default"] == 100
        assert input_fields["temperature"]["default"] == 0.7
        assert output_fields["keywords"]["default"] == []

    def test_get_all_fields(self):
        """Test get_all_fields combines input and output fields."""

        class TestSignature(Signature):
            input1: str = Input()
            input2: int = Input()
            output1: str = Output()
            output2: float = Output()

        sig = TestSignature()
        all_fields = sig.get_all_fields()

        assert len(all_fields) == 4
        assert "input1" in all_fields
        assert "input2" in all_fields
        assert "output1" in all_fields
        assert "output2" in all_fields

    def test_validate_inputs_success(self):
        """Test successful input validation."""

        class TestSignature(Signature):
            text: str = Input()
            count: int = Input(5, description="Count with default")

        sig = TestSignature()

        # Test with all fields
        validated = sig.validate_inputs(text="hello world", count=10)
        assert validated["text"] == "hello world"
        assert validated["count"] == 10

        # Test with default values
        validated = sig.validate_inputs(text="hello")
        assert validated["text"] == "hello"
        assert validated["count"] == 5  # Default value

    def test_validate_inputs_missing_required(self):
        """Test validation fails with missing required field."""

        class TestSignature(Signature):
            required_text: str = Input()
            optional_count: int = Input(0)

        sig = TestSignature()

        with pytest.raises(DataValidationError) as exc_info:
            sig.validate_inputs(optional_count=5)  # Missing required_text

        error_msg = str(exc_info.value)
        assert "Required input field 'required_text' is missing" in error_msg

    def test_validate_inputs_type_coercion(self):
        """Test input validation with type coercion."""

        class TestSignature(Signature):
            count: int = Input()
            score: float = Input()
            flag: bool = Input()

        sig = TestSignature()

        validated = sig.validate_inputs(
            count="123",  # String to int
            score="45.6",  # String to float
            flag="true",  # String to bool
        )

        assert validated["count"] == 123
        assert validated["score"] == 45.6
        assert validated["flag"] is True

    def test_validate_outputs_success(self):
        """Test successful output validation."""

        class TestSignature(Signature):
            result: str = Output()
            confidence: float = Output(0.0)

        sig = TestSignature()

        validated = sig.validate_outputs(result="success", confidence=0.95)
        assert validated["result"] == "success"
        assert validated["confidence"] == 0.95

        # Test with default
        validated = sig.validate_outputs(result="success")
        assert validated["result"] == "success"
        assert validated["confidence"] == 0.0

    def test_validate_outputs_missing_required(self):
        """Test output validation fails with missing required field."""

        class TestSignature(Signature):
            required_result: str = Output()

        sig = TestSignature()

        with pytest.raises(DataValidationError) as exc_info:
            sig.validate_outputs()

        assert "Required output field 'required_result' is missing" in str(exc_info.value)

    def test_add_example(self):
        """Test adding examples to signature."""

        class TestSignature(Signature):
            text: str = Input()
            sentiment: str = Output()

        sig = TestSignature()
        sig.add_example(text="Great product!", sentiment="positive")

        # Check examples were stored
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 1

        example = sig._examples[0]
        assert example["input"] == {"text": "Great product!"}
        assert example["output"] == {"sentiment": "positive"}

    def test_add_example_validation(self):
        """Test example validation when adding."""

        class TestSignature(Signature):
            text: str = Input()
            sentiment: str = Output()

        sig = TestSignature()

        # Valid example should work
        sig.add_example(text="test", sentiment="positive")

        # Invalid input should fail
        with pytest.raises(DataValidationError):
            sig.add_example(sentiment="positive")  # Missing required text

        # Invalid output should fail
        with pytest.raises(DataValidationError):
            sig.add_example(text="test")  # Missing required sentiment

    def test_to_dict(self):
        """Test converting signature to dictionary."""

        class TestSignature(Signature):
            text: str = Input(description="Input text")
            result: str = Output(description="Output result")

        sig = TestSignature(instructions="Test signature")
        sig.add_example(text="hello", result="world")

        sig_dict = sig.to_dict()

        assert sig_dict["class_name"] == "TestSignature"
        assert sig_dict["instructions"] == "Test signature"
        assert "input_fields" in sig_dict
        assert "output_fields" in sig_dict
        assert "examples" in sig_dict

        assert "text" in sig_dict["input_fields"]
        assert "result" in sig_dict["output_fields"]
        assert len(sig_dict["examples"]) == 1

    def test_string_representation(self):
        """Test string representation of signature."""

        class ClassifySignature(Signature):
            text: str = Input()
            sentiment: str = Output()
            confidence: float = Output()

        sig = ClassifySignature()
        sig_str = str(sig)

        # Should include method name derived from class
        assert "classify(" in sig_str
        assert "text: str" in sig_str
        assert "->" in sig_str
        assert "sentiment: str" in sig_str
        assert "confidence: float" in sig_str

    def test_repr(self):
        """Test repr of signature."""

        class TestSignature(Signature):
            text: str = Input()
            result: str = Output()

        sig = TestSignature()
        sig_repr = repr(sig)

        assert sig_repr.startswith("TestSignature(")
        assert "text: str" in sig_repr
        assert "result: str" in sig_repr


@pytest.mark.unit
@pytest.mark.signature
class TestDynamicSignature:
    """Test DynamicSignature functionality."""

    def test_create_empty_dynamic_signature(self):
        """Test creating empty dynamic signature."""
        sig = DynamicSignature()

        assert sig.instructions is None
        assert sig.get_input_fields() == {}
        assert sig.get_output_fields() == {}
        assert hasattr(sig, "_dynamic_input_fields")
        assert hasattr(sig, "_dynamic_output_fields")

    def test_add_input_field(self):
        """Test adding input fields dynamically."""
        sig = DynamicSignature()

        sig.add_input_field("text", str, description="Input text", required=True)
        sig.add_input_field("count", int, description="Count", required=False, default=5)

        input_fields = sig.get_input_fields()
        assert len(input_fields) == 2

        assert "text" in input_fields
        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["description"] == "Input text"
        assert input_fields["text"]["required"] is True

        assert "count" in input_fields
        assert input_fields["count"]["type"] == int
        assert input_fields["count"]["default"] == 5
        assert input_fields["count"]["required"] is False

    def test_add_output_field(self):
        """Test adding output fields dynamically."""
        sig = DynamicSignature()

        sig.add_output_field("result", str, description="Output result")
        sig.add_output_field("confidence", float, required=False, default=0.0)

        output_fields = sig.get_output_fields()
        assert len(output_fields) == 2

        assert "result" in output_fields
        assert output_fields["result"]["type"] == str
        assert output_fields["result"]["required"] is True

        assert "confidence" in output_fields
        assert output_fields["confidence"]["type"] == float
        assert output_fields["confidence"]["default"] == 0.0

    def test_dynamic_signature_validation(self):
        """Test validation with dynamically added fields."""
        sig = DynamicSignature()
        sig.add_input_field("text", str, required=True)
        sig.add_output_field("result", str, required=True)

        # Test successful validation
        validated_inputs = sig.validate_inputs(text="hello")
        assert validated_inputs["text"] == "hello"

        validated_outputs = sig.validate_outputs(result="world")
        assert validated_outputs["result"] == "world"

        # Test validation failures
        with pytest.raises(DataValidationError):
            sig.validate_inputs()  # Missing required field

        with pytest.raises(DataValidationError):
            sig.validate_outputs()  # Missing required field

    def test_dynamic_signature_with_examples(self):
        """Test adding examples to dynamic signature."""
        sig = DynamicSignature()
        sig.add_input_field("text", str)
        sig.add_output_field("sentiment", str)

        # Add example using the method signature
        sig.add_example(text="Great!", sentiment="positive")

        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 1

        example = sig._examples[0]
        assert example["input"]["text"] == "Great!"
        assert example["output"]["sentiment"] == "positive"

    def test_mixed_static_and_dynamic_fields(self):
        """Test mixing static and dynamic field definitions."""

        class MixedSignature(DynamicSignature):
            # Static field defined in class
            text: str = Input(description="Static input field")

        sig = MixedSignature()

        # Add dynamic field
        sig.add_output_field("dynamic_result", str, description="Dynamic output field")

        all_fields = sig.get_all_fields()

        # Should have both static and dynamic fields
        assert "text" in all_fields
        assert "dynamic_result" in all_fields
        assert len(all_fields) == 2

        # Validate both field types work
        validated = sig.validate_inputs(text="test input")
        assert validated["text"] == "test input"

        validated = sig.validate_outputs(dynamic_result="test output")
        assert validated["dynamic_result"] == "test output"


@pytest.mark.unit
@pytest.mark.signature
class TestFieldValidation:
    """Test field validation edge cases and error handling."""

    def test_bool_validation_strings(self):
        """Test boolean validation with string inputs."""

        class TestSignature(Signature):
            flag: bool = Input()

        sig = TestSignature()

        # Test various true values
        for true_val in ["true", "1", "yes", "on", "True", "TRUE"]:
            validated = sig.validate_inputs(flag=true_val)
            assert validated["flag"] is True

        # Test various false values
        for false_val in ["false", "0", "no", "off", "False", "FALSE", ""]:
            validated = sig.validate_inputs(flag=false_val)
            assert validated["flag"] is False

    def test_type_validation_fallback(self):
        """Test type validation falls back gracefully."""

        class TestSignature(Signature):
            data: dict = Input()
            items: list = Input()

        sig = TestSignature()

        # Complex types should pass through without conversion
        test_dict = {"key": "value"}
        test_list = ["item1", "item2"]

        validated = sig.validate_inputs(data=test_dict, items=test_list)
        assert validated["data"] == test_dict
        assert validated["items"] == test_list

    def test_validation_error_aggregation(self):
        """Test that validation errors are properly aggregated."""

        class TestSignature(Signature):
            required1: str = Input()
            required2: str = Input()

        sig = TestSignature()

        with pytest.raises(DataValidationError) as exc_info:
            sig.validate_inputs()  # Missing both required fields

        error_msg = str(exc_info.value)
        # Should mention both missing fields
        assert "required1" in error_msg
        assert "required2" in error_msg

    def test_default_value_handling(self):
        """Test various default value scenarios."""

        class TestSignature(Signature):
            str_default: str = Input("default_string")
            int_default: int = Input(42)
            none_default: str = Input(None)

        sig = TestSignature()

        validated = sig.validate_inputs()
        assert validated["str_default"] == "default_string"
        assert validated["int_default"] == 42
        assert validated["none_default"] is None

    def test_complex_type_annotations(self):
        """Test handling of complex type annotations."""
        from typing import List, Optional

        class TestSignature(Signature):
            items: List[str] = Input()
            mapping: Dict[str, int] = Input()
            optional_value: Optional[str] = Input(None)

        sig = TestSignature()

        input_fields = sig.get_input_fields()

        # Check that complex types are preserved
        assert input_fields["items"]["type"] == List[str]
        assert input_fields["mapping"]["type"] == Dict[str, int]
        assert input_fields["optional_value"]["type"] == Optional[str]
