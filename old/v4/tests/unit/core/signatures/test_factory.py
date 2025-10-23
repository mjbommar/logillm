"""Tests for LogiLLM v3 signature factory and introspection tools."""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import Mock

import pytest

from logillm.core.signatures.base import DynamicSignature, Signature
from logillm.core.signatures.factory import (
    SignatureFactory,
    SignatureInspector,
    create_signature,
    default_factory,
    load_signature,
    save_signature,
)
from logillm.core.signatures.fields import Input, Output
from logillm.exceptions import SignatureError


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureFactory:
    """Test SignatureFactory class."""

    def test_factory_creation(self):
        """Test creating SignatureFactory instance."""
        factory = SignatureFactory()
        assert factory.custom_types == {}

        # With custom types
        custom_types = {"MyType": str, "CustomList": list}
        factory = SignatureFactory(custom_types)
        assert factory.custom_types == custom_types

    def test_from_string_simple(self):
        """Test creating signature from simple string."""
        factory = SignatureFactory()
        sig = factory.from_string("classify(text: str) -> sentiment: str")

        assert isinstance(sig, DynamicSignature)
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "sentiment" in output_fields

    def test_from_string_with_instructions(self):
        """Test creating signature from string with instructions."""
        factory = SignatureFactory()
        instructions = "Classify text sentiment with high accuracy"

        sig = factory.from_string("text: str -> sentiment: str", instructions=instructions)

        assert sig.instructions == instructions

    def test_from_string_with_examples(self):
        """Test creating signature from string with examples."""
        factory = SignatureFactory()
        examples = [
            {"input": {"text": "Great product!"}, "output": {"sentiment": "positive"}},
            {"input": {"text": "Terrible service"}, "output": {"sentiment": "negative"}},
        ]

        sig = factory.from_string("text: str -> sentiment: str", examples=examples)

        # Check examples were added
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 2

    def test_from_function_with_annotations(self):
        """Test creating signature from function with type annotations."""
        factory = SignatureFactory()

        def classify_text(text: str, threshold: float = 0.5) -> str:
            """Classify text sentiment."""
            return "positive"

        sig = factory.from_function(classify_text)

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Classify text sentiment."

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "threshold" in input_fields
        assert input_fields["threshold"]["default"] == 0.5

        assert len(output_fields) == 1
        assert "result" in output_fields

    def test_from_function_with_custom_instructions(self):
        """Test creating signature from function with custom instructions."""
        factory = SignatureFactory()

        def process_text(text: str) -> str:
            """Original docstring."""
            return "processed"

        custom_instructions = "Custom processing instructions"
        sig = factory.from_function(process_text, instructions=custom_instructions)

        assert sig.instructions == custom_instructions

    def test_from_dict(self):
        """Test creating signature from dictionary representation."""
        factory = SignatureFactory()

        sig_data = {
            "instructions": "Test signature from dict",
            "input_fields": {
                "text": {
                    "type": "str",
                    "description": "Input text",
                    "required": True,
                    "default": None,
                },
                "count": {
                    "type": "int",
                    "description": "Count parameter",
                    "required": False,
                    "default": 5,
                },
            },
            "output_fields": {
                "result": {
                    "type": "str",
                    "description": "Output result",
                    "required": True,
                    "default": None,
                }
            },
            "examples": [
                {"input": {"text": "test", "count": 3}, "output": {"result": "processed"}}
            ],
        }

        sig = factory.from_dict(sig_data)

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Test signature from dict"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert len(output_fields) == 1

        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["description"] == "Input text"
        assert input_fields["count"]["default"] == 5

        assert output_fields["result"]["type"] == str

        # Check example was added
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 1

    def test_from_examples(self):
        """Test creating signature by inferring from examples."""
        factory = SignatureFactory()

        examples = [
            {"input": {"text": "Hello world", "count": 5}, "output": {"result": "processed"}},
            {"input": {"text": "Test", "count": 3}, "output": {"result": "done"}},
            {"input": {"text": "Another", "count": 7}, "output": {"result": "finished"}},
        ]

        sig = factory.from_examples(examples)

        assert isinstance(sig, DynamicSignature)

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Should infer fields from first example
        assert len(input_fields) == 2
        assert len(output_fields) == 1

        assert "text" in input_fields
        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["description"] == "Inferred from examples"

        assert "count" in input_fields
        assert input_fields["count"]["type"] == int

        assert "result" in output_fields
        assert output_fields["result"]["type"] == str

        # Should store all examples
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 3

    def test_from_examples_with_none_values(self):
        """Test example inference handles None values gracefully."""
        factory = SignatureFactory()

        examples = [{"input": {"text": "Hello", "optional": None}, "output": {"result": "done"}}]

        sig = factory.from_examples(examples)

        input_fields = sig.get_input_fields()

        # None values should default to str type
        assert input_fields["optional"]["type"] == str

    def test_create_empty(self):
        """Test creating empty signature."""
        factory = SignatureFactory()
        sig = factory.create_empty(instructions="Empty signature for manual setup")

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Empty signature for manual setup"
        assert len(sig.get_input_fields()) == 0
        assert len(sig.get_output_fields()) == 0

    def test_create_simple_with_lists(self):
        """Test creating simple signature with field name lists."""
        factory = SignatureFactory()

        sig = factory.create_simple(
            input_fields=["text", "count"],
            output_fields=["result", "confidence"],
            instructions="Simple signature",
        )

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Simple signature"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert len(output_fields) == 2

        # All fields should default to str type
        for field_info in input_fields.values():
            assert field_info["type"] == str
        for field_info in output_fields.values():
            assert field_info["type"] == str

    def test_create_simple_with_dicts(self):
        """Test creating simple signature with type dictionaries."""
        factory = SignatureFactory()

        sig = factory.create_simple(
            input_fields={"text": str, "count": int, "threshold": float},
            output_fields={"result": str, "score": float},
            instructions="Typed simple signature",
        )

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert input_fields["text"]["type"] == str
        assert input_fields["count"]["type"] == int
        assert input_fields["threshold"]["type"] == float

        assert output_fields["result"]["type"] == str
        assert output_fields["score"]["type"] == float

    def test_resolve_type(self):
        """Test _resolve_type method."""
        custom_types = {"MyType": dict, "CustomInt": int}
        factory = SignatureFactory(custom_types)

        # Basic types
        assert factory._resolve_type("str") == str
        assert factory._resolve_type("int") == int
        assert factory._resolve_type("list") == list

        # Custom types
        assert factory._resolve_type("MyType") == dict
        assert factory._resolve_type("CustomInt") == int

        # Unknown types default to str
        assert factory._resolve_type("UnknownType") == str

        # Non-string input
        assert factory._resolve_type(int) == int


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureInspector:
    """Test SignatureInspector class."""

    def test_analyze_signature(self):
        """Test comprehensive signature analysis."""
        # Create test signature
        sig = DynamicSignature(instructions="Test signature for analysis")
        sig.add_input_field("text", str, description="Input text", required=True)
        sig.add_input_field("count", int, description="Count param", required=False, default=5)
        sig.add_output_field("result", str, description="Output result", required=True)
        sig.add_output_field(
            "confidence", float, description="Confidence score", required=False, default=0.0
        )

        # Add examples
        sig.add_example(text="test", count=3, result="processed", confidence=0.95)
        sig.add_example(text="another", result="done", confidence=0.87)

        analysis = SignatureInspector.analyze(sig)

        # Check summary
        summary = analysis["summary"]
        assert summary["input_field_count"] == 2
        assert summary["output_field_count"] == 2
        assert summary["total_field_count"] == 4
        assert summary["has_instructions"] is True
        assert summary["example_count"] == 2
        assert summary["signature_type"] == "DynamicSignature"

        # Check input field analysis
        input_analysis = analysis["input_fields"]
        assert "text" in input_analysis
        assert "count" in input_analysis

        text_info = input_analysis["text"]
        assert text_info["type"] == "str"
        assert text_info["required"] is True
        assert text_info["has_default"] is False
        assert text_info["has_description"] is True

        count_info = input_analysis["count"]
        assert count_info["type"] == "int"
        assert count_info["required"] is False
        assert count_info["has_default"] is True
        assert count_info["has_description"] is True

        # Check output field analysis
        output_analysis = analysis["output_fields"]
        assert "result" in output_analysis
        assert "confidence" in output_analysis

        result_info = output_analysis["result"]
        assert result_info["type"] == "str"
        assert result_info["required"] is True

        confidence_info = output_analysis["confidence"]
        assert confidence_info["type"] == "float"
        assert confidence_info["required"] is False

    def test_analyze_empty_signature(self):
        """Test analyzing empty signature."""
        sig = DynamicSignature()
        analysis = SignatureInspector.analyze(sig)

        summary = analysis["summary"]
        assert summary["input_field_count"] == 0
        assert summary["output_field_count"] == 0
        assert summary["total_field_count"] == 0
        assert summary["has_instructions"] is False
        assert summary["example_count"] == 0

    def test_compare_signatures(self):
        """Test comparing two signatures."""
        # Create first signature
        sig1 = DynamicSignature()
        sig1.add_input_field("text", str)
        sig1.add_input_field("count", int)
        sig1.add_output_field("result", str)

        # Create second signature with some overlap
        sig2 = DynamicSignature()
        sig2.add_input_field("text", str)  # Common
        sig2.add_input_field("threshold", float)  # Different
        sig2.add_output_field("result", str)  # Common
        sig2.add_output_field("confidence", float)  # Different

        comparison = SignatureInspector.compare_signatures(sig1, sig2)

        # Check field differences
        field_diffs = comparison["field_differences"]

        input_diffs = field_diffs["input"]
        assert set(input_diffs["only_in_sig1"]) == {"count"}
        assert set(input_diffs["only_in_sig2"]) == {"threshold"}
        assert set(input_diffs["common"]) == {"text"}

        output_diffs = field_diffs["output"]
        assert set(output_diffs["only_in_sig1"]) == set()
        assert set(output_diffs["only_in_sig2"]) == {"confidence"}
        assert set(output_diffs["common"]) == {"result"}

        # Check compatibility
        compatibility = comparison["compatibility"]
        assert compatibility["compatible"] is False
        assert isinstance(compatibility["issues"], list)

    def test_compare_identical_signatures(self):
        """Test comparing identical signatures."""
        # Create two identical signatures
        sig1 = DynamicSignature()
        sig1.add_input_field("text", str)
        sig1.add_output_field("result", str)

        sig2 = DynamicSignature()
        sig2.add_input_field("text", str)
        sig2.add_output_field("result", str)

        comparison = SignatureInspector.compare_signatures(sig1, sig2)

        compatibility = comparison["compatibility"]
        assert compatibility["compatible"] is True

    def test_get_signature_summary(self):
        """Test getting signature summary."""
        # Empty signature
        empty_sig = DynamicSignature()
        summary = SignatureInspector.get_signature_summary(empty_sig)
        assert summary == "Empty signature"

        # Signature with fields
        sig = DynamicSignature()
        sig.add_input_field("text", str)
        sig.add_input_field("count", int)
        sig.add_output_field("result", str)
        sig.add_example(text="test", count=5, result="done")

        summary = SignatureInspector.get_signature_summary(sig)
        assert "2 inputs" in summary
        assert "1 output" in summary
        assert "1 example" in summary

        # Singular forms
        single_sig = DynamicSignature()
        single_sig.add_input_field("text", str)
        single_sig.add_output_field("result", str)

        summary = SignatureInspector.get_signature_summary(single_sig)
        assert "1 input" in summary  # Singular
        assert "1 output" in summary  # Singular


@pytest.mark.unit
@pytest.mark.signature
class TestCreateSignature:
    """Test create_signature universal function."""

    def test_create_from_string(self):
        """Test creating signature from string."""
        sig = create_signature("classify(text: str) -> sentiment: str")

        assert isinstance(sig, DynamicSignature)
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "sentiment" in output_fields

    def test_create_from_function(self):
        """Test creating signature from function."""

        def analyze_text(text: str, detailed: bool = False) -> Dict[str, Any]:
            """Analyze text and return results."""
            return {"result": "analysis"}

        sig = create_signature(analyze_text)

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Analyze text and return results."

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "detailed" in input_fields
        assert input_fields["detailed"]["default"] is False

        assert len(output_fields) == 1
        assert "result" in output_fields

    def test_create_from_dict(self):
        """Test creating signature from dictionary."""
        sig_dict = {
            "instructions": "Test signature",
            "input_fields": {
                "text": {"type": "str", "required": True, "description": "Input text"}
            },
            "output_fields": {
                "result": {"type": "str", "required": True, "description": "Output result"}
            },
        }

        sig = create_signature(sig_dict)

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Test signature"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1

    def test_create_from_examples(self):
        """Test creating signature from examples list."""
        examples = [
            {"input": {"text": "Hello"}, "output": {"sentiment": "positive"}},
            {"input": {"text": "Goodbye"}, "output": {"sentiment": "neutral"}},
        ]

        sig = create_signature(examples, instructions="Inferred from examples")

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Inferred from examples"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "sentiment" in output_fields

    def test_create_with_custom_types(self):
        """Test create_signature with custom type mappings."""
        custom_types = {"MyStr": str, "MyInt": int}

        sig = create_signature(
            "process(input: MyStr, count: MyInt) -> output: MyStr", custom_types=custom_types
        )

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert input_fields["input"]["type"] == str
        assert input_fields["count"]["type"] == int
        assert output_fields["output"]["type"] == str

    def test_create_invalid_source_type(self):
        """Test create_signature with invalid source type."""
        with pytest.raises(TypeError) as exc_info:
            create_signature(123)  # Invalid type

        assert "Cannot create signature from type" in str(exc_info.value)
        assert "int" in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.signature
class TestSaveLoadSignature:
    """Test signature serialization and deserialization."""

    def test_save_and_load_signature(self):
        """Test saving and loading signature to/from file."""

        # Create test signature
        class TestSignature(Signature):
            text: str = Input(description="Input text")
            result: str = Output(description="Output result")
            confidence: float = Output(0.0, description="Confidence score")

        original_sig = TestSignature(instructions="Test signature for save/load")
        original_sig.add_example(text="test input", result="test output", confidence=0.95)

        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            save_signature(original_sig, temp_path)

            # Verify file was created and contains JSON
            assert Path(temp_path).exists()
            with open(temp_path) as f:
                data = json.load(f)

            assert "class_name" in data
            assert "instructions" in data
            assert "input_fields" in data
            assert "output_fields" in data

            # Load signature back
            loaded_sig = load_signature(temp_path)

            assert isinstance(loaded_sig, DynamicSignature)
            assert loaded_sig.instructions == original_sig.instructions

            # Compare field structures
            original_inputs = original_sig.get_input_fields()
            loaded_inputs = loaded_sig.get_input_fields()

            assert set(original_inputs.keys()) == set(loaded_inputs.keys())

            # Check field details match
            for field_name in original_inputs.keys():
                orig_field = original_inputs[field_name]
                loaded_field = loaded_inputs[field_name]
                assert orig_field["type"] == loaded_field["type"]
                assert orig_field["description"] == loaded_field["description"]

        finally:
            # Clean up
            Path(temp_path).unlink(missing_ok=True)

    def test_save_signature_with_pathlib(self):
        """Test saving signature using pathlib Path."""
        sig = DynamicSignature(instructions="Test pathlib save")
        sig.add_input_field("text", str)
        sig.add_output_field("result", str)

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "test_signature.json"

            save_signature(sig, file_path)

            assert file_path.exists()

            # Verify content
            with open(file_path) as f:
                data = json.load(f)
            assert data["instructions"] == "Test pathlib save"

    def test_load_nonexistent_file(self):
        """Test loading signature from nonexistent file."""
        nonexistent_path = "/tmp/nonexistent_signature.json"

        with pytest.raises(FileNotFoundError):
            load_signature(nonexistent_path)

    def test_load_invalid_json(self):
        """Test loading signature from invalid JSON file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("invalid json content")
            temp_path = f.name

        try:
            with pytest.raises(json.JSONDecodeError):
                load_signature(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)


@pytest.mark.unit
@pytest.mark.signature
class TestDefaultFactory:
    """Test default factory instance."""

    def test_default_factory_exists(self):
        """Test that default factory instance exists and works."""
        assert default_factory is not None
        assert isinstance(default_factory, SignatureFactory)

        # Test it can create signatures
        sig = default_factory.from_string("text: str -> result: str")
        assert isinstance(sig, DynamicSignature)

    def test_default_factory_no_custom_types(self):
        """Test default factory has no custom types by default."""
        assert default_factory.custom_types == {}


@pytest.mark.unit
@pytest.mark.signature
class TestFactoryErrorHandling:
    """Test factory error handling and edge cases."""

    def test_from_string_invalid_syntax(self):
        """Test factory handles invalid signature strings gracefully."""
        factory = SignatureFactory()

        with pytest.raises(SignatureError):
            factory.from_string("invalid signature syntax")

    def test_from_function_invalid_callable(self):
        """Test factory handles invalid callables."""
        factory = SignatureFactory()

        # Should still work but might have limited info
        mock_func = Mock()
        mock_func.__name__ = "mock_func"
        mock_func.__doc__ = "Mock function"

        sig = factory.from_function(mock_func)
        assert isinstance(sig, DynamicSignature)

    def test_from_dict_missing_required_keys(self):
        """Test factory handles dictionaries missing required keys."""
        factory = SignatureFactory()

        # Should work even with minimal data
        minimal_dict = {}
        sig = factory.from_dict(minimal_dict)

        assert isinstance(sig, DynamicSignature)
        assert sig.instructions is None
        assert len(sig.get_input_fields()) == 0
        assert len(sig.get_output_fields()) == 0

    def test_from_examples_empty_list(self):
        """Test factory handles empty examples list."""
        factory = SignatureFactory()

        sig = factory.from_examples([])

        assert isinstance(sig, DynamicSignature)
        assert len(sig.get_input_fields()) == 0
        assert len(sig.get_output_fields()) == 0

    def test_type_resolution_edge_cases(self):
        """Test _resolve_type handles edge cases."""
        factory = SignatureFactory()

        # Non-string types should be returned as-is
        assert factory._resolve_type(str) == str
        assert factory._resolve_type(int) == int
        assert factory._resolve_type(list) == list

        # None should fall back to str
        assert factory._resolve_type(None) == str
