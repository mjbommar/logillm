"""Tests for LogiLLM v3 signature field definitions."""

import warnings
from typing import Dict, List, Optional, Union

import pytest
from pydantic import Field

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import (
    FieldInfo,
    Input,
    InputField,
    Output,
    OutputField,
    analyze_type_annotation,
    get_field_info,
    is_input_field,
    is_output_field,
)
from logillm.core.types import FieldType


@pytest.mark.unit
@pytest.mark.signature
class TestInput:
    """Test Input field function."""

    def test_input_basic(self):
        """Test basic Input field creation."""
        field = Input()

        # Should be a Pydantic Field
        assert hasattr(field, "json_schema_extra")
        assert field.json_schema_extra is not None
        assert field.json_schema_extra["logillm_field_type"] == FieldType.INPUT
        assert field.json_schema_extra["logillm_examples"] == []

    def test_input_with_default(self):
        """Test Input with default value."""
        field = Input("default_value")

        assert field.default == "default_value"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.INPUT

    def test_input_with_description(self):
        """Test Input with description."""
        field = Input(description="Input field description")

        assert field.description == "Input field description"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.INPUT

    def test_input_with_examples(self):
        """Test Input with examples."""
        examples = ["example1", "example2", "example3"]
        field = Input(examples=examples)

        assert field.json_schema_extra["logillm_examples"] == examples

    def test_input_with_all_options(self):
        """Test Input with all options."""
        field = Input(
            "default_value",
            description="Complete input field",
            examples=["ex1", "ex2"],
            alias="input_alias",
            title="Input Title",
        )

        assert field.default == "default_value"
        assert field.description == "Complete input field"
        assert field.alias == "input_alias"
        assert field.title == "Input Title"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.INPUT
        assert field.json_schema_extra["logillm_examples"] == ["ex1", "ex2"]

    def test_input_required_field(self):
        """Test Input creates required field by default."""
        field = Input()
        # Pydantic converts ... to PydanticUndefined which means required
        from pydantic._internal._fields import PydanticUndefined

        assert field.default is PydanticUndefined or field.default is ...
        assert field.is_required()

    def test_input_optional_field(self):
        """Test Input with None creates optional field."""
        field = Input(None)
        assert field.default is None


@pytest.mark.unit
@pytest.mark.signature
class TestOutput:
    """Test Output field function."""

    def test_output_basic(self):
        """Test basic Output field creation."""
        field = Output()

        assert hasattr(field, "json_schema_extra")
        assert field.json_schema_extra is not None
        assert field.json_schema_extra["logillm_field_type"] == FieldType.OUTPUT
        assert field.json_schema_extra["logillm_examples"] == []

    def test_output_with_default(self):
        """Test Output with default value."""
        field = Output("output_default")

        assert field.default == "output_default"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.OUTPUT

    def test_output_with_description(self):
        """Test Output with description."""
        field = Output(description="Output field description")

        assert field.description == "Output field description"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.OUTPUT

    def test_output_with_examples(self):
        """Test Output with examples."""
        examples = ["result1", "result2"]
        field = Output(examples=examples)

        assert field.json_schema_extra["logillm_examples"] == examples

    def test_output_with_all_options(self):
        """Test Output with all options."""
        field = Output(
            {"default": "dict"},
            description="Complete output field",
            examples=[{"ex": 1}, {"ex": 2}],
            alias="output_alias",
            title="Output Title",
        )

        assert field.default == {"default": "dict"}
        assert field.description == "Complete output field"
        assert field.alias == "output_alias"
        assert field.title == "Output Title"
        assert field.json_schema_extra["logillm_field_type"] == FieldType.OUTPUT
        assert field.json_schema_extra["logillm_examples"] == [{"ex": 1}, {"ex": 2}]


@pytest.mark.unit
@pytest.mark.signature
class TestBackwardCompatibility:
    """Test backward compatibility aliases."""

    def test_input_field_deprecation(self):
        """Test InputField shows deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            field = InputField(description="Test field")

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "InputField is deprecated" in str(w[0].message)

            # Should still work like Input
            assert field.json_schema_extra["logillm_field_type"] == FieldType.INPUT

    def test_output_field_deprecation(self):
        """Test OutputField shows deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            field = OutputField(description="Test field")

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "OutputField is deprecated" in str(w[0].message)

            # Should still work like Output
            assert field.json_schema_extra["logillm_field_type"] == FieldType.OUTPUT


@pytest.mark.unit
@pytest.mark.signature
class TestFieldInfoExtraction:
    """Test field information extraction utilities."""

    def test_get_field_info_input(self):
        """Test extracting field info from Input field."""
        field = Input(description="Test input", examples=["ex1", "ex2"])

        field_info = get_field_info(field)
        assert field_info is not None
        assert field_info.field_type == FieldType.INPUT
        assert field_info.description == "Test input"
        assert field_info.examples == ["ex1", "ex2"]
        assert isinstance(field_info.metadata, dict)

    def test_get_field_info_output(self):
        """Test extracting field info from Output field."""
        field = Output(description="Test output", examples=["result"])

        field_info = get_field_info(field)
        assert field_info is not None
        assert field_info.field_type == FieldType.OUTPUT
        assert field_info.description == "Test output"
        assert field_info.examples == ["result"]

    def test_get_field_info_regular_field(self):
        """Test get_field_info returns None for regular Pydantic field."""
        regular_field = Field(description="Regular field")

        field_info = get_field_info(regular_field)
        assert field_info is None

    def test_get_field_info_none(self):
        """Test get_field_info handles None input."""
        field_info = get_field_info(None)
        assert field_info is None

    def test_is_input_field(self):
        """Test input field detection."""
        input_field = Input()
        output_field = Output()
        regular_field = Field()

        assert is_input_field(input_field) is True
        assert is_input_field(output_field) is False
        assert is_input_field(regular_field) is False
        assert is_input_field(None) is False

    def test_is_output_field(self):
        """Test output field detection."""
        input_field = Input()
        output_field = Output()
        regular_field = Field()

        assert is_output_field(input_field) is False
        assert is_output_field(output_field) is True
        assert is_output_field(regular_field) is False
        assert is_output_field(None) is False


@pytest.mark.unit
@pytest.mark.signature
class TestTypeAnalysis:
    """Test type annotation analysis."""

    def test_analyze_basic_types(self):
        """Test analysis of basic Python types."""

        # String type
        str_info = analyze_type_annotation(str)
        assert str_info["raw_type"] == str
        assert str_info["base_type"] == str
        assert str_info["is_optional"] is False
        assert str_info["is_list"] is False
        assert str_info["is_dict"] is False

        # Integer type
        int_info = analyze_type_annotation(int)
        assert int_info["raw_type"] == int
        assert int_info["base_type"] == int

        # Float type
        float_info = analyze_type_annotation(float)
        assert float_info["raw_type"] == float
        assert float_info["base_type"] == float

    def test_analyze_optional_types(self):
        """Test analysis of Optional types."""
        from typing import Optional

        optional_str_info = analyze_type_annotation(Optional[str])
        assert optional_str_info["is_optional"] is True
        assert optional_str_info["base_type"] == str

        optional_int_info = analyze_type_annotation(Optional[int])
        assert optional_int_info["is_optional"] is True
        assert optional_int_info["base_type"] == int

    def test_analyze_list_types(self):
        """Test analysis of List types."""

        list_str_info = analyze_type_annotation(List[str])
        assert list_str_info["is_list"] is True
        assert list_str_info["base_type"] == str

        # Generic list
        list_info = analyze_type_annotation(list)
        assert list_info["is_list"] is False  # Not generic list
        assert list_info["base_type"] == list

    def test_analyze_dict_types(self):
        """Test analysis of Dict types."""

        dict_str_int_info = analyze_type_annotation(Dict[str, int])
        assert dict_str_int_info["is_dict"] is True
        assert dict_str_int_info["base_type"] == int  # Value type

        # Generic dict
        dict_info = analyze_type_annotation(dict)
        assert dict_info["is_dict"] is False  # Not generic dict
        assert dict_info["base_type"] == dict

    def test_analyze_union_types(self):
        """Test analysis of Union types."""

        union_info = analyze_type_annotation(Union[str, int])
        # Should pick first non-None type as base
        assert union_info["base_type"] == str

        # Union with None (similar to Optional)
        union_none_info = analyze_type_annotation(Union[str, type(None)])
        assert union_none_info["is_optional"] is True
        assert union_none_info["base_type"] == str

    def test_analyze_complex_nested_types(self):
        """Test analysis of complex nested types."""

        # Optional[List[str]]
        complex_info = analyze_type_annotation(Optional[List[str]])
        assert complex_info["is_optional"] is True
        # Note: The current implementation might not perfectly handle nested generics
        # This test documents the current behavior

        # Dict[str, List[int]]
        nested_dict_info = analyze_type_annotation(Dict[str, List[int]])
        assert nested_dict_info["is_dict"] is True


@pytest.mark.unit
@pytest.mark.signature
class TestFieldInfoDataclass:
    """Test FieldInfo dataclass."""

    def test_field_info_creation(self):
        """Test creating FieldInfo instance."""
        info = FieldInfo(
            field_type=FieldType.INPUT, description="Test field", examples=["example1", "example2"]
        )

        assert info.field_type == FieldType.INPUT
        assert info.description == "Test field"
        assert info.examples == ["example1", "example2"]
        assert info.metadata == {}  # Default empty dict

    def test_field_info_with_metadata(self):
        """Test FieldInfo with custom metadata."""
        custom_metadata = {"priority": 1, "category": "test"}

        info = FieldInfo(field_type=FieldType.OUTPUT, metadata=custom_metadata)

        assert info.field_type == FieldType.OUTPUT
        assert info.metadata == custom_metadata

    def test_field_info_post_init(self):
        """Test FieldInfo __post_init__ method."""
        # Without metadata
        info1 = FieldInfo(field_type=FieldType.INPUT)
        assert info1.metadata == {}

        # With metadata
        metadata = {"test": "value"}
        info2 = FieldInfo(field_type=FieldType.OUTPUT, metadata=metadata)
        assert info2.metadata == metadata


@pytest.mark.unit
@pytest.mark.signature
class TestFieldsInSignatures:
    """Test using fields in actual signature definitions."""

    def test_signature_with_input_output_fields(self):
        """Test signature using Input and Output fields."""

        class TestSignature(Signature):
            # Input fields
            text: str = Input(description="Input text to process")
            max_length: int = Input(100, description="Maximum response length")

            # Output fields
            result: str = Output(description="Processing result")
            metadata: dict = Output({}, description="Additional metadata")

        sig = TestSignature()

        # Verify fields are properly detected
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert len(output_fields) == 2

        # Check input fields
        assert "text" in input_fields
        assert input_fields["text"]["description"] == "Input text to process"
        assert input_fields["text"]["required"] is True

        assert "max_length" in input_fields
        assert input_fields["max_length"]["description"] == "Maximum response length"
        assert input_fields["max_length"]["default"] == 100
        assert input_fields["max_length"]["required"] is False

        # Check output fields
        assert "result" in output_fields
        assert output_fields["result"]["description"] == "Processing result"
        assert output_fields["result"]["required"] is True

        assert "metadata" in output_fields
        assert output_fields["metadata"]["description"] == "Additional metadata"
        assert output_fields["metadata"]["default"] == {}

    def test_field_examples_integration(self):
        """Test field examples are properly integrated."""

        class TestSignature(Signature):
            category: str = Input(examples=["positive", "negative", "neutral"])
            confidence: float = Output(examples=[0.95, 0.87, 0.42])

        sig = TestSignature()

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Check examples are preserved
        category_info = get_field_info(sig.__class__.model_fields["category"])
        assert category_info.examples == ["positive", "negative", "neutral"]

        confidence_info = get_field_info(sig.__class__.model_fields["confidence"])
        assert confidence_info.examples == [0.95, 0.87, 0.42]

    def test_mixed_field_types(self):
        """Test signature with mixed field types and complex annotations."""
        from typing import List, Optional

        class ComplexSignature(Signature):
            # Various input types
            simple_text: str = Input()
            optional_count: Optional[int] = Input(None)
            item_list: List[str] = Input([])

            # Various output types
            results: List[dict] = Output([])
            summary: Optional[str] = Output(None)
            scores: Dict[str, float] = Output({})

        sig = ComplexSignature()

        all_fields = sig.get_all_fields()
        assert len(all_fields) == 6

        # Verify all fields are properly typed
        for field_name, field_info in all_fields.items():
            assert "type" in field_info
            assert "type_info" in field_info
            assert "description" in field_info

    def test_field_validation_with_custom_fields(self):
        """Test validation works properly with Input/Output fields."""

        class ValidationSignature(Signature):
            required_input: str = Input()
            optional_input: int = Input(42)
            required_output: str = Output()
            optional_output: float = Output(0.0)

        sig = ValidationSignature()

        # Test input validation
        validated_inputs = sig.validate_inputs(required_input="test", optional_input=100)
        assert validated_inputs["required_input"] == "test"
        assert validated_inputs["optional_input"] == 100

        # Test default handling
        validated_inputs = sig.validate_inputs(required_input="test")
        assert validated_inputs["optional_input"] == 42  # Default value

        # Test output validation
        validated_outputs = sig.validate_outputs(required_output="result")
        assert validated_outputs["required_output"] == "result"
        assert validated_outputs["optional_output"] == 0.0  # Default value
