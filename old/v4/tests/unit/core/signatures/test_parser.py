"""Tests for LogiLLM v3 signature parser."""

from unittest.mock import patch

import pytest

from logillm.core.signatures.base import DynamicSignature
from logillm.core.signatures.parser import (
    _find_delimiter_outside_brackets,
    _parse_default_value,
    _parse_type_expression,
    _split_respecting_delimiters,
    parse_function_signature,
    parse_signature_string,
    signature_to_string,
)
from logillm.exceptions import SignatureError


@pytest.mark.unit
@pytest.mark.signature
class TestParseSignatureString:
    """Test parse_signature_string function with various syntax patterns."""

    def test_empty_string_raises_error(self):
        """Test empty string raises SignatureError."""
        with pytest.raises(SignatureError, match="Empty signature string provided"):
            parse_signature_string("")

        with pytest.raises(SignatureError, match="Empty signature string provided"):
            parse_signature_string("   ")

    def test_method_style_simple(self):
        """Test method-style parsing: function_name(params) -> outputs."""
        sig = parse_signature_string("classify(text: str) -> sentiment: str")

        assert hasattr(sig, "_method_name")
        assert sig._method_name == "classify"
        assert hasattr(sig, "_syntax_style")
        assert sig._syntax_style == "method"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1

        assert "text" in input_fields
        assert input_fields["text"]["type"] == str

        assert "sentiment" in output_fields
        assert output_fields["sentiment"]["type"] == str

    def test_method_style_complex(self):
        """Test method-style parsing with multiple parameters and outputs."""
        sig = parse_signature_string(
            "analyze(text: str, max_tokens: int = 100, temperature: float = 0.7) -> "
            "sentiment: str, confidence: float, keywords: list"
        )

        assert sig._method_name == "analyze"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Check inputs
        assert len(input_fields) == 3
        assert "text" in input_fields
        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["required"] is True

        assert "max_tokens" in input_fields
        assert input_fields["max_tokens"]["type"] == int
        assert input_fields["max_tokens"]["required"] is False
        assert input_fields["max_tokens"]["default"] == 100

        assert "temperature" in input_fields
        assert input_fields["temperature"]["type"] == float
        assert input_fields["temperature"]["default"] == 0.7

        # Check outputs
        assert len(output_fields) == 3
        assert "sentiment" in output_fields
        assert "confidence" in output_fields
        assert "keywords" in output_fields

    def test_method_style_no_output(self):
        """Test method-style parsing without output specification."""
        sig = parse_signature_string("preprocess(text: str, clean: bool = True)")

        assert sig._method_name == "preprocess"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert len(output_fields) == 0  # No outputs specified

    def test_arrow_style_simple(self):
        """Test arrow-style parsing: inputs -> outputs."""
        sig = parse_signature_string("text: str -> sentiment: str")

        assert hasattr(sig, "_syntax_style")
        assert sig._syntax_style == "arrow"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1

        assert "text" in input_fields
        assert input_fields["text"]["type"] == str

        assert "sentiment" in output_fields
        assert output_fields["sentiment"]["type"] == str

    def test_arrow_style_complex(self):
        """Test arrow-style parsing with multiple fields."""
        sig = parse_signature_string(
            "text: str, context: str = None, max_len: int = 100 -> "
            "summary: str, keywords: list, confidence: float"
        )

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Check inputs
        assert len(input_fields) == 3
        assert "text" in input_fields
        assert input_fields["text"]["required"] is True

        assert "context" in input_fields
        assert input_fields["context"]["required"] is False
        assert input_fields["context"]["default"] is None

        assert "max_len" in input_fields
        assert input_fields["max_len"]["default"] == 100

        # Check outputs
        assert len(output_fields) == 3
        assert "summary" in output_fields
        assert "keywords" in output_fields
        assert "confidence" in output_fields

    def test_arrow_style_out_prefix_removal(self):
        """Test that out_ prefix is removed from output field names."""
        sig = parse_signature_string("text: str -> out_result: str, out_confidence: float")

        output_fields = sig.get_output_fields()

        # Should remove out_ prefix
        assert "result" in output_fields
        assert "confidence" in output_fields
        assert "out_result" not in output_fields
        assert "out_confidence" not in output_fields

    def test_legacy_simple_format(self):
        """Test legacy simple format (just field names)."""
        sig = parse_signature_string("text, context, max_tokens")

        assert hasattr(sig, "_syntax_style")
        assert sig._syntax_style == "legacy_simple"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # All fields should be inputs by default
        assert len(input_fields) == 3
        assert len(output_fields) == 0

        assert "text" in input_fields
        assert "context" in input_fields
        assert "max_tokens" in input_fields

        # All should be str type by default
        for field_info in input_fields.values():
            assert field_info["type"] == str

    def test_complex_types(self):
        """Test parsing with complex type annotations."""
        sig = parse_signature_string(
            "items: list[str], mapping: dict[str, int], optional: Optional[str] -> "
            "results: List[Dict[str, Any]], summary: Union[str, None]"
        )

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Input types should be parsed correctly
        assert input_fields["items"]["type"] == list
        assert input_fields["mapping"]["type"] == dict
        # Complex types might fall back to object or str depending on implementation

        # Output types should be parsed correctly
        assert output_fields["results"]["type"] == list  # List origin
        # Union might fall back to object

    def test_instructions_parameter(self):
        """Test passing instructions parameter."""
        instructions = "Custom instructions for this signature"
        sig = parse_signature_string("text: str -> result: str", instructions=instructions)

        assert sig.instructions == instructions

    def test_custom_types(self):
        """Test parsing with custom type mappings."""
        custom_types = {"CustomStr": str, "CustomList": list, "MyType": dict}

        sig = parse_signature_string(
            "input1: CustomStr, input2: CustomList -> output1: MyType", custom_types=custom_types
        )

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert input_fields["input1"]["type"] == str
        assert input_fields["input2"]["type"] == list
        assert output_fields["output1"]["type"] == dict

    def test_invalid_syntax_errors(self):
        """Test various invalid syntax patterns raise appropriate errors."""

        # Multiple arrows
        with pytest.raises(SignatureError) as exc_info:
            parse_signature_string("text: str -> -> result: str")
        assert "Expected exactly one '->' but found 2" in str(exc_info.value)

        # No legacy support when disabled
        with pytest.raises(SignatureError) as exc_info:
            parse_signature_string("just, field, names", allow_legacy=False)
        assert "Invalid signature format" in str(exc_info.value)

        # General parsing errors
        with pytest.raises(SignatureError) as exc_info:
            parse_signature_string("invalid syntax here")
        assert "Invalid field name" in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.signature
class TestParseTypeExpression:
    """Test _parse_type_expression function."""

    def test_basic_types(self):
        """Test parsing basic Python types."""
        assert _parse_type_expression("str") == str
        assert _parse_type_expression("int") == int
        assert _parse_type_expression("float") == float
        assert _parse_type_expression("bool") == bool

    def test_container_types(self):
        """Test parsing container types."""
        assert _parse_type_expression("list") == list
        assert _parse_type_expression("dict") == dict
        assert _parse_type_expression("tuple") == tuple
        assert _parse_type_expression("set") == set

    def test_generic_types_fast_path(self):
        """Test fast-path handling of common generic types."""
        # Fast-path patterns should return container type
        assert _parse_type_expression("list[str]") == list
        assert _parse_type_expression("List[str]") == list
        assert _parse_type_expression("dict[str, int]") == dict
        assert _parse_type_expression("Dict[str, int]") == dict

    def test_union_shorthand(self):
        """Test parsing Union shorthand with | operator."""
        # Should convert to Union syntax
        result = _parse_type_expression("str | int")
        # Result depends on evaluation but should be object for complex unions
        assert result == object

    def test_custom_types(self):
        """Test parsing with custom type mappings."""
        custom_types = {"MyType": str, "CustomList": list}

        assert _parse_type_expression("MyType", custom_types) == str
        assert _parse_type_expression("CustomList", custom_types) == list

    def test_invalid_type_fallback(self):
        """Test fallback to str for invalid type expressions."""
        assert _parse_type_expression("InvalidType") == str
        assert _parse_type_expression("123NotAType") == str
        assert _parse_type_expression("") == str

    def test_complex_type_fallback(self):
        """Test fallback behavior for complex types."""
        # Complex typing constructs should fall back to object or str
        result = _parse_type_expression("Optional[List[str]]")
        # Depending on Python version and typing module, this might be object
        assert result in (object, str)  # Allow both fallbacks


@pytest.mark.unit
@pytest.mark.signature
class TestParseDefaultValue:
    """Test _parse_default_value function."""

    def test_string_literals(self):
        """Test parsing string literals."""
        assert _parse_default_value('"hello"') == "hello"
        assert _parse_default_value("'world'") == "world"
        assert _parse_default_value('"string with spaces"') == "string with spaces"

    def test_none_value(self):
        """Test parsing None value."""
        assert _parse_default_value("None") is None
        assert _parse_default_value("none") is None
        assert _parse_default_value("NONE") is None

    def test_boolean_values(self):
        """Test parsing boolean values."""
        assert _parse_default_value("True") is True
        assert _parse_default_value("true") is True
        assert _parse_default_value("TRUE") is True

        assert _parse_default_value("False") is False
        assert _parse_default_value("false") is False
        assert _parse_default_value("FALSE") is False

    def test_numeric_values(self):
        """Test parsing numeric values."""
        assert _parse_default_value("42") == 42
        assert _parse_default_value("3.14") == 3.14
        assert _parse_default_value("-10") == -10
        assert _parse_default_value("0") == 0

    def test_fallback_string(self):
        """Test fallback to string for unparseable values."""
        assert _parse_default_value("not_a_number") == "not_a_number"
        assert _parse_default_value("complex_expression") == "complex_expression"


@pytest.mark.unit
@pytest.mark.signature
class TestUtilityFunctions:
    """Test parser utility functions."""

    def test_split_respecting_delimiters_simple(self):
        """Test simple comma splitting."""
        result = _split_respecting_delimiters("a, b, c", ",")
        assert result == ["a", "b", "c"]

    def test_split_respecting_delimiters_brackets(self):
        """Test splitting while respecting bracket nesting."""
        result = _split_respecting_delimiters("func(a, b), other, third", ",")
        assert result == ["func(a, b)", "other", "third"]

        result = _split_respecting_delimiters("List[str, int], Dict[str, Any]", ",")
        assert result == ["List[str, int]", "Dict[str, Any]"]

    def test_split_respecting_delimiters_strings(self):
        """Test splitting while respecting string literals."""
        result = _split_respecting_delimiters('field: str = "default, with comma", other: int', ",")
        assert result == ['field: str = "default, with comma"', "other: int"]

    def test_split_respecting_delimiters_complex(self):
        """Test splitting with complex nesting and strings."""
        complex_str = 'func(a: List[str], b: "string, with, commas"), other'
        result = _split_respecting_delimiters(complex_str, ",")
        assert result == ['func(a: List[str], b: "string, with, commas")', "other"]

    def test_find_delimiter_outside_brackets_simple(self):
        """Test finding delimiter outside brackets."""
        pos = _find_delimiter_outside_brackets("a: str", ":")
        assert pos == 1

        pos = _find_delimiter_outside_brackets("no delimiter here", ":")
        assert pos is None

    def test_find_delimiter_outside_brackets_nested(self):
        """Test finding delimiter outside nested brackets."""
        # Delimiter inside brackets should be ignored
        pos = _find_delimiter_outside_brackets("func(a: str)", ":")
        assert pos is None

        # Delimiter outside brackets should be found
        pos = _find_delimiter_outside_brackets("field: List[str, int]", ":")
        assert pos == 5

    def test_find_delimiter_outside_brackets_strings(self):
        """Test finding delimiter outside string literals."""
        pos = _find_delimiter_outside_brackets('field: str = "value: with colon"', "=")
        assert pos == 11  # Position of = outside the string


@pytest.mark.unit
@pytest.mark.signature
class TestParseFunctionSignature:
    """Test parse_function_signature function."""

    def test_function_with_annotations(self):
        """Test parsing function with type annotations."""

        def classify(text: str, threshold: float = 0.5) -> str:
            """Classify text sentiment."""
            return "positive"

        sig = parse_function_signature(classify)

        assert hasattr(sig, "_function_name")
        assert sig._function_name == "classify"
        assert sig.instructions == "Classify text sentiment."

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Check input parameters
        assert len(input_fields) == 2
        assert "text" in input_fields
        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["required"] is True

        assert "threshold" in input_fields
        assert input_fields["threshold"]["type"] == float
        assert input_fields["threshold"]["required"] is False
        assert input_fields["threshold"]["default"] == 0.5

        # Check output field
        assert len(output_fields) == 1
        assert "result" in output_fields
        assert output_fields["result"]["type"] == str

    def test_function_no_return_annotation(self):
        """Test parsing function without return annotation."""

        def process(text: str):
            """Process text without return annotation."""
            return "processed"

        sig = parse_function_signature(process)

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 0  # No return annotation

    def test_function_no_annotations(self):
        """Test parsing function without type annotations."""

        def simple_func(text, count):
            """Simple function without annotations."""
            return "result"

        sig = parse_function_signature(simple_func)

        input_fields = sig.get_input_fields()

        # Should still create input fields, defaulting to str type
        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "count" in input_fields

        # Types should default to str
        assert input_fields["text"]["type"] == str
        assert input_fields["count"]["type"] == str

    def test_method_parsing_skips_self(self):
        """Test parsing method skips self parameter."""

        class TestClass:
            def method(self, text: str, count: int = 5) -> str:
                """Test method."""
                return "result"

        sig = parse_function_signature(TestClass.method)

        input_fields = sig.get_input_fields()

        # Should skip 'self' parameter
        assert len(input_fields) == 2
        assert "self" not in input_fields
        assert "text" in input_fields
        assert "count" in input_fields


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureToString:
    """Test signature_to_string function."""

    def test_signature_to_string_arrow_style(self):
        """Test converting signature to arrow-style string."""
        sig = DynamicSignature()
        sig.add_input_field("text", str, description="Input text")
        sig.add_input_field("count", int, default=5, required=False)
        sig.add_output_field("result", str, description="Output result")
        sig.add_output_field("confidence", float, description="Confidence score")

        result = signature_to_string(sig, style="arrow")

        assert "text: str" in result
        assert "count: int = 5" in result
        assert "->" in result
        assert "result: str" in result
        assert "confidence: float" in result

    def test_signature_to_string_method_style(self):
        """Test converting signature to method-style string."""
        sig = DynamicSignature()
        sig._method_name = "classify"
        sig.add_input_field("text", str)
        sig.add_output_field("sentiment", str)

        result = signature_to_string(sig, style="method")

        assert result == "classify(text: str) -> sentiment: str"

    def test_signature_to_string_auto_style(self):
        """Test auto style selection based on signature metadata."""
        sig = DynamicSignature()
        sig._method_name = "analyze"
        sig.add_input_field("text", str)
        sig.add_output_field("result", str)

        result = signature_to_string(sig, style="auto")

        # Should detect method name and use method style
        assert result == "analyze(text: str) -> result: str"

    def test_signature_to_string_no_outputs(self):
        """Test string conversion with no output fields."""
        sig = DynamicSignature()
        sig._method_name = "preprocess"
        sig.add_input_field("text", str)

        result = signature_to_string(sig, style="method")

        assert result == "preprocess(text: str)"
        assert "->" not in result

    def test_signature_to_string_no_inputs(self):
        """Test string conversion with no input fields."""
        sig = DynamicSignature()
        sig.add_output_field("random_value", int)

        result = signature_to_string(sig, style="arrow")

        assert result == "() -> random_value: int"


@pytest.mark.unit
@pytest.mark.signature
class TestParserErrorHandling:
    """Test parser error handling and edge cases."""

    def test_parser_exception_wrapping(self):
        """Test that general exceptions are wrapped in SignatureError."""
        # Force an exception during parsing
        with patch("logillm.core.signatures.parser.re.match", side_effect=Exception("Test error")):
            with pytest.raises(SignatureError) as exc_info:
                parse_signature_string("test: str -> result: str")

            assert "Failed to parse signature" in str(exc_info.value)
            assert "Test error" in str(exc_info.value)

    def test_malformed_syntax_errors(self):
        """Test various malformed syntax patterns."""
        malformed_patterns = [
            "func(unclosed: str -> result: str",  # Unclosed parenthesis
            "func text: str) -> result: str",  # Missing opening paren
            # "text: -> result: str" is actually valid (defaults to str type)
            "text: str -> : str",  # Missing output name
        ]

        for pattern in malformed_patterns:
            with pytest.raises(SignatureError):
                parse_signature_string(pattern)

    def test_helpful_error_messages(self):
        """Test that error messages provide helpful suggestions."""
        with pytest.raises(SignatureError) as exc_info:
            parse_signature_string("invalid -> syntax -> here")

        error_msg = str(exc_info.value)
        assert "Expected exactly one" in error_msg
        assert "but found 2" in error_msg

        # Test suggestions for invalid format
        with pytest.raises(SignatureError) as exc_info:
            parse_signature_string("completely invalid", allow_legacy=False)

        error_msg = str(exc_info.value)
        assert "Expected formats:" in error_msg
        assert "Method style:" in error_msg
        assert "Arrow style:" in error_msg
