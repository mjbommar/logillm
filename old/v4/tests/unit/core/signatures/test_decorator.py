"""Tests for LogiLLM v3 signature decorator system."""

from unittest.mock import Mock, patch

import pytest

from logillm.core.signatures.base import DynamicSignature
from logillm.core.signatures.decorator import (
    _enhance_class,
    _enhance_function,
    enhance,
    enhance_existing,
    get_signature,
    has_signature,
    sig,
    signature,
    signature_info,
)
from logillm.exceptions import SignatureError


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureDecorator:
    """Test @signature decorator functionality."""

    def test_signature_decorator_with_string(self):
        """Test @signature decorator with signature string."""

        @signature("classify(text: str) -> sentiment: str")
        def classify_text(text: str) -> str:
            """Classify text sentiment."""
            return "positive" if "good" in text.lower() else "negative"

        # Check that function has signature
        assert hasattr(classify_text, "__signature_spec__")
        assert hasattr(classify_text, "get_signature")

        sig = classify_text.get_signature()
        assert isinstance(sig, DynamicSignature)

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "sentiment" in output_fields

    def test_signature_decorator_with_instructions(self):
        """Test @signature decorator with instructions parameter."""
        custom_instructions = "Classify text with high accuracy"

        @signature(instructions=custom_instructions)
        def classify_text(text: str) -> str:
            """Original docstring."""
            return "positive"

        sig = classify_text.get_signature()
        assert sig.instructions == custom_instructions

    def test_signature_decorator_with_examples(self):
        """Test @signature decorator with examples."""
        examples = [
            {"input": {"text": "Great product!"}, "output": {"sentiment": "positive"}},
            {"input": {"text": "Terrible service"}, "output": {"sentiment": "negative"}},
        ]

        @signature("text: str -> sentiment: str", examples=examples)
        def classify_text(text: str) -> str:
            return "positive"

        sig = classify_text.get_signature()
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 2

    def test_signature_decorator_bare(self):
        """Test @signature decorator without arguments."""

        @signature
        def analyze_text(text: str, threshold: float = 0.5) -> str:
            """Analyze text with threshold."""
            return "analyzed"

        # Should infer from function annotations
        sig = analyze_text.get_signature()
        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Analyze text with threshold."

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "threshold" in input_fields
        assert input_fields["threshold"]["default"] == 0.5

        assert len(output_fields) == 1
        assert "result" in output_fields

    def test_signature_decorator_function_validation_methods(self):
        """Test that decorated function gets validation methods."""

        @signature("text: str -> result: str")
        def process_text(text: str) -> str:
            return f"Processed: {text}"

        # Check validation methods were added
        assert hasattr(process_text, "validate_inputs")
        assert hasattr(process_text, "validate_outputs")

        # Test input validation
        validated_inputs = process_text.validate_inputs(text="test input")
        assert validated_inputs["text"] == "test input"

        # Test output validation
        validated_outputs = process_text.validate_outputs(result="test result")
        assert validated_outputs["result"] == "test result"

    def test_signature_decorator_preserves_function_behavior(self):
        """Test that decorator preserves original function behavior."""

        @signature("text: str -> result: str")
        def reverse_text(text: str) -> str:
            """Reverse the input text."""
            return text[::-1]

        # Function should still work normally
        result = reverse_text("hello")
        assert result == "olleh"

        # Function metadata should be preserved
        assert reverse_text.__name__ == "reverse_text"
        assert "Reverse the input text" in reverse_text.__doc__


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureClassDecorator:
    """Test @signature decorator on classes."""

    def test_signature_decorator_on_class_with_call(self):
        """Test @signature decorator on class with __call__ method."""

        @signature("process(text: str) -> result: str")
        class TextProcessor:
            """Text processing class."""

            def __init__(self, prefix: str = ""):
                self.prefix = prefix

            def __call__(self, text: str) -> str:
                return f"{self.prefix}{text.upper()}"

        # Check class has signature
        assert hasattr(TextProcessor, "__signature_spec__")
        assert hasattr(TextProcessor, "get_signature")

        sig = TextProcessor.get_signature()
        assert isinstance(sig, DynamicSignature)

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "result" in output_fields

        # Class should still be instantiable and work
        processor = TextProcessor("PREFIX: ")
        result = processor("hello")
        assert result == "PREFIX: HELLO"

    def test_signature_decorator_on_class_with_init(self):
        """Test @signature decorator on class without __call__."""

        @signature("create(name: str, value: int) -> instance: object")
        class SimpleClass:
            """Simple class without __call__."""

            def __init__(self, name: str, value: int = 0):
                self.name = name
                self.value = value

        # Should enhance __init__ method
        assert hasattr(SimpleClass, "__signature_spec__")
        sig = SimpleClass.get_signature()

        input_fields = sig.get_input_fields()

        # Should skip 'self' parameter
        assert "self" not in input_fields
        assert "name" in input_fields
        assert "value" in input_fields

        # Class should still work
        instance = SimpleClass("test", 42)
        assert instance.name == "test"
        assert instance.value == 42

    def test_signature_decorator_class_validation_methods(self):
        """Test class gets validation methods."""

        @signature("text: str -> result: str")
        class ProcessorClass:
            def __call__(self, text: str) -> str:
                return text.upper()

        # Check validation methods were added as static methods
        assert hasattr(ProcessorClass, "validate_inputs")
        assert hasattr(ProcessorClass, "validate_outputs")

        # Test validation methods work
        validated = ProcessorClass.validate_inputs(text="test")
        assert validated["text"] == "test"

    def test_signature_decorator_class_error_no_suitable_method(self):
        """Test error when class has no suitable method to enhance."""
        with pytest.raises(ValueError, match="no suitable method found"):

            @signature("text: str -> result: str")
            class BadClass:
                """Class without __init__ or __call__."""

                pass


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureAliases:
    """Test signature decorator aliases."""

    def test_sig_alias(self):
        """Test that 'sig' is an alias for 'signature'."""
        assert sig is signature

        @sig("text: str -> result: str")
        def test_function(text: str) -> str:
            return text.upper()

        assert has_signature(test_function)

    def test_enhance_alias(self):
        """Test that 'enhance' is an alias for 'signature'."""
        assert enhance is signature

        @enhance("text: str -> result: str")
        def test_function(text: str) -> str:
            return text.upper()

        assert has_signature(test_function)


@pytest.mark.unit
@pytest.mark.signature
class TestGetSignature:
    """Test get_signature function."""

    def test_get_signature_decorated_function(self):
        """Test getting signature from decorated function."""

        @signature("text: str -> result: str")
        def test_function(text: str) -> str:
            return text.upper()

        sig = get_signature(test_function)
        assert sig is not None
        assert isinstance(sig, DynamicSignature)

        input_fields = sig.get_input_fields()
        assert "text" in input_fields

    def test_get_signature_decorated_class(self):
        """Test getting signature from decorated class."""

        @signature("text: str -> result: str")
        class TestClass:
            def __call__(self, text: str) -> str:
                return text.upper()

        sig = get_signature(TestClass)
        assert sig is not None
        assert isinstance(sig, DynamicSignature)

    def test_get_signature_instance_of_decorated_class(self):
        """Test getting signature from instance of decorated class."""

        @signature("text: str -> result: str")
        class TestClass:
            def __call__(self, text: str) -> str:
                return text.upper()

        instance = TestClass()
        sig = get_signature(instance)
        assert sig is not None
        assert isinstance(sig, DynamicSignature)

    def test_get_signature_function_with_annotations(self):
        """Test inferring signature from function with annotations."""

        def annotated_function(text: str, count: int = 5) -> str:
            """Function with type annotations."""
            return f"{text} x {count}"

        sig = get_signature(annotated_function)
        assert sig is not None
        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Function with type annotations."

        input_fields = sig.get_input_fields()
        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "count" in input_fields

    def test_get_signature_function_without_annotations(self):
        """Test that functions without annotations return None."""

        def plain_function(text, count):
            """Plain function without annotations."""
            return text

        sig = get_signature(plain_function)
        assert sig is None

    def test_get_signature_non_callable(self):
        """Test that non-callable objects return None."""
        assert get_signature("not callable") is None
        assert get_signature(42) is None
        assert get_signature([1, 2, 3]) is None

    def test_get_signature_with_exception(self):
        """Test graceful handling of exceptions during signature parsing."""

        def problematic_function():
            pass

        # Force an exception in signature parsing
        with patch(
            "logillm.core.signatures.decorator.parse_function_signature",
            side_effect=Exception("Parse error"),
        ):
            sig = get_signature(problematic_function)
            assert sig is None  # Should return None on exception


@pytest.mark.unit
@pytest.mark.signature
class TestHasSignature:
    """Test has_signature function."""

    def test_has_signature_decorated_function(self):
        """Test has_signature with decorated function."""

        @signature("text: str -> result: str")
        def test_function(text: str) -> str:
            return text.upper()

        assert has_signature(test_function) is True

    def test_has_signature_function_with_annotations(self):
        """Test has_signature with annotated function."""

        def annotated_function(text: str) -> str:
            """Annotated function."""
            return text

        assert has_signature(annotated_function) is True

    def test_has_signature_plain_function(self):
        """Test has_signature with plain function."""

        def plain_function(text):
            return text

        assert has_signature(plain_function) is False

    def test_has_signature_non_callable(self):
        """Test has_signature with non-callable objects."""
        assert has_signature("string") is False
        assert has_signature(42) is False
        assert has_signature([]) is False


@pytest.mark.unit
@pytest.mark.signature
class TestEnhanceExisting:
    """Test enhance_existing function."""

    def test_enhance_existing_function(self):
        """Test enhancing existing function with signature."""

        def existing_function(text: str) -> str:
            """Existing function to enhance."""
            return text.upper()

        enhanced = enhance_existing(
            existing_function,
            "process(text: str) -> result: str",
            instructions="Enhanced processing function",
        )

        assert has_signature(enhanced)
        sig = get_signature(enhanced)
        assert sig.instructions == "Enhanced processing function"

        # Function should still work
        result = enhanced("hello")
        assert result == "HELLO"

    def test_enhance_existing_class(self):
        """Test enhancing existing class with signature."""

        class ExistingClass:
            """Existing class to enhance."""

            def __call__(self, text: str) -> str:
                return text.lower()

        enhanced_class = enhance_existing(ExistingClass, "process(text: str) -> result: str")

        assert has_signature(enhanced_class)

        # Class should still work
        instance = enhanced_class()
        result = instance("HELLO")
        assert result == "hello"

    def test_enhance_existing_with_examples(self):
        """Test enhance_existing with examples."""

        def simple_function(text: str) -> str:
            return text

        examples = [{"input": {"text": "hello"}, "output": {"result": "HELLO"}}]

        enhanced = enhance_existing(simple_function, "text: str -> result: str", examples=examples)

        sig = get_signature(enhanced)
        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 1


@pytest.mark.unit
@pytest.mark.signature
class TestSignatureInfo:
    """Test signature_info function."""

    def test_signature_info_decorated_function(self):
        """Test signature info for decorated function."""

        @signature("classify(text: str) -> sentiment: str, confidence: float")
        def classify_text(text: str) -> str:
            """Classify text sentiment."""
            return "positive"

        info = signature_info(classify_text)

        assert info["has_signature"] is True
        assert info["object_type"] == "function"
        assert info["is_callable"] is True
        assert info["is_class"] is False

        assert "classify(" in info["signature_str"]
        assert "text" in info["input_fields"]
        assert "sentiment" in info["output_fields"]
        assert "confidence" in info["output_fields"]
        assert len(info["input_fields"]) == 1
        assert len(info["output_fields"]) == 2

    def test_signature_info_decorated_class(self):
        """Test signature info for decorated class."""

        @signature("process(data: str) -> result: str")
        class ProcessorClass:
            """Data processor class."""

            def __call__(self, data: str) -> str:
                return data.upper()

        info = signature_info(ProcessorClass)

        assert info["has_signature"] is True
        assert info["object_type"] == "type"
        assert info["is_callable"] is True
        assert info["is_class"] is True

        assert len(info["input_fields"]) == 1
        assert len(info["output_fields"]) == 1
        assert "data" in info["input_fields"]
        assert "result" in info["output_fields"]

    def test_signature_info_no_signature(self):
        """Test signature info for object without signature."""

        def plain_function(text):
            return text

        info = signature_info(plain_function)

        assert info["has_signature"] is False
        assert info["object_type"] == "function"
        assert info["is_callable"] is True
        assert info["is_class"] is False

        # These keys should not be present
        assert "signature_str" not in info
        assert "input_fields" not in info
        assert "output_fields" not in info

    def test_signature_info_with_metadata(self):
        """Test signature info includes metadata."""

        @signature("text: str -> result: str", metadata={"version": "1.0", "author": "test"})
        def test_function(text: str) -> str:
            return text

        info = signature_info(test_function)

        assert "metadata" in info
        metadata = info["metadata"]
        assert metadata["version"] == "1.0"
        assert metadata["author"] == "test"

    def test_signature_info_with_examples(self):
        """Test signature info includes example count."""
        examples = [
            {"input": {"text": "hello"}, "output": {"result": "HELLO"}},
            {"input": {"text": "world"}, "output": {"result": "WORLD"}},
        ]

        @signature("text: str -> result: str", examples=examples)
        def test_function(text: str) -> str:
            return text.upper()

        info = signature_info(test_function)

        assert info["num_examples"] == 2


@pytest.mark.unit
@pytest.mark.signature
class TestEnhanceFunctionInternal:
    """Test _enhance_function internal function."""

    def test_enhance_function_with_signature_string(self):
        """Test enhancing function with signature string."""

        def test_function(text: str) -> str:
            """Test function."""
            return text.upper()

        enhanced = _enhance_function(
            test_function,
            "process(text: str) -> result: str",
            instructions="Custom instructions",
            examples=None,
            metadata=None,
            custom_types=None,
        )

        assert hasattr(enhanced, "__signature_spec__")
        sig = enhanced.get_signature()
        assert sig.instructions == "Custom instructions"

    def test_enhance_function_without_signature_string(self):
        """Test enhancing function without signature string (infer from annotations)."""

        def test_function(text: str, count: int = 5) -> str:
            """Test function with annotations."""
            return f"{text} x {count}"

        enhanced = _enhance_function(
            test_function,
            None,  # No signature string
            instructions="Custom instructions",
            examples=None,
            metadata=None,
            custom_types=None,
        )

        sig = enhanced.get_signature()
        assert sig.instructions == "Custom instructions"

        input_fields = sig.get_input_fields()
        assert len(input_fields) == 2
        assert "text" in input_fields
        assert "count" in input_fields

    def test_enhance_function_with_metadata(self):
        """Test enhancing function with custom metadata."""

        def test_function(text: str) -> str:
            return text

        metadata = {"version": "1.0", "category": "text"}

        enhanced = _enhance_function(
            test_function,
            "text: str -> result: str",
            instructions=None,
            examples=None,
            metadata=metadata,
            custom_types=None,
        )

        sig = enhanced.get_signature()
        assert hasattr(sig, "_meta_version")
        assert hasattr(sig, "_meta_category")
        assert sig._meta_version == "1.0"
        assert sig._meta_category == "text"


@pytest.mark.unit
@pytest.mark.signature
class TestEnhanceClassInternal:
    """Test _enhance_class internal function."""

    def test_enhance_class_with_call(self):
        """Test enhancing class with __call__ method."""

        class TestClass:
            """Test class with __call__."""

            def __call__(self, text: str) -> str:
                return text.upper()

        enhanced_class = _enhance_class(
            TestClass,
            "process(text: str) -> result: str",
            instructions="Class processing",
            examples=None,
            metadata=None,
            custom_types=None,
        )

        assert hasattr(enhanced_class, "__signature_spec__")
        sig = enhanced_class.get_signature()
        assert sig.instructions == "Class processing"

    def test_enhance_class_with_init(self):
        """Test enhancing class with custom __init__."""

        class TestClass:
            """Test class with custom __init__."""

            def __init__(self, name: str, value: int = 0):
                self.name = name
                self.value = value

        enhanced_class = _enhance_class(
            TestClass,
            "create(name: str, value: int) -> instance: object",
            instructions="Create instance",
            examples=None,
            metadata=None,
            custom_types=None,
        )

        assert hasattr(enhanced_class, "__signature_spec__")
        sig = enhanced_class.get_signature()
        assert sig.instructions == "Create instance"


@pytest.mark.unit
@pytest.mark.signature
class TestDecoratorErrorHandling:
    """Test decorator error handling and edge cases."""

    def test_decorator_with_invalid_signature(self):
        """Test decorator with invalid signature string."""
        with pytest.raises(SignatureError):

            @signature("invalid -> -> syntax")
            def test_function():
                pass

    def test_decorator_with_wrong_call_pattern(self):
        """Test decorator with invalid usage pattern."""
        with pytest.raises(TypeError):
            signature(123)  # Invalid argument type

    def test_class_decorator_without_suitable_method(self):
        """Test class decorator error when no suitable method found."""
        with pytest.raises(ValueError, match="no suitable method found"):

            @signature("text: str -> result: str")
            class BadClass:
                def some_method(self):
                    pass  # Not __init__ or __call__

    def test_get_signature_error_handling(self):
        """Test get_signature handles errors gracefully."""
        # Test with object that might cause issues
        problematic_obj = Mock()
        problematic_obj.__class__ = None  # This could cause issues

        # Should not raise exception
        sig = get_signature(problematic_obj)
        assert sig is None
