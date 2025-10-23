"""Tests for LogiLLM v3 signature system integration."""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from logillm.core.signatures import (
    DynamicSignature,
    ExampleSet,
    Input,
    Output,
    Signature,
    SignatureFactory,
    SignatureInspector,
    create_signature,
    get_signature,
    has_signature,
    load_signature,
    save_signature,
    signature,
)
from logillm.exceptions import DataValidationError, SignatureError


@pytest.mark.integration
@pytest.mark.signature
class TestEndToEndSignatureCreation:
    """Test end-to-end signature creation workflows."""

    def test_create_signature_from_string_full_workflow(self):
        """Test complete workflow: string -> signature -> validation -> examples."""
        # Create signature from string
        sig = create_signature(
            "analyze(text: str, language: str = 'en', detailed: bool = False) -> "
            "sentiment: str, confidence: float, keywords: list[str]",
            instructions="Analyze text sentiment and extract key information",
        )

        # Verify structure
        assert isinstance(sig, DynamicSignature)
        assert sig.instructions == "Analyze text sentiment and extract key information"

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 3
        assert len(output_fields) == 3

        # Check input field details
        assert input_fields["text"]["type"] == str
        assert input_fields["text"]["required"] is True

        assert input_fields["language"]["type"] == str
        assert input_fields["language"]["required"] is False
        assert input_fields["language"]["default"] == "en"

        assert input_fields["detailed"]["type"] == bool
        assert input_fields["detailed"]["default"] is False

        # Check output fields
        assert "sentiment" in output_fields
        assert "confidence" in output_fields
        assert "keywords" in output_fields

        # Test validation
        validated_inputs = sig.validate_inputs(text="This is great!", language="en", detailed=True)
        assert validated_inputs["text"] == "This is great!"
        assert validated_inputs["language"] == "en"
        assert validated_inputs["detailed"] is True

        # Test with defaults
        validated_defaults = sig.validate_inputs(text="Test text")
        assert validated_defaults["language"] == "en"
        assert validated_defaults["detailed"] is False

        # Add and validate examples
        sig.add_example(
            text="I love this product!",
            language="en",
            detailed=False,
            sentiment="positive",
            confidence=0.95,
            keywords=["love", "product"],
        )

        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 1

        example = sig._examples[0]
        assert example["input"]["text"] == "I love this product!"
        assert example["output"]["sentiment"] == "positive"

    def test_decorator_to_factory_integration(self):
        """Test integration between decorator and factory systems."""

        @signature("classify(text: str) -> sentiment: str, confidence: float")
        def sentiment_classifier(text: str) -> Dict[str, Any]:
            """Classify text sentiment."""
            return {
                "sentiment": "positive" if "good" in text.lower() else "negative",
                "confidence": 0.85,
            }

        # Get signature from decorated function
        sig = get_signature(sentiment_classifier)
        assert sig is not None

        # Use factory to analyze the signature
        analysis = SignatureInspector.analyze(sig)

        assert analysis["summary"]["input_field_count"] == 1
        assert analysis["summary"]["output_field_count"] == 2
        assert analysis["summary"]["has_instructions"] is True

        # Save and reload signature
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            save_signature(sig, temp_path)
            loaded_sig = load_signature(temp_path)

            # Compare signatures
            comparison = SignatureInspector.compare_signatures(sig, loaded_sig)
            assert comparison["compatibility"]["compatible"] is True
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_class_signature_with_examples(self):
        """Test class-based signature with examples integration."""

        class SentimentAnalysisSignature(Signature):
            """Comprehensive sentiment analysis signature."""

            text: str = Input(description="Text to analyze")
            language: str = Input("en", description="Language code")
            include_keywords: bool = Input(False, description="Include keyword extraction")

            sentiment: str = Output(description="Predicted sentiment")
            confidence: float = Output(description="Confidence score")
            keywords: List[str] = Output([], description="Extracted keywords")

        sig = SentimentAnalysisSignature(
            instructions="Analyze sentiment with optional keyword extraction"
        )

        # Create example set
        examples = ExampleSet()
        examples.add(
            input_data={
                "text": "I absolutely love this product!",
                "language": "en",
                "include_keywords": True,
            },
            output_data={
                "sentiment": "positive",
                "confidence": 0.95,
                "keywords": ["love", "product", "absolutely"],
            },
            metadata={"source": "manual", "verified": True},
        )

        examples.add(
            input_data={
                "text": "This is terrible quality.",
                "language": "en",
                "include_keywords": False,
            },
            output_data={"sentiment": "negative", "confidence": 0.87, "keywords": []},
        )

        # Validate examples against signature
        validation_results = examples.validate_all(sig)
        assert len(validation_results) == 0  # No validation errors

        # Test signature introspection
        summary = SignatureInspector.get_signature_summary(sig)
        assert "3 inputs" in summary
        assert "3 outputs" in summary

        # Export/import examples
        jsonl_data = examples.to_jsonl()
        imported_examples = ExampleSet.from_jsonl(jsonl_data)
        assert len(imported_examples) == len(examples)

    def test_signature_compatibility_workflow(self):
        """Test signature compatibility checking workflow."""

        # Create original signature
        original_sig = create_signature(
            "process(text: str, count: int) -> result: str, metadata: dict"
        )

        # Create compatible signature (same fields)
        compatible_sig = create_signature(
            "handle(text: str, count: int) -> result: str, metadata: dict"
        )

        # Create incompatible signature (different fields)
        incompatible_sig = create_signature(
            "analyze(text: str, threshold: float) -> sentiment: str"
        )

        # Test compatibility
        compatible_comparison = SignatureInspector.compare_signatures(original_sig, compatible_sig)
        assert compatible_comparison["compatibility"]["compatible"] is True

        incompatible_comparison = SignatureInspector.compare_signatures(
            original_sig, incompatible_sig
        )
        assert incompatible_comparison["compatibility"]["compatible"] is False

        # Check field differences
        field_diffs = incompatible_comparison["field_differences"]
        input_diffs = field_diffs["input"]

        assert "count" in input_diffs["only_in_sig1"]
        assert "threshold" in input_diffs["only_in_sig2"]
        assert "text" in input_diffs["common"]


@pytest.mark.integration
@pytest.mark.signature
class TestRealWorldUsagePatterns:
    """Test real-world usage patterns and workflows."""

    def test_progressive_enhancement_pattern(self):
        """Test progressive enhancement: function -> decorator -> examples -> optimization."""

        # Start with plain function
        def classify_text(text: str, threshold: float = 0.5) -> str:
            """Classify text sentiment with configurable threshold."""
            # Simple keyword-based classification
            positive_words = ["good", "great", "excellent", "amazing", "love"]
            negative_words = ["bad", "terrible", "awful", "hate", "horrible"]

            text_lower = text.lower()
            positive_score = sum(1 for word in positive_words if word in text_lower)
            negative_score = sum(1 for word in negative_words if word in text_lower)

            confidence = abs(positive_score - negative_score) / max(len(text.split()), 1)

            if confidence >= threshold:
                return "positive" if positive_score > negative_score else "negative"
            else:
                return "neutral"

        # Step 1: Add signature decorator
        enhanced_classifier = signature(
            "classify(text: str, threshold: float = 0.5) -> sentiment: str",
            instructions="Classify text sentiment with configurable confidence threshold",
        )(classify_text)

        assert has_signature(enhanced_classifier)

        # Step 2: Get signature and add examples
        sig = get_signature(enhanced_classifier)

        # Add training examples
        training_examples = [
            {"text": "I love this product!", "threshold": 0.5, "sentiment": "positive"},
            {"text": "This is terrible quality", "threshold": 0.5, "sentiment": "negative"},
            {"text": "It's okay, nothing special", "threshold": 0.5, "sentiment": "neutral"},
            {"text": "Amazing experience!", "threshold": 0.3, "sentiment": "positive"},
            {"text": "Could be better", "threshold": 0.7, "sentiment": "neutral"},
        ]

        for example_data in training_examples:
            sig.add_example(
                text=example_data["text"],
                threshold=example_data["threshold"],
                sentiment=example_data["sentiment"],
            )

        assert len(sig._examples) == 5

        # Step 3: Analyze performance (simulated)
        analysis = SignatureInspector.analyze(sig)
        assert analysis["summary"]["example_count"] == 5

        # Test the enhanced function still works
        result = enhanced_classifier("This is a great product!")
        assert result in ["positive", "negative", "neutral"]

        # Validate inputs/outputs
        validated_inputs = enhanced_classifier.validate_inputs(text="Test text", threshold=0.6)
        assert validated_inputs["text"] == "Test text"
        assert validated_inputs["threshold"] == 0.6

    def test_multimodal_signature_pattern(self):
        """Test signature patterns for multimodal inputs."""

        # Create signature for image + text analysis
        multimodal_sig = create_signature(
            {
                "instructions": "Analyze image and text together for comprehensive understanding",
                "input_fields": {
                    "image_data": {"type": "bytes", "required": True, "description": "Image data"},
                    "text_prompt": {"type": "str", "required": True, "description": "Text prompt"},
                    "max_tokens": {"type": "int", "required": False, "default": 100},
                    "confidence_threshold": {"type": "float", "required": False, "default": 0.7},
                },
                "output_fields": {
                    "description": {
                        "type": "str",
                        "required": True,
                        "description": "Image description",
                    },
                    "text_analysis": {
                        "type": "str",
                        "required": True,
                        "description": "Text analysis",
                    },
                    "combined_insights": {
                        "type": "list",
                        "required": True,
                        "description": "Combined insights",
                    },
                    "confidence_score": {
                        "type": "float",
                        "required": True,
                        "description": "Overall confidence",
                    },
                },
            }
        )

        # Validate structure
        input_fields = multimodal_sig.get_input_fields()
        output_fields = multimodal_sig.get_output_fields()

        assert len(input_fields) == 4
        assert len(output_fields) == 4

        # Test validation with simulated multimodal data
        mock_image_data = b"fake_image_bytes"

        validated_inputs = multimodal_sig.validate_inputs(
            image_data=mock_image_data,
            text_prompt="Describe what you see and how it relates to this text",
            max_tokens=150,
        )

        assert validated_inputs["image_data"] == mock_image_data
        assert (
            validated_inputs["text_prompt"]
            == "Describe what you see and how it relates to this text"
        )
        assert validated_inputs["max_tokens"] == 150
        assert validated_inputs["confidence_threshold"] == 0.7  # Default

        # Add example with complex output
        multimodal_sig.add_example(
            image_data=mock_image_data,
            text_prompt="What's in this image?",
            max_tokens=100,
            confidence_threshold=0.8,
            description="A cat sitting on a windowsill",
            text_analysis="The prompt asks for object identification",
            combined_insights=["domestic animal", "indoor setting", "natural lighting"],
            confidence_score=0.92,
        )

    def test_signature_evolution_pattern(self):
        """Test signature evolution: v1 -> v2 -> v3 with backward compatibility."""

        # Version 1: Simple signature
        sig_v1 = create_signature("classify(text: str) -> sentiment: str")

        # Version 2: Add confidence output
        sig_v2 = create_signature("classify(text: str) -> sentiment: str, confidence: float")

        # Version 3: Add optional parameters
        sig_v3 = create_signature(
            "classify(text: str, language: str = 'en', model: str = 'default') -> "
            "sentiment: str, confidence: float, language_detected: str"
        )

        # Check evolution compatibility
        v1_v2_comparison = SignatureInspector.compare_signatures(sig_v1, sig_v2)
        v2_v3_comparison = SignatureInspector.compare_signatures(sig_v2, sig_v3)

        # V1 -> V2: Added output field
        v1_v2_output_diffs = v1_v2_comparison["field_differences"]["output"]
        assert "confidence" in v1_v2_output_diffs["only_in_sig2"]
        assert "sentiment" in v1_v2_output_diffs["common"]

        # V2 -> V3: Added input and output fields
        v2_v3_input_diffs = v2_v3_comparison["field_differences"]["input"]
        v2_v3_output_diffs = v2_v3_comparison["field_differences"]["output"]

        assert "language" in v2_v3_input_diffs["only_in_sig2"]
        assert "model" in v2_v3_input_diffs["only_in_sig2"]
        assert "language_detected" in v2_v3_output_diffs["only_in_sig2"]

        # Create examples that work across versions
        basic_example = {"text": "I love this!", "sentiment": "positive"}

        # V1 compatible
        v1_validated = sig_v1.validate_inputs(text=basic_example["text"])
        assert v1_validated["text"] == basic_example["text"]

        # V3 with defaults
        v3_validated = sig_v3.validate_inputs(text=basic_example["text"])
        assert v3_validated["text"] == basic_example["text"]
        assert v3_validated["language"] == "en"  # Default
        assert v3_validated["model"] == "default"  # Default


@pytest.mark.integration
@pytest.mark.signature
class TestPerformanceAndScaling:
    """Test performance characteristics and scaling behavior."""

    def test_large_signature_performance(self):
        """Test performance with large numbers of fields."""

        # Create signature with many fields
        sig = DynamicSignature(instructions="Large signature for performance testing")

        # Add many input fields
        for i in range(50):
            sig.add_input_field(
                f"input_field_{i}",
                str,
                description=f"Input field number {i}",
                required=i % 3 == 0,  # Every 3rd field required
                default=f"default_{i}" if i % 3 != 0 else None,
            )

        # Add many output fields
        for i in range(30):
            sig.add_output_field(f"output_field_{i}", str, description=f"Output field number {i}")

        # Test field retrieval performance
        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()
        all_fields = sig.get_all_fields()

        assert len(input_fields) == 50
        assert len(output_fields) == 30
        assert len(all_fields) == 80

        # Test validation with large input set
        large_input = {f"input_field_{i}": f"value_{i}" for i in range(50)}
        validated = sig.validate_inputs(**large_input)
        assert len(validated) == 50

        # Test string representation performance
        sig_str = str(sig)
        assert "input_field_0" in sig_str
        assert "output_field_0" in sig_str

    def test_many_examples_performance(self):
        """Test performance with large numbers of examples."""

        sig = create_signature("classify(text: str) -> sentiment: str")

        # Create large example set
        example_set = ExampleSet()

        for i in range(1000):
            sentiment = ["positive", "negative", "neutral"][i % 3]
            example_set.add(
                {"text": f"Example text number {i}"},
                {"sentiment": sentiment},
                {"batch": i // 100, "index": i},
            )

        assert len(example_set) == 1000

        # Test sampling performance
        sampled = example_set.sample(100, random_state=42)
        assert len(sampled) == 100

        # Test filtering performance
        positive_examples = example_set.filter(lambda ex: ex.output["sentiment"] == "positive")
        assert len(positive_examples) > 0

        # Test validation performance
        validation_results = example_set.validate_all(sig)
        # Should have no errors for this well-formed data
        assert len(validation_results) == 0

        # Test JSONL export performance
        jsonl_output = example_set.to_jsonl()
        lines = jsonl_output.split("\n")
        assert len([line for line in lines if line.strip()]) == 1000


@pytest.mark.integration
@pytest.mark.signature
class TestErrorRecoveryAndRobustness:
    """Test error recovery and robustness of the signature system."""

    def test_malformed_signature_recovery(self):
        """Test recovery from malformed signature strings."""

        factory = SignatureFactory()

        # Test various malformed strings
        malformed_strings = [
            "completely invalid",
            "func(param) ->",  # Missing output
            "-> output: str",  # Missing input
            "func(param: -> output: str",  # Malformed type
            "func(123invalid: str) -> output: str",  # Invalid field name
        ]

        for malformed in malformed_strings:
            with pytest.raises(SignatureError):
                factory.from_string(malformed)

        # Test that valid signatures still work after errors
        valid_sig = factory.from_string("valid(input: str) -> output: str")
        assert valid_sig is not None

    def test_partial_validation_recovery(self):
        """Test recovery from partial validation failures."""

        sig = create_signature("process(text: str, count: int) -> result: str")

        # Test input validation with mixed valid/invalid data
        try:
            sig.validate_inputs(
                text="valid text",
                count="not_a_number",  # This should fail conversion
            )
        except DataValidationError:
            # Should still be able to validate valid inputs
            valid_inputs = sig.validate_inputs(text="valid text", count=42)
            assert valid_inputs["text"] == "valid text"
            assert valid_inputs["count"] == 42

    def test_signature_persistence_robustness(self):
        """Test robustness of signature save/load operations."""

        # Create complex signature
        sig = create_signature(
            "analyze(text: str, options: dict = {}, flags: list = []) -> "
            "result: str, metadata: dict, scores: list",
            instructions="Complex signature with various types",
        )

        # Add examples
        sig.add_example(
            text="test",
            options={"key": "value"},
            flags=["flag1", "flag2"],
            result="analyzed",
            metadata={"processed": True},
            scores=[0.1, 0.8, 0.9],
        )

        # Test save/load robustness
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            # Save signature
            save_signature(sig, temp_path)

            # Verify file exists and is valid JSON
            assert Path(temp_path).exists()
            with open(temp_path) as f:
                data = json.load(f)
            assert "input_fields" in data
            assert "output_fields" in data

            # Load signature
            loaded_sig = load_signature(temp_path)

            # Verify loaded signature works
            assert loaded_sig is not None
            assert loaded_sig.instructions == sig.instructions

            # Test validation still works
            validated = loaded_sig.validate_inputs(
                text="test input", options={"test": True}, flags=["test_flag"]
            )
            assert validated["text"] == "test input"

        finally:
            Path(temp_path).unlink(missing_ok=True)


@pytest.mark.integration
@pytest.mark.signature
class TestBackwardCompatibility:
    """Test backward compatibility with v2 patterns."""

    def test_v2_style_field_names(self):
        """Test backward compatibility with v2-style field naming."""

        # Test with out_ prefix (should be removed)
        sig = create_signature("text: str -> out_result: str, out_confidence: float")

        output_fields = sig.get_output_fields()

        # Should have clean names without out_ prefix
        assert "result" in output_fields
        assert "confidence" in output_fields
        assert "out_result" not in output_fields
        assert "out_confidence" not in output_fields

    def test_legacy_simple_format(self):
        """Test legacy simple format support."""

        # Simple field names without types
        sig = create_signature("input1, input2, input3")

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        # Should create input fields with str type
        assert len(input_fields) == 3
        assert len(output_fields) == 0

        assert "input1" in input_fields
        assert "input2" in input_fields
        assert "input3" in input_fields

        for field_info in input_fields.values():
            assert field_info["type"] == str

    def test_make_signature_alias(self):
        """Test make_signature backward compatibility alias."""
        from logillm.core.signatures import make_signature

        sig = make_signature("text: str -> result: str")
        assert isinstance(sig, DynamicSignature)

        input_fields = sig.get_input_fields()
        output_fields = sig.get_output_fields()

        assert len(input_fields) == 1
        assert len(output_fields) == 1
        assert "text" in input_fields
        assert "result" in output_fields
