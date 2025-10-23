"""Tests for LogiLLM v3 signature examples system."""

import json
from datetime import datetime

import pytest

from logillm.core.signatures.base import DynamicSignature, Signature
from logillm.core.signatures.examples import Example, ExampleSet, create_example, create_examples
from logillm.core.signatures.fields import Input, Output


@pytest.mark.unit
@pytest.mark.signature
class TestExample:
    """Test Example class functionality."""

    def test_example_creation(self):
        """Test creating Example instance."""
        input_data = {"text": "Hello world", "count": 5}
        output_data = {"result": "processed", "confidence": 0.95}
        metadata = {"source": "test", "created_by": "unit_test"}

        example = Example(input=input_data, output=output_data, metadata=metadata)

        assert example.input == input_data
        assert example.output == output_data
        assert example.metadata == metadata
        assert isinstance(example.created_at, datetime)
        assert example.example_id is not None
        assert len(example.example_id) == 8  # MD5 hash truncated to 8 chars

    def test_example_id_generation(self):
        """Test example ID generation is deterministic."""
        input_data = {"text": "test"}
        output_data = {"result": "test_result"}

        example1 = Example(input=input_data, output=output_data)
        example2 = Example(input=input_data, output=output_data)

        # Same input/output should generate same ID
        assert example1.example_id == example2.example_id

    def test_example_id_uniqueness(self):
        """Test example ID uniqueness for different data."""
        example1 = Example(input={"text": "hello"}, output={"result": "world"})
        example2 = Example(
            input={"text": "hello"},
            output={"result": "universe"},  # Different output
        )

        # Different content should generate different IDs
        assert example1.example_id != example2.example_id

    def test_example_to_dict(self):
        """Test converting example to dictionary."""
        input_data = {"text": "test input"}
        output_data = {"result": "test output"}
        metadata = {"category": "test"}

        example = Example(input=input_data, output=output_data, metadata=metadata)

        example_dict = example.to_dict()

        assert example_dict["input"] == input_data
        assert example_dict["output"] == output_data
        assert example_dict["metadata"] == metadata
        assert "created_at" in example_dict
        assert "example_id" in example_dict
        assert isinstance(example_dict["created_at"], str)  # ISO format

    def test_example_from_dict(self):
        """Test creating example from dictionary."""
        example_data = {
            "input": {"text": "hello"},
            "output": {"result": "world"},
            "metadata": {"source": "dict"},
            "created_at": "2023-12-01T10:00:00",
            "example_id": "test123",
        }

        example = Example.from_dict(example_data)

        assert example.input == {"text": "hello"}
        assert example.output == {"result": "world"}
        assert example.metadata == {"source": "dict"}
        assert example.created_at == datetime.fromisoformat("2023-12-01T10:00:00")
        assert example.example_id == "test123"

    def test_example_from_dict_minimal(self):
        """Test creating example from minimal dictionary."""
        minimal_data = {"input": {"text": "test"}, "output": {"result": "done"}}

        example = Example.from_dict(minimal_data)

        assert example.input == {"text": "test"}
        assert example.output == {"result": "done"}
        assert example.metadata == {}  # Default
        assert isinstance(example.created_at, datetime)
        assert example.example_id is not None

    def test_example_validate_against_signature(self):
        """Test validating example against signature."""

        # Create test signature
        class TestSignature(Signature):
            text: str = Input()
            count: int = Input(5)
            result: str = Output()
            confidence: float = Output()

        sig = TestSignature()

        # Valid example
        valid_example = Example(
            input={"text": "hello", "count": 10}, output={"result": "processed", "confidence": 0.95}
        )

        errors = valid_example.validate_against_signature(sig)
        assert errors == []  # No errors

        # Invalid example - missing required input
        invalid_example = Example(
            input={"count": 5},  # Missing required 'text'
            output={"result": "processed", "confidence": 0.95},
        )

        errors = invalid_example.validate_against_signature(sig)
        assert len(errors) > 0
        assert any("Input validation failed" in error for error in errors)

    def test_example_string_representation(self):
        """Test example string representation."""
        example = Example(
            input={"text": "hello", "count": 5}, output={"result": "world", "confidence": 0.9}
        )

        str_repr = str(example)

        assert example.example_id in str_repr
        assert "text" in str_repr or "count" in str_repr  # Input fields
        assert "result" in str_repr or "confidence" in str_repr  # Output fields


@pytest.mark.unit
@pytest.mark.signature
class TestExampleSet:
    """Test ExampleSet class functionality."""

    def test_example_set_creation_empty(self):
        """Test creating empty ExampleSet."""
        example_set = ExampleSet()

        assert len(example_set) == 0
        assert len(example_set.examples) == 0
        assert bool(example_set) is False  # Empty set is falsy

    def test_example_set_creation_with_examples(self):
        """Test creating ExampleSet with initial examples."""
        examples = [
            Example(input={"text": "hello"}, output={"result": "world"}),
            Example(input={"text": "foo"}, output={"result": "bar"}),
        ]

        example_set = ExampleSet(examples)

        assert len(example_set) == 2
        assert bool(example_set) is True  # Non-empty set is truthy
        assert example_set.examples == examples

    def test_add_example_data(self):
        """Test adding example using data dictionaries."""
        example_set = ExampleSet()

        input_data = {"text": "test input"}
        output_data = {"result": "test output"}
        metadata = {"category": "test"}

        example = example_set.add(input_data, output_data, metadata)

        assert len(example_set) == 1
        assert isinstance(example, Example)
        assert example.input == input_data
        assert example.output == output_data
        assert example.metadata == metadata

    def test_add_example_object(self):
        """Test adding existing Example object."""
        example_set = ExampleSet()

        example = Example(input={"text": "hello"}, output={"result": "world"})

        example_set.add_example(example)

        assert len(example_set) == 1
        assert example_set.examples[0] is example

    def test_remove_example(self):
        """Test removing example by ID."""
        example_set = ExampleSet()

        example1 = example_set.add({"text": "first"}, {"result": "1"})
        example2 = example_set.add({"text": "second"}, {"result": "2"})

        assert len(example_set) == 2

        # Remove first example
        removed = example_set.remove(example1.example_id)
        assert removed is True
        assert len(example_set) == 1
        assert example_set.examples[0] is example2

        # Try to remove non-existent example
        removed = example_set.remove("nonexistent_id")
        assert removed is False
        assert len(example_set) == 1

    def test_get_example(self):
        """Test getting example by ID."""
        example_set = ExampleSet()

        example = example_set.add({"text": "test"}, {"result": "output"})

        retrieved = example_set.get(example.example_id)
        assert retrieved is example

        # Non-existent ID
        not_found = example_set.get("nonexistent_id")
        assert not_found is None

    def test_filter_examples(self):
        """Test filtering examples with predicate."""
        example_set = ExampleSet()

        example_set.add({"text": "positive text"}, {"sentiment": "positive"})
        example_set.add({"text": "negative text"}, {"sentiment": "negative"})
        example_set.add({"text": "more positive"}, {"sentiment": "positive"})

        # Filter positive examples
        positive_examples = example_set.filter(lambda ex: ex.output["sentiment"] == "positive")

        assert len(positive_examples) == 2
        assert isinstance(positive_examples, ExampleSet)

        for example in positive_examples:
            assert example.output["sentiment"] == "positive"

    def test_validate_all_examples(self):
        """Test validating all examples against signature."""

        # Create test signature
        class TestSignature(Signature):
            text: str = Input()
            result: str = Output()

        sig = TestSignature()

        example_set = ExampleSet()

        # Add valid example
        valid_example = example_set.add({"text": "hello"}, {"result": "world"})

        # Add invalid example (missing required field)
        invalid_example = Example(
            input={},  # Missing required 'text'
            output={"result": "incomplete"},
        )
        example_set.add_example(invalid_example)

        validation_results = example_set.validate_all(sig)

        # Should have validation errors for invalid example only
        assert len(validation_results) == 1
        assert invalid_example.example_id in validation_results
        assert len(validation_results[invalid_example.example_id]) > 0

    def test_sample_examples(self):
        """Test sampling random examples."""
        example_set = ExampleSet()

        # Add 10 examples
        for i in range(10):
            example_set.add({"text": f"text_{i}"}, {"result": f"result_{i}"})

        # Sample 3 examples
        sampled = example_set.sample(3, random_state=42)

        assert len(sampled) == 3
        assert isinstance(sampled, ExampleSet)

        # Sample more than available
        all_sampled = example_set.sample(20, random_state=42)
        assert len(all_sampled) == 10  # Returns all available

    def test_split_examples(self):
        """Test splitting examples into train/test sets."""
        example_set = ExampleSet()

        # Add 10 examples
        for i in range(10):
            example_set.add({"text": f"text_{i}"}, {"result": f"result_{i}"})

        train_set, test_set = example_set.split(train_ratio=0.7, random_state=42)

        assert isinstance(train_set, ExampleSet)
        assert isinstance(test_set, ExampleSet)
        assert len(train_set) + len(test_set) == 10
        assert len(train_set) == 7  # 70% of 10
        assert len(test_set) == 3  # 30% of 10

    def test_to_dict(self):
        """Test converting ExampleSet to dictionary."""
        example_set = ExampleSet()

        example_set.add({"text": "hello"}, {"result": "world"})
        example_set.add({"text": "foo"}, {"result": "bar"})

        example_dict = example_set.to_dict()

        assert "examples" in example_dict
        assert "metadata" in example_dict
        assert len(example_dict["examples"]) == 2

        # Check structure of individual examples
        first_example = example_dict["examples"][0]
        assert "input" in first_example
        assert "output" in first_example
        assert "metadata" in first_example

    def test_from_dict(self):
        """Test creating ExampleSet from dictionary."""
        example_data = {
            "examples": [
                {"input": {"text": "hello"}, "output": {"result": "world"}, "metadata": {}},
                {
                    "input": {"text": "foo"},
                    "output": {"result": "bar"},
                    "metadata": {"source": "test"},
                },
            ],
            "metadata": {"count": 2},
        }

        example_set = ExampleSet.from_dict(example_data)

        assert len(example_set) == 2
        assert example_set[0].input == {"text": "hello"}
        assert example_set[1].metadata == {"source": "test"}

    def test_to_jsonl(self):
        """Test exporting ExampleSet as JSONL."""
        example_set = ExampleSet()

        example_set.add({"text": "hello"}, {"result": "world"}, {"category": "greeting"})
        example_set.add({"text": "goodbye"}, {"result": "farewell"}, {"category": "farewell"})

        jsonl_output = example_set.to_jsonl()

        lines = jsonl_output.strip().split("\n")
        assert len(lines) == 2

        # Each line should be valid JSON
        for line in lines:
            data = json.loads(line)
            assert "input" in data
            assert "output" in data
            assert "metadata" in data

    def test_from_jsonl(self):
        """Test importing ExampleSet from JSONL."""
        jsonl_data = """{"input": {"text": "hello"}, "output": {"result": "world"}, "metadata": {"source": "jsonl"}}
{"input": {"text": "foo"}, "output": {"result": "bar"}, "metadata": {}}"""

        example_set = ExampleSet.from_jsonl(jsonl_data)

        assert len(example_set) == 2
        assert example_set[0].input == {"text": "hello"}
        assert example_set[0].metadata == {"source": "jsonl"}
        assert example_set[1].input == {"text": "foo"}

    def test_from_jsonl_empty_lines(self):
        """Test importing JSONL with empty lines."""
        jsonl_data = """{"input": {"text": "hello"}, "output": {"result": "world"}, "metadata": {}}

{"input": {"text": "foo"}, "output": {"result": "bar"}, "metadata": {}}

"""

        example_set = ExampleSet.from_jsonl(jsonl_data)

        # Should ignore empty lines
        assert len(example_set) == 2

    def test_deduplicate_examples(self):
        """Test deduplicating examples."""
        example_set = ExampleSet()

        # Add same example twice (different objects, same content)
        example_set.add({"text": "hello"}, {"result": "world"})
        example_set.add({"text": "hello"}, {"result": "world"})  # Duplicate
        example_set.add({"text": "different"}, {"result": "content"})

        assert len(example_set) == 3  # Before deduplication

        deduplicated = example_set.deduplicate()

        assert len(deduplicated) == 2  # After deduplication
        assert isinstance(deduplicated, ExampleSet)

    def test_example_set_indexing(self):
        """Test ExampleSet indexing and iteration."""
        example_set = ExampleSet()

        example1 = example_set.add({"text": "first"}, {"result": "1"})
        example2 = example_set.add({"text": "second"}, {"result": "2"})

        # Test indexing
        assert example_set[0] is example1
        assert example_set[1] is example2

        # Test iteration
        examples_list = list(example_set)
        assert len(examples_list) == 2
        assert examples_list[0] is example1
        assert examples_list[1] is example2


@pytest.mark.unit
@pytest.mark.signature
class TestCreateFunctions:
    """Test create_example and create_examples functions."""

    def test_create_example_function(self):
        """Test create_example function."""
        input_data = {"text": "test input"}
        output_data = {"result": "test output"}
        metadata = {"source": "function", "priority": 1}

        example = create_example(input_data, output_data, **metadata)

        assert isinstance(example, Example)
        assert example.input == input_data
        assert example.output == output_data
        assert example.metadata["source"] == "function"
        assert example.metadata["priority"] == 1

    def test_create_examples_function(self):
        """Test create_examples function."""
        examples_data = [
            {
                "input": {"text": "hello"},
                "output": {"result": "world"},
                "metadata": {"category": "greeting"},
            },
            {
                "input": {"text": "goodbye"},
                "output": {"result": "farewell"},
                "metadata": {"category": "farewell"},
            },
        ]

        example_set = create_examples(examples_data)

        assert isinstance(example_set, ExampleSet)
        assert len(example_set) == 2

        assert example_set[0].input == {"text": "hello"}
        assert example_set[0].output == {"result": "world"}
        assert example_set[0].metadata == {"category": "greeting"}

        assert example_set[1].input == {"text": "goodbye"}
        assert example_set[1].metadata == {"category": "farewell"}

    def test_create_examples_minimal(self):
        """Test create_examples with minimal data."""
        examples_data = [
            {"input": {"text": "test1"}, "output": {"result": "output1"}},
            {"input": {"text": "test2"}, "output": {"result": "output2"}},
        ]

        example_set = create_examples(examples_data)

        assert len(example_set) == 2

        # Metadata should default to empty dict
        assert example_set[0].metadata == {}
        assert example_set[1].metadata == {}


@pytest.mark.unit
@pytest.mark.signature
class TestExampleIntegration:
    """Test examples integration with signatures."""

    def test_example_validation_with_dynamic_signature(self):
        """Test example validation with DynamicSignature."""
        sig = DynamicSignature()
        sig.add_input_field("text", str, required=True)
        sig.add_input_field("count", int, required=False, default=1)
        sig.add_output_field("result", str, required=True)

        # Valid example
        valid_example = Example(input={"text": "hello", "count": 5}, output={"result": "processed"})

        errors = valid_example.validate_against_signature(sig)
        assert errors == []

        # Invalid example - missing required output
        invalid_example = Example(
            input={"text": "hello"},
            output={},  # Missing required 'result'
        )

        errors = invalid_example.validate_against_signature(sig)
        assert len(errors) > 0
        assert any("Output validation failed" in error for error in errors)

    def test_signature_with_examples(self):
        """Test adding examples to signature."""

        class TestSignature(Signature):
            text: str = Input()
            sentiment: str = Output()

        sig = TestSignature()

        # Add examples to signature
        sig.add_example(text="Great product!", sentiment="positive")
        sig.add_example(text="Terrible service", sentiment="negative")

        assert hasattr(sig, "_examples")
        assert len(sig._examples) == 2

        # Check example structure
        first_example = sig._examples[0]
        assert first_example["input"] == {"text": "Great product!"}
        assert first_example["output"] == {"sentiment": "positive"}

    def test_example_set_validation_against_signature(self):
        """Test validating ExampleSet against signature."""

        class ValidationSignature(Signature):
            text: str = Input()
            count: int = Input(1)
            result: str = Output()

        sig = ValidationSignature()

        example_set = ExampleSet()

        # Add valid examples
        example_set.add({"text": "hello", "count": 2}, {"result": "hello hello"})
        example_set.add(
            {"text": "world"},  # count will use default
            {"result": "world"},
        )

        # Add invalid example
        invalid_example = Example(
            input={"count": 5},  # Missing required 'text'
            output={"result": "incomplete"},
        )
        example_set.add_example(invalid_example)

        validation_results = example_set.validate_all(sig)

        # Should only have errors for the invalid example
        assert len(validation_results) == 1
        assert invalid_example.example_id in validation_results


@pytest.mark.unit
@pytest.mark.signature
class TestExampleErrorHandling:
    """Test examples error handling and edge cases."""

    def test_example_validation_exception_handling(self):
        """Test example validation handles exceptions gracefully."""
        # Create signature that might cause validation issues
        sig = DynamicSignature()
        sig.add_input_field("text", str, required=True)
        sig.add_output_field("result", str, required=True)

        # Create example with data that causes validation error
        problematic_example = Example(
            input={},  # Missing required field
            output={"result": "test"},
        )

        # Should return error messages, not raise exceptions
        errors = problematic_example.validate_against_signature(sig)
        assert len(errors) > 0
        assert all(isinstance(error, str) for error in errors)

    def test_example_id_collision_handling(self):
        """Test handling of example ID collisions."""
        # Create examples with identical content
        example1 = Example(input={"text": "identical"}, output={"result": "same"})
        example2 = Example(input={"text": "identical"}, output={"result": "same"})

        # Should have same ID (collision)
        assert example1.example_id == example2.example_id

        # ExampleSet deduplication should handle this
        example_set = ExampleSet()
        example_set.add_example(example1)
        example_set.add_example(example2)

        deduplicated = example_set.deduplicate()
        assert len(deduplicated) == 1  # Only one unique example

    def test_malformed_jsonl_handling(self):
        """Test handling of malformed JSONL data."""
        malformed_jsonl = """{"input": {"text": "valid"}, "output": {"result": "valid"}, "metadata": {}}
invalid json line
{"input": {"text": "another valid"}, "output": {"result": "valid"}, "metadata": {}}"""

        # Should raise JSON decode error for malformed line
        with pytest.raises(json.JSONDecodeError):
            ExampleSet.from_jsonl(malformed_jsonl)

    def test_empty_example_set_operations(self):
        """Test operations on empty ExampleSet."""
        empty_set = ExampleSet()

        # Sample from empty set
        sampled = empty_set.sample(5)
        assert len(sampled) == 0

        # Split empty set
        train, test = empty_set.split()
        assert len(train) == 0
        assert len(test) == 0

        # Filter empty set
        filtered = empty_set.filter(lambda x: True)
        assert len(filtered) == 0

        # Deduplicate empty set
        deduped = empty_set.deduplicate()
        assert len(deduped) == 0
