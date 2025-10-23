# Test Specification: Phase 07, Task 005 - Signature Validation & Error Surfaces

## Overview
Comprehensive test specification for signature validation, focusing on validating adapter outputs against signature models with detailed error reporting, field path tracking, type validation and coercion, constraint validation, and actionable error messages.

## Test Categories

### 1. Field-Level Validation Tests

#### Test: Required Field Validation
```python
def test_required_field_validation():
    """Test validation of required fields in signature output."""
    sig = create_signature("text -> result: str, score: float")
    adapter = JSONAdapter(sig)

    # Missing required field
    partial_output = {"result": "success"}

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(partial_output)

    error = exc_info.value
    assert "score" in str(error)
    assert "required" in str(error).lower()

    # Check error structure includes field path
    assert error.errors[0]["loc"] == ("score",)
    assert error.errors[0]["type"] == "missing"


def test_optional_field_handling():
    """Test validation of optional fields with defaults."""
    class TestSig(Signature):
        text: str = Input()
        result: str = Output()
        confidence: Optional[float] = Output(default=None)
        metadata: dict = Output(default_factory=dict)

    adapter = JSONAdapter(TestSig)

    # Should validate successfully with missing optional fields
    output = {"result": "success"}
    validated = adapter.validate_output(output)

    assert validated["result"] == "success"
    assert validated["confidence"] is None
    assert validated["metadata"] == {}


def test_extra_field_handling():
    """Test handling of unexpected fields in output."""
    sig = create_signature("text -> result: str")
    adapter = JSONAdapter(sig, strict=True)

    # Extra fields should raise error in strict mode
    output_with_extra = {
        "result": "success",
        "unexpected_field": "value"
    }

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(output_with_extra)

    error = exc_info.value
    assert "unexpected_field" in str(error)
    assert "extra" in str(error).lower()

    # In non-strict mode, should filter extra fields
    adapter_lenient = JSONAdapter(sig, strict=False)
    validated = adapter_lenient.validate_output(output_with_extra)
    assert "unexpected_field" not in validated
    assert validated["result"] == "success"
```

#### Test: Field Path Tracking
```python
def test_nested_field_path_tracking():
    """Test error reporting includes accurate field paths for nested structures."""
    class NestedSig(Signature):
        data: dict = Output()

    # Define nested structure
    nested_schema = {
        "data": {
            "user": {
                "name": str,
                "age": int,
                "preferences": {
                    "theme": str,
                    "notifications": bool
                }
            },
            "scores": list[float]
        }
    }

    adapter = JSONAdapter(NestedSig, schema=nested_schema)

    # Invalid type deep in structure
    invalid_output = {
        "data": {
            "user": {
                "name": "John",
                "age": "thirty",  # Should be int
                "preferences": {
                    "theme": "dark",
                    "notifications": "yes"  # Should be bool
                }
            },
            "scores": [1.0, "invalid", 3.0]  # Mixed types
        }
    }

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value

    # Check field paths are correctly reported
    field_paths = {tuple(e["loc"]) for e in error.errors}

    assert ("data", "user", "age") in field_paths
    assert ("data", "user", "preferences", "notifications") in field_paths
    assert ("data", "scores", 1) in field_paths


def test_array_field_path_tracking():
    """Test field path tracking for arrays and list elements."""
    sig = create_signature("text -> items: list[dict]")

    # Array with invalid items
    output = {
        "items": [
            {"id": 1, "name": "valid"},
            {"id": "invalid", "name": "item2"},  # id should be int
            {"name": "item3"},  # missing id
            {"id": 4, "name": None}  # name should be string
        ]
    }

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(output)

    error = exc_info.value

    # Check array index paths
    field_paths = {tuple(e["loc"]) for e in error.errors}

    assert ("items", 1, "id") in field_paths
    assert ("items", 2, "id") in field_paths
    assert ("items", 3, "name") in field_paths
```

### 2. Type Validation and Coercion Tests

#### Test: Basic Type Validation
```python
@pytest.mark.parametrize("field_type,valid_value,invalid_value,expected_error", [
    (str, "hello", 123, "str_type"),
    (int, 42, "not_a_number", "int_parsing"),
    (float, 3.14, "not_a_float", "float_parsing"),
    (bool, True, "maybe", "bool_parsing"),
    (list, [1, 2, 3], "not_a_list", "list_type"),
    (dict, {"key": "value"}, "not_a_dict", "dict_type"),
])
def test_basic_type_validation(field_type, valid_value, invalid_value, expected_error):
    """Test validation of basic Python types."""
    sig = create_signature(f"text -> result: {field_type.__name__}")
    adapter = JSONAdapter(sig)

    # Valid value should pass
    valid_output = {"result": valid_value}
    validated = adapter.validate_output(valid_output)
    assert validated["result"] == valid_value

    # Invalid value should raise error
    invalid_output = {"result": invalid_value}
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value
    assert expected_error in error.errors[0]["type"]
    assert error.errors[0]["loc"] == ("result",)


def test_numeric_string_coercion():
    """Test coercion of numeric strings to numbers."""
    sig = create_signature("text -> score: float, count: int")
    adapter = JSONAdapter(sig, coerce=True)

    # String numbers should be coerced
    output = {"score": "3.14", "count": "42"}
    validated = adapter.validate_output(output)

    assert validated["score"] == 3.14
    assert isinstance(validated["score"], float)
    assert validated["count"] == 42
    assert isinstance(validated["count"], int)

    # Invalid string numbers should still fail
    invalid_output = {"score": "not_a_number", "count": "42"}
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value
    assert error.errors[0]["loc"] == ("score",)
    assert "float_parsing" in error.errors[0]["type"]


def test_boolean_coercion():
    """Test flexible boolean coercion."""
    sig = create_signature("text -> flag: bool")
    adapter = JSONAdapter(sig, coerce=True)

    true_values = [
        "true", "True", "TRUE", "yes", "Yes", "YES",
        "1", "on", "On", "enabled", True, 1
    ]
    false_values = [
        "false", "False", "FALSE", "no", "No", "NO",
        "0", "off", "Off", "disabled", False, 0
    ]

    for value in true_values:
        output = {"flag": value}
        validated = adapter.validate_output(output)
        assert validated["flag"] is True, f"Failed for {value}"

    for value in false_values:
        output = {"flag": value}
        validated = adapter.validate_output(output)
        assert validated["flag"] is False, f"Failed for {value}"

    # Ambiguous values should fail
    with pytest.raises(ValidationError):
        adapter.validate_output({"flag": "maybe"})


def test_list_coercion():
    """Test coercion of various formats to lists."""
    sig = create_signature("text -> items: list[str]")
    adapter = JSONAdapter(sig, coerce=True)

    # Different list formats
    test_cases = [
        # (input, expected_output)
        (["a", "b", "c"], ["a", "b", "c"]),  # Already list
        ("a,b,c", ["a", "b", "c"]),  # CSV
        ("a, b, c", ["a", "b", "c"]),  # CSV with spaces
        ("a;b;c", ["a", "b", "c"]),  # Semicolon separated
        ("a\nb\nc", ["a", "b", "c"]),  # Newline separated
        ("• a\n• b\n• c", ["a", "b", "c"]),  # Bullet points
        ("- a\n- b\n- c", ["a", "b", "c"]),  # Dashes
        ('["a", "b", "c"]', ["a", "b", "c"]),  # JSON string
    ]

    for input_value, expected in test_cases:
        output = {"items": input_value}
        validated = adapter.validate_output(output)
        assert validated["items"] == expected, f"Failed for {input_value}"


def test_datetime_coercion():
    """Test datetime parsing and coercion."""
    from datetime import datetime

    sig = create_signature("text -> timestamp: datetime")
    adapter = JSONAdapter(sig, coerce=True)

    # Various datetime formats
    test_cases = [
        "2023-12-25T10:30:00",
        "2023-12-25 10:30:00",
        "2023-12-25",
        "Dec 25, 2023",
        "25/12/2023",
        "12/25/2023 10:30",
    ]

    for dt_string in test_cases:
        output = {"timestamp": dt_string}
        validated = adapter.validate_output(output)
        assert isinstance(validated["timestamp"], datetime)

    # Invalid datetime should fail
    with pytest.raises(ValidationError):
        adapter.validate_output({"timestamp": "not_a_date"})
```

#### Test: Union Type Handling
```python
def test_union_type_validation():
    """Test validation of Union types."""
    sig = create_signature("text -> result: Union[str, int, float]")
    adapter = JSONAdapter(sig)

    # Should accept any of the union types
    valid_outputs = [
        {"result": "string_value"},
        {"result": 42},
        {"result": 3.14},
    ]

    for output in valid_outputs:
        validated = adapter.validate_output(output)
        assert validated["result"] == output["result"]

    # Should reject types not in union
    with pytest.raises(ValidationError):
        adapter.validate_output({"result": []})


def test_optional_type_validation():
    """Test validation of Optional types."""
    sig = create_signature("text -> result: Optional[str]")
    adapter = JSONAdapter(sig)

    # Should accept None
    validated = adapter.validate_output({"result": None})
    assert validated["result"] is None

    # Should accept the wrapped type
    validated = adapter.validate_output({"result": "value"})
    assert validated["result"] == "value"

    # Should reject other types
    with pytest.raises(ValidationError):
        adapter.validate_output({"result": 123})


def test_generic_type_validation():
    """Test validation of generic types like List[T], Dict[K,V]."""
    sig = create_signature("""
        text ->
        names: list[str],
        scores: dict[str, float],
        pairs: list[tuple[str, int]]
    """)
    adapter = JSONAdapter(sig)

    valid_output = {
        "names": ["Alice", "Bob", "Charlie"],
        "scores": {"Alice": 95.5, "Bob": 87.2},
        "pairs": [("item1", 1), ("item2", 2)]
    }

    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test invalid element types
    invalid_outputs = [
        {"names": ["Alice", 123], "scores": {}, "pairs": []},  # Invalid list element
        {"names": [], "scores": {"Alice": "not_float"}, "pairs": []},  # Invalid dict value
        {"names": [], "scores": {}, "pairs": [("item", "not_int")]},  # Invalid tuple element
    ]

    for invalid_output in invalid_outputs:
        with pytest.raises(ValidationError):
            adapter.validate_output(invalid_output)
```

### 3. Constraint Validation Tests

#### Test: Numeric Constraints
```python
def test_numeric_constraints():
    """Test validation of numeric constraints (ge, le, gt, lt)."""
    class TestSig(Signature):
        score: float = Output(ge=0.0, le=1.0)
        rating: int = Output(gt=0, lt=10)
        percentage: float = Output(ge=0, le=100)

    adapter = JSONAdapter(TestSig)

    # Valid values
    valid_output = {"score": 0.85, "rating": 5, "percentage": 75.5}
    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test boundary conditions
    boundary_valid = {"score": 0.0, "rating": 1, "percentage": 0.0}
    validated = adapter.validate_output(boundary_valid)
    assert validated == boundary_valid

    boundary_valid = {"score": 1.0, "rating": 9, "percentage": 100.0}
    validated = adapter.validate_output(boundary_valid)
    assert validated == boundary_valid

    # Test constraint violations
    invalid_cases = [
        ({"score": -0.1, "rating": 5, "percentage": 50}, "score", "greater_than_equal"),
        ({"score": 1.1, "rating": 5, "percentage": 50}, "score", "less_than_equal"),
        ({"score": 0.5, "rating": 0, "percentage": 50}, "rating", "greater_than"),
        ({"score": 0.5, "rating": 10, "percentage": 50}, "rating", "less_than"),
        ({"score": 0.5, "rating": 5, "percentage": -1}, "percentage", "greater_than_equal"),
        ({"score": 0.5, "rating": 5, "percentage": 101}, "percentage", "less_than_equal"),
    ]

    for invalid_output, field, constraint in invalid_cases:
        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        assert error.errors[0]["loc"] == (field,)
        assert constraint in error.errors[0]["type"]


def test_string_constraints():
    """Test validation of string constraints (min_length, max_length, pattern)."""
    import re

    class TestSig(Signature):
        short_text: str = Output(min_length=3, max_length=10)
        email: str = Output(pattern=r'^[^@]+@[^@]+\.[^@]+$')
        code: str = Output(pattern=r'^[A-Z]{2,3}-\d{3,4}$')

    adapter = JSONAdapter(TestSig)

    # Valid values
    valid_output = {
        "short_text": "hello",
        "email": "user@example.com",
        "code": "ABC-1234"
    }
    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test constraint violations
    invalid_cases = [
        # Length constraints
        ({"short_text": "hi", "email": "user@example.com", "code": "ABC-1234"},
         "short_text", "string_too_short"),
        ({"short_text": "very_long_text", "email": "user@example.com", "code": "ABC-1234"},
         "short_text", "string_too_long"),

        # Pattern constraints
        ({"short_text": "hello", "email": "invalid_email", "code": "ABC-1234"},
         "email", "string_pattern_mismatch"),
        ({"short_text": "hello", "email": "user@example.com", "code": "invalid-code"},
         "code", "string_pattern_mismatch"),
    ]

    for invalid_output, field, constraint in invalid_cases:
        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        assert error.errors[0]["loc"] == (field,)
        assert constraint in error.errors[0]["type"]


def test_collection_constraints():
    """Test validation of collection constraints (min_items, max_items)."""
    class TestSig(Signature):
        tags: list[str] = Output(min_items=1, max_items=5)
        metadata: dict = Output(min_items=0, max_items=10)

    adapter = JSONAdapter(TestSig)

    # Valid values
    valid_output = {
        "tags": ["tag1", "tag2"],
        "metadata": {"key1": "value1", "key2": "value2"}
    }
    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test constraint violations
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output({"tags": [], "metadata": {}})  # tags too short

    error = exc_info.value
    assert error.errors[0]["loc"] == ("tags",)
    assert "list_too_short" in error.errors[0]["type"]

    with pytest.raises(ValidationError):
        adapter.validate_output({
            "tags": ["tag1"] * 6,  # too many tags
            "metadata": {}
        })


def test_custom_validators():
    """Test custom validator functions."""
    from pydantic import field_validator

    class TestSig(Signature):
        email: str = Output()
        password: str = Output()

        @field_validator('email')
        @classmethod
        def validate_email_domain(cls, v):
            if not v.endswith('@company.com'):
                raise ValueError('Email must be from company.com domain')
            return v

        @field_validator('password')
        @classmethod
        def validate_password_strength(cls, v):
            if len(v) < 8:
                raise ValueError('Password must be at least 8 characters')
            if not any(c.isupper() for c in v):
                raise ValueError('Password must contain uppercase letter')
            if not any(c.isdigit() for c in v):
                raise ValueError('Password must contain digit')
            return v

    adapter = JSONAdapter(TestSig)

    # Valid values
    valid_output = {"email": "user@company.com", "password": "SecurePass123"}
    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test custom validation failures
    invalid_cases = [
        ({"email": "user@other.com", "password": "SecurePass123"},
         "email", "company.com domain"),
        ({"email": "user@company.com", "password": "short"},
         "password", "at least 8 characters"),
        ({"email": "user@company.com", "password": "lowercase123"},
         "password", "uppercase letter"),
        ({"email": "user@company.com", "password": "NoDigits"},
         "password", "contain digit"),
    ]

    for invalid_output, field, error_text in invalid_cases:
        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        assert error.errors[0]["loc"] == (field,)
        assert error_text in str(error.errors[0]["msg"])
```

### 4. Cross-Field Validation Tests

#### Test: Cross-Field Dependencies
```python
def test_cross_field_validation():
    """Test validation across multiple fields."""
    from pydantic import model_validator

    class TestSig(Signature):
        start_date: str = Output()
        end_date: str = Output()
        duration_days: int = Output()

        @model_validator(mode='after')
        def validate_date_consistency(self):
            from datetime import datetime, timedelta

            start = datetime.fromisoformat(self.start_date)
            end = datetime.fromisoformat(self.end_date)

            if end <= start:
                raise ValueError('end_date must be after start_date')

            actual_duration = (end - start).days
            if abs(actual_duration - self.duration_days) > 1:
                raise ValueError(f'duration_days ({self.duration_days}) does not match date range ({actual_duration} days)')

            return self

    adapter = JSONAdapter(TestSig)

    # Valid values
    valid_output = {
        "start_date": "2023-01-01",
        "end_date": "2023-01-08",
        "duration_days": 7
    }
    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test cross-field validation failures
    invalid_cases = [
        # End before start
        {
            "start_date": "2023-01-08",
            "end_date": "2023-01-01",
            "duration_days": 7
        },
        # Duration mismatch
        {
            "start_date": "2023-01-01",
            "end_date": "2023-01-08",
            "duration_days": 10
        }
    ]

    for invalid_output in invalid_cases:
        with pytest.raises(ValidationError):
            adapter.validate_output(invalid_output)


def test_conditional_required_fields():
    """Test conditionally required fields based on other field values."""
    from pydantic import model_validator

    class TestSig(Signature):
        type: str = Output()
        email: Optional[str] = Output(default=None)
        phone: Optional[str] = Output(default=None)
        address: Optional[str] = Output(default=None)

        @model_validator(mode='after')
        def validate_contact_info(self):
            if self.type == 'email' and not self.email:
                raise ValueError('email is required when type is "email"')
            if self.type == 'phone' and not self.phone:
                raise ValueError('phone is required when type is "phone"')
            if self.type == 'mail' and not self.address:
                raise ValueError('address is required when type is "mail"')
            return self

    adapter = JSONAdapter(TestSig)

    # Valid cases
    valid_cases = [
        {"type": "email", "email": "user@example.com"},
        {"type": "phone", "phone": "+1234567890"},
        {"type": "mail", "address": "123 Main St"},
        {"type": "other"},  # No additional requirements
    ]

    for valid_output in valid_cases:
        validated = adapter.validate_output(valid_output)
        assert validated["type"] == valid_output["type"]

    # Invalid cases - missing required conditional fields
    invalid_cases = [
        {"type": "email"},  # Missing email
        {"type": "phone"},  # Missing phone
        {"type": "mail"},   # Missing address
    ]

    for invalid_output in invalid_cases:
        with pytest.raises(ValidationError):
            adapter.validate_output(invalid_output)
```

### 5. Error Message Quality Tests

#### Test: Actionable Error Messages
```python
def test_error_message_clarity():
    """Test that error messages are clear and actionable."""
    class TestSig(Signature):
        score: float = Output(ge=0, le=1, description="Confidence score between 0 and 1")
        category: str = Output(pattern=r'^(pos|neg|neu)$', description="Sentiment category: pos, neg, or neu")
        tags: list[str] = Output(min_items=1, max_items=3, description="1-3 relevant tags")

    adapter = JSONAdapter(TestSig)

    # Test numeric constraint error
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output({"score": 1.5, "category": "pos", "tags": ["tag1"]})

    error = exc_info.value
    error_msg = str(error)

    # Should mention the field name
    assert "score" in error_msg
    # Should mention the constraint
    assert "1" in error_msg or "less" in error_msg.lower()
    # Should be specific about the violation
    assert "1.5" in error_msg

    # Test pattern error
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output({"score": 0.8, "category": "positive", "tags": ["tag1"]})

    error = exc_info.value
    error_msg = str(error)

    # Should mention the field and pattern
    assert "category" in error_msg
    assert "pattern" in error_msg.lower() or "match" in error_msg.lower()

    # Test length constraint error
    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output({"score": 0.8, "category": "pos", "tags": []})

    error = exc_info.value
    error_msg = str(error)

    # Should mention minimum requirement
    assert "tags" in error_msg
    assert "1" in error_msg or "least" in error_msg.lower()


def test_error_message_suggestions():
    """Test that error messages include helpful suggestions."""
    class TestSig(Signature):
        status: str = Output(pattern=r'^(active|inactive|pending)$')
        priority: int = Output(ge=1, le=5)

    adapter = JSONAdapter(TestSig)

    # Create custom error handler that adds suggestions
    def enhanced_error_handler(field_name: str, error_type: str, value: Any) -> str:
        if field_name == "status" and error_type == "string_pattern_mismatch":
            return f"Invalid status '{value}'. Must be one of: active, inactive, pending"
        elif field_name == "priority" and "greater" in error_type:
            return f"Priority {value} is too low. Must be between 1-5"
        elif field_name == "priority" and "less" in error_type:
            return f"Priority {value} is too high. Must be between 1-5"
        return f"Invalid {field_name}: {value}"

    adapter.error_handler = enhanced_error_handler

    # Test with suggestions
    test_cases = [
        ({"status": "enabled", "priority": 3}, "status", "Must be one of"),
        ({"status": "active", "priority": 0}, "priority", "too low"),
        ({"status": "active", "priority": 10}, "priority", "too high"),
    ]

    for invalid_output, field, expected_suggestion in test_cases:
        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error_msg = str(exc_info.value)
        assert expected_suggestion in error_msg


def test_multiple_error_aggregation():
    """Test that multiple validation errors are aggregated properly."""
    class TestSig(Signature):
        name: str = Output(min_length=2, max_length=20)
        age: int = Output(ge=0, le=150)
        email: str = Output(pattern=r'^[^@]+@[^@]+\.[^@]+$')
        tags: list[str] = Output(min_items=1)

    adapter = JSONAdapter(TestSig)

    # Multiple errors at once
    invalid_output = {
        "name": "x",  # too short
        "age": -5,    # negative
        "email": "invalid",  # bad format
        "tags": []    # empty list
    }

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value

    # Should have all 4 errors
    assert len(error.errors) == 4

    # Check all fields are covered
    error_fields = {tuple(e["loc"]) for e in error.errors}
    expected_fields = {("name",), ("age",), ("email",), ("tags",)}
    assert error_fields == expected_fields

    # Error message should mention all problems
    error_msg = str(error)
    assert "name" in error_msg
    assert "age" in error_msg
    assert "email" in error_msg
    assert "tags" in error_msg
```

### 6. Integration with Exception System Tests

#### Test: Exception Type Mapping
```python
def test_validation_exception_mapping():
    """Test mapping of validation errors to LogiLLM exception types."""
    from logillm.exceptions import (
        ValidationError as LogiLLMValidationError,
        TypeCoercionError,
        ConstraintViolationError,
        RequiredFieldError
    )

    sig = create_signature("text -> result: str, score: float")
    adapter = JSONAdapter(sig)

    # Test different error types map to appropriate exceptions
    error_cases = [
        # Missing required field -> RequiredFieldError
        ({}, RequiredFieldError, "result"),

        # Type mismatch -> TypeCoercionError
        ({"result": "text", "score": "not_a_number"}, TypeCoercionError, "score"),

        # Constraint violation -> ConstraintViolationError
        ({"result": "text", "score": -1.0}, ConstraintViolationError, "score"),
    ]

    for invalid_output, expected_exception, expected_field in error_cases:
        with pytest.raises(expected_exception) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        assert expected_field in str(error)

        # Check error metadata
        assert hasattr(error, 'field_path')
        assert hasattr(error, 'field_value')
        assert hasattr(error, 'suggestion')


def test_exception_context_information():
    """Test that exceptions include rich context information."""
    from logillm.exceptions import ValidationError as LogiLLMValidationError

    class TestSig(Signature):
        nested: dict = Output()

    adapter = JSONAdapter(TestSig)

    # Nested validation error
    invalid_output = {
        "nested": {
            "user": {
                "age": "not_a_number"
            }
        }
    }

    with pytest.raises(LogiLLMValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value

    # Should include full context
    assert error.field_path == ["nested", "user", "age"]
    assert error.field_value == "not_a_number"
    assert error.signature_class == TestSig
    assert error.adapter_type == "JSONAdapter"

    # Should include suggestions
    assert "integer" in error.suggestion or "number" in error.suggestion

    # Should include serializable error data
    error_data = error.to_dict()
    assert error_data["field_path"] == ["nested", "user", "age"]
    assert error_data["error_type"] == "type_validation"
    assert "suggestion" in error_data


def test_error_recovery_suggestions():
    """Test generation of specific recovery suggestions."""
    sig = create_signature("text -> category: str, confidence: float, tags: list[str]")
    adapter = JSONAdapter(sig)

    # Test suggestion generation for different error types
    error_cases = [
        # Type mismatch
        ({"category": "pos", "confidence": "high", "tags": ["good"]},
         "confidence", "convert.*number|numeric|float"),

        # Missing field
        ({"confidence": 0.8, "tags": ["good"]},
         "category", "provide.*category|add.*field"),

        # Wrong list format
        ({"category": "pos", "confidence": 0.8, "tags": "good,great"},
         "tags", "array|list|format"),
    ]

    for invalid_output, field, suggestion_pattern in error_cases:
        with pytest.raises(LogiLLMValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        if field in error.field_path:
            import re
            assert re.search(suggestion_pattern, error.suggestion, re.IGNORECASE)
```

### 7. Nested Field Validation Tests

#### Test: Deep Nested Structures
```python
def test_deep_nested_validation():
    """Test validation of deeply nested data structures."""
    class DeepSig(Signature):
        analysis: dict = Output()

    # Define 4-level deep structure
    schema = {
        "analysis": {
            "document": {
                "sections": [
                    {
                        "title": str,
                        "content": {
                            "paragraphs": [
                                {
                                    "text": str,
                                    "sentiment": {
                                        "score": float,
                                        "label": str
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        }
    }

    adapter = JSONAdapter(DeepSig, schema=schema)

    # Valid nested structure
    valid_output = {
        "analysis": {
            "document": {
                "sections": [
                    {
                        "title": "Introduction",
                        "content": {
                            "paragraphs": [
                                {
                                    "text": "This is a paragraph.",
                                    "sentiment": {
                                        "score": 0.8,
                                        "label": "positive"
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        }
    }

    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Invalid deep nested value
    invalid_output = {
        "analysis": {
            "document": {
                "sections": [
                    {
                        "title": "Introduction",
                        "content": {
                            "paragraphs": [
                                {
                                    "text": "This is a paragraph.",
                                    "sentiment": {
                                        "score": "not_a_number",  # Error at depth 6
                                        "label": "positive"
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        }
    }

    with pytest.raises(ValidationError) as exc_info:
        adapter.validate_output(invalid_output)

    error = exc_info.value
    # Check exact path is reported
    expected_path = ("analysis", "document", "sections", 0, "content", "paragraphs", 0, "sentiment", "score")
    assert error.errors[0]["loc"] == expected_path


def test_mixed_nested_types():
    """Test validation of mixed nested types (objects, arrays, primitives)."""
    class MixedSig(Signature):
        results: list[dict] = Output()

    schema = {
        "results": [
            {
                "id": int,
                "metadata": {
                    "tags": [str],
                    "scores": {
                        "primary": float,
                        "secondary": [float]
                    }
                },
                "status": str
            }
        ]
    }

    adapter = JSONAdapter(MixedSig, schema=schema)

    # Valid mixed structure
    valid_output = {
        "results": [
            {
                "id": 1,
                "metadata": {
                    "tags": ["tag1", "tag2"],
                    "scores": {
                        "primary": 0.95,
                        "secondary": [0.8, 0.7, 0.9]
                    }
                },
                "status": "complete"
            },
            {
                "id": 2,
                "metadata": {
                    "tags": ["tag3"],
                    "scores": {
                        "primary": 0.75,
                        "secondary": [0.6]
                    }
                },
                "status": "pending"
            }
        ]
    }

    validated = adapter.validate_output(valid_output)
    assert validated == valid_output

    # Test various error locations
    error_cases = [
        # Array index 1, nested dict, nested array, element 0
        {
            "results": [
                {
                    "id": 1,
                    "metadata": {"tags": ["tag1"], "scores": {"primary": 0.95, "secondary": [0.8]}},
                    "status": "complete"
                },
                {
                    "id": 2,
                    "metadata": {"tags": ["tag3"], "scores": {"primary": 0.75, "secondary": ["invalid"]}},
                    "status": "pending"
                }
            ]
        }
    ]

    for invalid_output in error_cases:
        with pytest.raises(ValidationError) as exc_info:
            adapter.validate_output(invalid_output)

        error = exc_info.value
        # Should report exact nested location
        assert ("results", 1, "metadata", "scores", "secondary", 0) in [tuple(e["loc"]) for e in error.errors]
```

### 8. Performance and Validation Tests

#### Test: Validation Performance
```python
def test_validation_performance():
    """Test validation performance meets SLA requirements."""
    import time

    sig = create_signature("text -> result: str, score: float, tags: list[str]")
    adapter = JSONAdapter(sig)

    # Test simple validation performance
    simple_output = {"result": "success", "score": 0.95, "tags": ["tag1", "tag2"]}

    times = []
    for _ in range(1000):
        start = time.perf_counter()
        adapter.validate_output(simple_output)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms

    times.sort()
    p50 = times[500]
    p95 = times[950]

    # From design doc: Field validation < 0.1ms (p50), < 0.5ms (p95)
    assert p50 < 0.1, f"p50 validation time {p50:.3f}ms exceeds 0.1ms SLA"
    assert p95 < 0.5, f"p95 validation time {p95:.3f}ms exceeds 0.5ms SLA"


def test_complex_validation_performance():
    """Test performance with complex nested structures."""
    import time

    # Complex nested signature
    class ComplexSig(Signature):
        data: dict = Output()

    schema = {
        "data": {
            "items": [
                {
                    "id": int,
                    "nested": {
                        "values": [float],
                        "metadata": {
                            "tags": [str],
                            "config": {
                                "settings": [
                                    {
                                        "key": str,
                                        "value": int
                                    }
                                ]
                            }
                        }
                    }
                }
            ]
        }
    }

    adapter = JSONAdapter(ComplexSig, schema=schema)

    # Large complex structure
    complex_output = {
        "data": {
            "items": [
                {
                    "id": i,
                    "nested": {
                        "values": [0.1 * j for j in range(10)],
                        "metadata": {
                            "tags": [f"tag{j}" for j in range(5)],
                            "config": {
                                "settings": [
                                    {"key": f"key{k}", "value": k}
                                    for k in range(3)
                                ]
                            }
                        }
                    }
                }
                for i in range(20)  # 20 items with deep nesting
            ]
        }
    }

    # Should still validate complex structures quickly
    start = time.perf_counter()
    adapter.validate_output(complex_output)
    elapsed = time.perf_counter() - start

    # Complex validation should be < 10ms
    assert elapsed < 0.01, f"Complex validation took {elapsed*1000:.3f}ms, should be < 10ms"


def test_validation_memory_usage():
    """Test validation doesn't leak memory or use excessive memory."""
    import gc
    import sys

    sig = create_signature("text -> result: str, items: list[dict]")
    adapter = JSONAdapter(sig)

    # Large output structure
    large_output = {
        "result": "success",
        "items": [
            {"id": i, "data": f"item_{i}", "values": list(range(100))}
            for i in range(1000)
        ]
    }

    # Measure memory before
    gc.collect()
    initial_memory = sys.getsizeof(gc.get_objects())

    # Validate many times
    for _ in range(100):
        adapter.validate_output(large_output)

    # Force garbage collection
    gc.collect()
    final_memory = sys.getsizeof(gc.get_objects())

    # Memory growth should be minimal
    memory_growth = final_memory - initial_memory
    assert memory_growth < 1_000_000, f"Memory grew by {memory_growth} bytes"  # < 1MB growth
```

### 9. Integration Tests

#### Test: End-to-End Validation Flow
```python
@pytest.mark.integration
async def test_e2e_validation_flow():
    """Test complete validation flow from LLM response to validated output."""
    # Create signature with real constraints
    class AnalysisSig(Signature):
        """Analyze text sentiment and extract entities."""

        text: str = Input(description="Text to analyze")

        sentiment: str = Output(
            pattern=r'^(positive|negative|neutral)$',
            description="Overall sentiment classification"
        )
        confidence: float = Output(
            ge=0.0, le=1.0,
            description="Confidence score between 0 and 1"
        )
        entities: list[str] = Output(
            min_items=0, max_items=10,
            description="Up to 10 extracted named entities"
        )
        keywords: Optional[list[str]] = Output(
            default=None,
            description="Optional relevant keywords"
        )

    # Test with various LLM response formats
    test_responses = [
        # Perfect JSON response
        '''
        {
            "sentiment": "positive",
            "confidence": 0.92,
            "entities": ["Apple", "iPhone", "technology"],
            "keywords": ["innovation", "design"]
        }
        ''',

        # JSON with extra fields (should filter in non-strict mode)
        '''
        {
            "sentiment": "negative",
            "confidence": 0.78,
            "entities": ["customer", "service"],
            "keywords": null,
            "reasoning": "Customer expressed frustration",
            "timestamp": "2023-12-25"
        }
        ''',

        # Needs type coercion
        '''
        {
            "sentiment": "neutral",
            "confidence": "0.65",
            "entities": "person, location, organization",
            "keywords": ["analysis", "text"]
        }
        ''',

        # Wrapped in text
        '''
        Based on my analysis, here is the result:

        ```json
        {
            "sentiment": "positive",
            "confidence": 0.88,
            "entities": ["Python", "programming"],
            "keywords": ["code", "development"]
        }
        ```

        This represents a positive sentiment about programming.
        '''
    ]

    adapter = JSONAdapter(AnalysisSig, coerce=True, strict=False)

    for i, response in enumerate(test_responses):
        # Parse and validate
        parsed = adapter.parse_response(response)
        validated = adapter.validate_output(parsed)

        # Check structure
        assert "sentiment" in validated
        assert "confidence" in validated
        assert "entities" in validated

        # Check types
        assert isinstance(validated["sentiment"], str)
        assert isinstance(validated["confidence"], float)
        assert isinstance(validated["entities"], list)

        # Check constraints
        assert validated["sentiment"] in ["positive", "negative", "neutral"]
        assert 0.0 <= validated["confidence"] <= 1.0
        assert len(validated["entities"]) <= 10


@pytest.mark.integration
def test_validation_with_real_providers():
    """Test validation with actual LLM provider responses."""
    import asyncio
    from logillm.providers import get_provider

    # Use test-safe models
    test_configs = [
        ("anthropic", "claude-sonnet-4-20250514"),
        ("openai", "gpt-5-mini"),
        ("google-gla", "gemini-2.5-flash")
    ]

    sig = create_signature("""
        text: str ->
        sentiment: str,
        confidence: float,
        reasoning: str
    """)

    async def test_provider(provider_name: str, model_name: str):
        provider = get_provider(provider_name)
        adapter = JSONAdapter(sig)

        # Make actual LLM call
        response = await provider.generate(
            model=model_name,
            messages=[{
                "role": "user",
                "content": "Analyze sentiment: 'I love this product! It works perfectly.'"
            }],
            **adapter.get_generation_params()
        )

        # Validate response
        try:
            parsed = adapter.parse_response(response.content)
            validated = adapter.validate_output(parsed)

            # Basic sanity checks
            assert validated["sentiment"] in ["positive", "negative", "neutral"]
            assert 0.0 <= validated["confidence"] <= 1.0
            assert len(validated["reasoning"]) > 10

            return True
        except Exception as e:
            pytest.fail(f"Validation failed for {provider_name}:{model_name}: {e}")

    # Test each provider
    for provider_name, model_name in test_configs:
        asyncio.run(test_provider(provider_name, model_name))
```

## Performance Requirements

### Validation Performance SLAs

From the design document, validation must meet these performance targets:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Field Validation** | < 0.1ms (p50), < 0.5ms (p95) | < 2ms | Per field validation |
| **Type Coercion** | < 0.2ms (p50), < 1ms (p95) | < 5ms | Type conversion |
| **Constraint Checking** | < 0.1ms (p50), < 0.3ms (p95) | < 1ms | Per constraint |
| **Nested Validation** | < 1ms (p50), < 5ms (p95) | < 20ms | Deep structures |
| **Error Generation** | < 0.5ms (p50), < 2ms (p95) | < 10ms | Detailed errors |

### Memory Usage Targets

- Validation state: < 1KB per signature
- Error context: < 500 bytes per error
- Temporary objects: < 10KB during validation
- Memory leaks: Zero growth over time

## Acceptance Criteria Validation

- [ ] Field-level validation with accurate path tracking
- [ ] Comprehensive type validation and intelligent coercion
- [ ] Full constraint validation (ranges, patterns, lengths)
- [ ] Required vs optional field handling
- [ ] Cross-field validation support
- [ ] Clear, actionable error messages with suggestions
- [ ] Performance meets SLA requirements
- [ ] Integration with LogiLLM exception system
- [ ] Support for deeply nested structures
- [ ] Memory-efficient validation process
- [ ] Real provider integration testing

## Test Data Requirements

### Sample Validation Cases
```python
VALIDATION_TEST_CASES = {
    "valid_simple": {
        "input": {"result": "success", "score": 0.95},
        "expected": "valid"
    },
    "missing_required": {
        "input": {"result": "success"},
        "expected": "error",
        "error_type": "missing_field",
        "error_field": "score"
    },
    "type_mismatch": {
        "input": {"result": "success", "score": "high"},
        "expected": "error",
        "error_type": "type_validation",
        "error_field": "score"
    },
    "constraint_violation": {
        "input": {"result": "success", "score": 1.5},
        "expected": "error",
        "error_type": "constraint_violation",
        "error_field": "score"
    },
    "nested_error": {
        "input": {
            "data": {
                "user": {"age": "not_a_number"}
            }
        },
        "expected": "error",
        "error_path": ["data", "user", "age"]
    }
}
```

## Dependencies

- Core: `pydantic` v2.x for validation engine
- Testing: `pytest`, `pytest-asyncio`, `pytest-mock`
- Performance: `time`, `memory_profiler` (optional)
- Integration: LogiLLM providers and adapters