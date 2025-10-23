# Test Specification: Phase 07, Task 002 - JSONAdapter (Prompting + Parsing)

## Overview
Comprehensive test specification for JSONAdapter, focusing on structured output prompting, robust JSON parsing with repair strategies, and streaming support.

## Test Categories

### 1. JSON Prompt Generation Tests

#### Test: Schema Inclusion in Prompts
```python
def test_json_schema_in_prompt():
    """Test JSON schema is properly included in system prompt."""
    sig = create_signature("text -> result: str, score: float")
    adapter = JSONAdapter(sig, include_schema_in_prompt=True)

    system_prompt = adapter.format_system_prompt()

    # Check schema is included
    assert "JSON Schema" in system_prompt
    assert '"properties"' in system_prompt
    assert '"result"' in system_prompt
    assert '"score"' in system_prompt
    assert '"type": "number"' in system_prompt
```

#### Test: Field Descriptions
```python
def test_field_descriptions_in_prompt():
    """Test field descriptions are included in prompts."""
    class TestSig(Signature):
        text: str = Input(description="Input text to process")
        sentiment: str = Output(description="Detected sentiment")
        confidence: float = Output(description="Confidence score 0-1")

    adapter = JSONAdapter(TestSig)
    system_prompt = adapter.format_system_prompt()

    assert "Detected sentiment" in system_prompt
    assert "Confidence score 0-1" in system_prompt
```

#### Test: JSON Output Instructions
```python
def test_json_output_instructions():
    """Test JSON-specific formatting instructions."""
    adapter = JSONAdapter(sig)
    system_prompt = adapter.format_system_prompt()

    required_instructions = [
        "valid, well-formed JSON",
        "double quotes",
        "no trailing commas",
        "Include all required fields",
        "Omit any explanatory text"
    ]

    for instruction in required_instructions:
        assert instruction in system_prompt
```

### 2. JSON Parsing Strategy Tests

#### Test: Direct JSON Parsing
```python
def test_direct_json_parsing():
    """Test parsing of valid JSON."""
    adapter = JSONAdapter(sig)

    valid_json = '{"result": "success", "score": 0.95}'
    parsed = adapter.parse_response(valid_json)

    assert parsed["result"] == "success"
    assert parsed["score"] == 0.95
```

#### Test: Code Block Extraction
```python
@pytest.mark.parametrize("wrapped_json", [
    '```json\n{"result": "value"}\n```',
    '```\n{"result": "value"}\n```',
    'Here is the JSON:\n```json\n{"result": "value"}\n```',
    'The output is:\n\n{"result": "value"}\n\nThat\'s the result.',
])
def test_json_extraction_from_text(wrapped_json):
    """Test extraction of JSON from various text formats."""
    adapter = JSONAdapter(sig)
    parsed = adapter.parse_response(wrapped_json)

    assert parsed["result"] == "value"
```

#### Test: Brace Extraction
```python
def test_brace_extraction():
    """Test finding JSON between braces."""
    adapter = JSONAdapter(sig)

    text_with_json = '''
    Let me analyze this:
    {"sentiment": "positive", "confidence": 0.8}
    That's my analysis.
    '''

    parsed = adapter.parse_response(text_with_json)
    assert parsed["sentiment"] == "positive"
    assert parsed["confidence"] == 0.8
```

### 3. JSON Repair Strategy Tests

#### Test: Missing Closing Braces
```python
@pytest.mark.parametrize("malformed,expected", [
    ('{"field": "value"', {"field": "value"}),
    ('{"a": "b", "c": "d"', {"a": "b", "c": "d"}),
    ('{"nested": {"inner": "value"', {"nested": {"inner": "value"}}),
])
def test_repair_missing_braces(malformed, expected):
    """Test repair of missing closing braces."""
    adapter = JSONAdapter(sig, repair=True)
    parsed = adapter.parse_response(malformed)

    for key, value in expected.items():
        assert parsed.get(key) == value
```

#### Test: Trailing Commas
```python
def test_repair_trailing_commas():
    """Test repair of trailing commas."""
    adapter = JSONAdapter(sig, repair=True)

    malformed = '{"a": 1, "b": 2,}'
    parsed = adapter.parse_response(malformed)

    assert parsed["a"] == 1
    assert parsed["b"] == 2
```

#### Test: Quote Issues
```python
@pytest.mark.parametrize("malformed,field,expected", [
    ("{'field': 'value'}", "field", "value"),  # Single quotes
    ('{field: "value"}', "field", "value"),  # Unquoted keys
    ('{"field": value}', "field", "value"),  # Unquoted string value
])
def test_repair_quote_issues(malformed, field, expected):
    """Test repair of quote-related issues."""
    adapter = JSONAdapter(sig, repair=True)
    parsed = adapter.parse_response(malformed)

    assert parsed.get(field) == expected
```

#### Test: Mixed Array/Object Issues
```python
def test_repair_mixed_structures():
    """Test repair of mixed array/object structures."""
    adapter = JSONAdapter(sig, repair=True)

    # Array instead of object
    malformed = '["positive", 0.95]'

    # Should map to expected fields
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = JSONAdapter(sig, repair=True)

    parsed = adapter.parse_response(malformed)
    assert "sentiment" in parsed or "confidence" in parsed
```

### 4. Type Coercion Tests

#### Test: String to Number Conversion
```python
@pytest.mark.parametrize("json_str,field,expected", [
    ('{"score": "0.95"}', "score", 0.95),
    ('{"count": "42"}', "count", 42),
    ('{"value": "3.14"}', "value", 3.14),
])
def test_string_to_number_coercion(json_str, field, expected):
    """Test coercion of string values to numbers."""
    sig = create_signature(f"text -> {field}: float")
    adapter = JSONAdapter(sig)

    parsed = adapter.parse_response(json_str)
    assert parsed[field] == expected
```

#### Test: List Type Coercion
```python
def test_list_type_coercion():
    """Test coercion to list types."""
    sig = create_signature("text -> items: list[str]")
    adapter = JSONAdapter(sig)

    # String that should be a list
    json_str = '{"items": "item1, item2, item3"}'
    parsed = adapter.parse_response(json_str)

    assert isinstance(parsed["items"], list)
    assert len(parsed["items"]) == 3
```

#### Test: Boolean Coercion
```python
@pytest.mark.parametrize("value,expected", [
    ('"true"', True),
    ('"false"', False),
    ('"yes"', True),
    ('"no"', False),
    ('"1"', True),
    ('"0"', False),
])
def test_boolean_coercion(value, expected):
    """Test coercion to boolean types."""
    sig = create_signature("text -> flag: bool")
    adapter = JSONAdapter(sig)

    json_str = f'{{"flag": {value}}}'
    parsed = adapter.parse_response(json_str)

    assert parsed["flag"] == expected
```

### 5. Field Extraction Tests

#### Test: Regex-Based Field Extraction
```python
def test_regex_field_extraction():
    """Test fallback to regex extraction."""
    adapter = JSONAdapter(sig)

    # Completely malformed but has field patterns
    text = '''
    The sentiment is "positive"
    The confidence is 0.95
    '''

    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = JSONAdapter(sig)

    parsed = adapter.parse_response(text)
    assert parsed.get("sentiment") == "positive"
    assert parsed.get("confidence") == 0.95
```

#### Test: Natural Language Extraction
```python
def test_natural_language_extraction():
    """Test extraction from natural language responses."""
    sig = create_signature("text -> answer: str, explanation: str")
    adapter = JSONAdapter(sig)

    response = '''
    Answer: The capital of France is Paris.
    Explanation: Paris has been the capital since medieval times.
    '''

    parsed = adapter.parse_response(response)
    assert "Paris" in parsed.get("answer", "")
    assert "medieval" in parsed.get("explanation", "")
```

### 6. Streaming JSON Tests

#### Test: Progressive JSON Parsing
```python
@pytest.mark.asyncio
async def test_streaming_json_parsing():
    """Test parsing JSON as it streams in."""
    adapter = JSONAdapter(sig)

    chunks = [
        '{"sent',
        'iment": "pos',
        'itive", "conf',
        'idence": 0.95}'
    ]

    partial_results = []
    buffer = ""

    for chunk in chunks:
        buffer += chunk
        try:
            partial = adapter.parse_response(buffer, partial=True)
            partial_results.append(partial)
        except:
            pass  # Not complete yet

    # Should eventually get complete result
    final = adapter.parse_response(buffer)
    assert final["sentiment"] == "positive"
```

#### Test: Early Validation in Streams
```python
@pytest.mark.asyncio
async def test_early_stream_validation():
    """Test early detection of format issues in streams."""
    adapter = JSONAdapter(sig, strict=True)

    # Invalid JSON from the start
    invalid_start = '<xml>'

    with pytest.raises(ParseError):
        adapter.parse_response(invalid_start, partial=True)
```

### 7. Nested Structure Tests

#### Test: Nested Objects
```python
def test_nested_object_parsing():
    """Test parsing of nested JSON objects."""
    sig = create_signature("text -> data: dict")
    adapter = JSONAdapter(sig)

    nested = '''{
        "data": {
            "user": {
                "name": "John",
                "age": 30
            },
            "scores": [95, 87, 92]
        }
    }'''

    parsed = adapter.parse_response(nested)
    assert parsed["data"]["user"]["name"] == "John"
    assert parsed["data"]["scores"][0] == 95
```

#### Test: Array of Objects
```python
def test_array_of_objects():
    """Test parsing arrays of objects."""
    sig = create_signature("text -> items: list[dict]")
    adapter = JSONAdapter(sig)

    json_str = '''{
        "items": [
            {"id": 1, "name": "Item 1"},
            {"id": 2, "name": "Item 2"}
        ]
    }'''

    parsed = adapter.parse_response(json_str)
    assert len(parsed["items"]) == 2
    assert parsed["items"][0]["id"] == 1
```

### 8. Error Recovery Tests

#### Test: Partial Field Recovery
```python
def test_partial_field_recovery():
    """Test recovery of some fields from malformed JSON."""
    adapter = JSONAdapter(sig, repair=True)

    # Partially corrupted JSON
    malformed = '{"field1": "value1", "field2": <ERROR>, "field3": "value3"}'

    parsed = adapter.parse_response(malformed)
    assert parsed.get("field1") == "value1"
    assert parsed.get("field3") == "value3"
    # field2 might be None or have a default
```

#### Test: Default Value Generation
```python
def test_default_value_generation():
    """Test generation of type-appropriate defaults."""
    sig = create_signature("""
        text ->
        str_field: str,
        int_field: int,
        float_field: float,
        bool_field: bool,
        list_field: list[str],
        dict_field: dict
    """)
    adapter = JSONAdapter(sig)

    # Empty response
    parsed = adapter.parse_response("{}")

    # Should have type-appropriate defaults
    assert isinstance(parsed.get("str_field"), (str, type(None)))
    assert isinstance(parsed.get("list_field"), (list, type(None)))
    assert isinstance(parsed.get("dict_field"), (dict, type(None)))
```

## Integration Tests

### Test: Real LLM Response Parsing
```python
@pytest.mark.integration
async def test_real_llm_response_parsing():
    """Test parsing real LLM responses."""
    adapter = JSONAdapter(sig)

    # Real responses from different models
    openai_response = '''
    I'll analyze the sentiment:

    ```json
    {
        "sentiment": "positive",
        "confidence": 0.92
    }
    ```
    '''

    anthropic_response = '''
    {
        "sentiment": "positive",
        "confidence": 0.92
    }
    '''

    for response in [openai_response, anthropic_response]:
        parsed = adapter.parse_response(response)
        assert parsed["sentiment"] == "positive"
        assert abs(parsed["confidence"] - 0.92) < 0.01
```

### Test: High Volume Parsing
```python
def test_high_volume_parsing():
    """Test parsing performance with many responses."""
    import time

    adapter = JSONAdapter(sig)
    responses = [
        f'{{"id": {i}, "value": "test{i}"}}'
        for i in range(1000)
    ]

    start = time.perf_counter()
    for response in responses:
        parsed = adapter.parse_response(response)
    elapsed = time.perf_counter() - start

    # Should parse 1000 responses in < 1 second
    assert elapsed < 1.0
```

## Robustness Tests

### Test: Fuzzing
```python
@pytest.mark.parametrize("fuzz_input", [
    '{"a": "b"',  # Missing }
    '{"a": "b"}}',  # Extra }
    '{"a": "b", "c":}',  # Missing value
    '{"a": "b", , "c": "d"}',  # Extra comma
    '{: "value"}',  # Missing key
    '{"key": }',  # Missing value
    '{"key": "value",}',  # Trailing comma
    "{'key': 'value'}",  # Single quotes
    '{key: "value"}',  # Unquoted key
])
def test_malformed_json_handling(fuzz_input):
    """Test handling of various malformed JSON inputs."""
    adapter = JSONAdapter(sig, repair=True)

    # Should not crash
    try:
        parsed = adapter.parse_response(fuzz_input)
        assert parsed is not None
    except ParseError:
        # Acceptable if it raises a clear error
        pass
```

### Test: Unicode Handling
```python
def test_unicode_json_parsing():
    """Test parsing JSON with unicode characters."""
    adapter = JSONAdapter(sig)

    unicode_json = '{"text": "Hello 世界 🌍", "emoji": "😊"}'
    parsed = adapter.parse_response(unicode_json)

    assert "世界" in parsed["text"]
    assert parsed["emoji"] == "😊"
```

## Performance Requirements

### Parsing Performance Targets
```python
def test_parsing_performance_sla():
    """Test parsing meets performance SLAs."""
    adapter = JSONAdapter(sig)

    # From design doc: JSON parsing < 2ms (p50), < 10ms (p95)
    import time
    times = []

    for _ in range(100):
        start = time.perf_counter()
        adapter.parse_response('{"result": "test"}')
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)  # Convert to ms

    times.sort()
    p50 = times[50]
    p95 = times[95]

    assert p50 < 2  # 50th percentile < 2ms
    assert p95 < 10  # 95th percentile < 10ms
```

## Acceptance Criteria Validation

- [ ] High success rate on malformed outputs via repair
- [ ] Type-safe returns with proper coercion
- [ ] Streaming-friendly JSON parsing
- [ ] Schema included in prompts when requested
- [ ] Field descriptions properly formatted
- [ ] Multiple parsing strategies with fallbacks
- [ ] Robust unicode handling
- [ ] Performance meets SLAs
- [ ] Partial field recovery from corrupted JSON
- [ ] Default value generation for missing fields

## Test Data Requirements

### Sample JSON Responses
```python
SAMPLE_JSON = {
    "valid": '{"sentiment": "positive", "confidence": 0.95}',
    "wrapped": '```json\n{"result": "value"}\n```',
    "explained": 'The result is: {"answer": 42}',
    "malformed_quotes": "{'result': 'value'}",
    "missing_brace": '{"result": "value"',
    "trailing_comma": '{"a": 1, "b": 2,}',
    "nested": '{"data": {"nested": {"value": 123}}}',
    "unicode": '{"text": "Hello 世界 🌍"}',
    "corrupted": '{"a": "b", "c": <ERROR>, "d": "e"}',
}
```

## Dependencies

- Core: `json`, `re` (stdlib only for core)
- Optional: `json_repair` (for enhanced repair)
- Testing: `pytest`, `pytest-asyncio`