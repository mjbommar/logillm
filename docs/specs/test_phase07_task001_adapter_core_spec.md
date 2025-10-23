# Test Specification: Phase 07, Task 001 - Adapter Foundations & Formats

## Overview
Comprehensive test specification for the core adapter system, including base adapter interface, adapter formats, factory pattern, and bidirectional conversion.

## Test Categories

### 1. BaseAdapter Interface Tests

#### Test: Abstract Interface Compliance
```python
def test_base_adapter_interface():
    """Verify BaseAdapter defines required abstract methods."""
    # Check abstract methods exist:
    # - format_system_prompt()
    # - format_user_prompt()
    # - format_demos()
    # - get_output_schema()
    # - parse_response()

    # Verify cannot instantiate BaseAdapter directly
    with pytest.raises(TypeError):
        BaseAdapter()
```

#### Test: Bidirectional Conversion
```python
def test_bidirectional_conversion():
    """Test adapter handles both input and output conversion."""
    adapter = JSONAdapter(signature)

    # INPUT SIDE: Format prompts
    system_prompt = adapter.format_system_prompt()
    assert "JSON" in system_prompt
    assert "structured output" in system_prompt

    user_prompt = adapter.format_user_prompt({"text": "input"})
    assert "text" in user_prompt

    # OUTPUT SIDE: Parse response
    response = '{"result": "output"}'
    parsed = adapter.parse_response(response)
    assert parsed["result"] == "output"
```

#### Test: Schema Generation
```python
def test_schema_generation():
    """Test adapters generate appropriate schemas."""
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = JSONAdapter(sig)

    schema = adapter.get_output_schema()
    assert isinstance(schema, type)  # Pydantic model
    assert hasattr(schema, "sentiment")
    assert hasattr(schema, "confidence")
```

### 2. Adapter Factory Tests

#### Test: Factory Registration
```python
def test_adapter_factory_registration():
    """Test factory maintains adapter registry."""
    assert "json" in AdapterFactory._registry
    assert "xml" in AdapterFactory._registry
    assert "chat" in AdapterFactory._registry
    assert "markdown" in AdapterFactory._registry
```

#### Test: Auto Format Detection
```python
@pytest.mark.parametrize("signature,expected_format", [
    ("text -> response: str", "chat"),  # Simple output
    ("text -> sentiment: str, confidence: float", "json"),  # Multiple fields
    ("text -> items: list[str]", "json"),  # Complex type
])
def test_auto_format_detection(signature, expected_format):
    """Test factory auto-detects appropriate format."""
    sig = create_signature(signature)
    adapter = AdapterFactory.create(sig, format="auto")
    assert adapter.format_name == expected_format
```

#### Test: Provider-Specific Configuration
```python
def test_provider_configuration():
    """Test factory configures adapters for provider capabilities."""
    from logillm.providers import ProviderProfile

    # Provider with native JSON support
    profile = ProviderProfile(
        supports_json_output=True,
        supports_native_json=True
    )

    adapter = AdapterFactory.create(
        signature,
        provider_profile=profile
    )
    assert adapter.output_mode == "native"
```

### 3. Prompt Assembly Tests

#### Test: System Prompt Components
```python
def test_system_prompt_assembly():
    """Test system prompt includes all required components."""
    adapter = JSONAdapter(sig)
    system = adapter.format_system_prompt()

    # Check components
    assert "Output Format Requirements" in system
    assert "Field Descriptions" in system
    assert "JSON Schema" in system or not adapter.include_schema_in_prompt
```

#### Test: User Prompt Formatting
```python
def test_user_prompt_formatting():
    """Test user prompts properly format inputs."""
    sig = create_signature("text: str, options: list[str] -> choice: str")
    adapter = JSONAdapter(sig)

    prompt = adapter.format_user_prompt({
        "text": "Choose the best option",
        "options": ["A", "B", "C"]
    })

    assert "text" in prompt
    assert "Choose the best option" in prompt
    assert all(opt in prompt for opt in ["A", "B", "C"])
```

#### Test: Few-Shot Examples
```python
def test_few_shot_formatting():
    """Test formatting of few-shot examples."""
    adapter = JSONAdapter(sig)

    examples = [
        {"input": {"text": "happy"}, "output": {"sentiment": "positive"}},
        {"input": {"text": "sad"}, "output": {"sentiment": "negative"}}
    ]

    demos = adapter.format_demos(examples, include_labels=True)
    assert "Example 1" in demos
    assert "Example 2" in demos
    assert "positive" in demos
    assert "negative" in demos
```

### 4. Output Mode Integration Tests

#### Test: Pydantic-AI Output Modes
```python
@pytest.mark.parametrize("mode", ["native", "tool", "prompted", "text"])
def test_pydantic_output_modes(mode):
    """Test integration with pydantic-ai output modes."""
    adapter = JSONAdapter(sig, output_mode=mode)

    pydantic_mode = adapter.get_pydantic_output_mode()
    assert pydantic_mode.name.lower() == mode

    # Create agent config
    config = adapter.create_agent_config()
    assert "result_type" in config
```

#### Test: Message Formatting for Chat Models
```python
def test_message_formatting():
    """Test formatting for chat-based models."""
    adapter = JSONAdapter(sig)

    messages = adapter.format_messages(
        inputs={"text": "test input"},
        examples=[{"input": {"text": "ex"}, "output": {"result": "res"}}]
    )

    # Check message structure
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"

    # Check examples as user/assistant pairs
    example_messages = [m for m in messages if m["role"] in ["user", "assistant"]]
    assert len(example_messages) >= 2  # At least one example pair
```

### 5. Format-Specific Tests

#### Test: JSON Adapter Specifics
```python
def test_json_adapter_features():
    """Test JSON-specific features."""
    adapter = JSONAdapter(
        sig,
        strict=True,
        repair=True,
        include_schema_in_prompt=True
    )

    # Test schema inclusion
    system = adapter.format_system_prompt()
    assert "JSON Schema" in system

    # Test repair capability
    malformed = '{"field": "value"'  # Missing closing brace
    with_repair = adapter.parse_response(malformed)
    assert with_repair is not None  # Should attempt repair
```

#### Test: XML Adapter Specifics
```python
def test_xml_adapter_features():
    """Test XML-specific features."""
    adapter = XMLAdapter(
        sig,
        root_element="response",
        include_dtd=True
    )

    # Test DTD inclusion
    system = adapter.format_system_prompt()
    assert "<!DOCTYPE" in system

    # Test root element
    assert adapter.root_element == "response"
```

#### Test: Chat Adapter Specifics
```python
def test_chat_adapter_features():
    """Test chat format adapter."""
    adapter = ChatAdapter(sig)

    # Test conversational formatting
    system = adapter.format_system_prompt()
    assert "conversational" in system.lower() or "natural" in system.lower()

    # Test text parsing
    response = "The sentiment is positive with 95% confidence"
    parsed = adapter.parse_response(response)
    assert "sentiment" in parsed
    assert "confidence" in parsed
```

## Integration Tests

### Test: Full Adapter Workflow
```python
@pytest.mark.integration
async def test_full_adapter_workflow():
    """Test complete adapter workflow with real signature."""
    from logillm.core.signatures import Signature

    class SentimentAnalysis(Signature):
        text: str = Input(description="Text to analyze")
        sentiment: str = Output(description="Sentiment")
        confidence: float = Output(description="Confidence score")

    # Create adapter
    adapter = AdapterFactory.create(SentimentAnalysis)

    # Format prompts
    system = adapter.format_system_prompt()
    user = adapter.format_user_prompt({"text": "I love this!"})

    # Simulate LLM response
    response = '{"sentiment": "positive", "confidence": 0.95}'

    # Parse response
    result = adapter.parse_response(response)
    assert result["sentiment"] == "positive"
    assert result["confidence"] == 0.95
```

### Test: Adapter with Module Integration
```python
@pytest.mark.integration
async def test_adapter_module_integration():
    """Test adapter integration with LogiLLM modules."""
    from logillm.core.modules import LogiLLMModule

    module = LogiLLMModule(
        signature="text -> summary: str",
        model="openai:gpt-5-mini"
    )

    # Module should automatically create appropriate adapter
    assert hasattr(module, "_adapter")
    assert isinstance(module._adapter, BaseAdapter)
```

## Performance Tests

### Test: Adapter Creation Performance
```python
def test_adapter_creation_performance():
    """Test adapter creation is fast."""
    import time

    start = time.perf_counter()
    for _ in range(100):
        adapter = JSONAdapter(sig)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.1  # 100 adapters in < 100ms
```

### Test: Schema Caching
```python
def test_schema_caching():
    """Test schema generation is cached."""
    adapter = JSONAdapter(sig)

    # First call
    schema1 = adapter.get_output_schema()

    # Second call should be cached
    schema2 = adapter.get_output_schema()

    assert schema1 is schema2  # Same object
```

## Error Handling Tests

### Test: Invalid Format
```python
def test_invalid_format():
    """Test handling of invalid adapter format."""
    with pytest.raises(ValueError, match="Unknown adapter format"):
        AdapterFactory.create(sig, format="invalid")
```

### Test: Missing Required Fields
```python
def test_missing_required_fields():
    """Test handling of missing required fields in response."""
    sig = create_signature("text -> required: str, optional: str = None")
    adapter = JSONAdapter(sig)

    response = '{"optional": "value"}'  # Missing required field

    with pytest.raises(ValidationError) as exc:
        adapter.parse_response(response)

    assert "required" in str(exc.value)
```

## Acceptance Criteria Validation

- [ ] Factory creates correct adapter based on format
- [ ] Prompt sections properly assembled (system/instructions/context/tools/examples)
- [ ] Bidirectional conversion works (input formatting + output parsing)
- [ ] Schema generation from signatures
- [ ] Output mode integration with pydantic-ai
- [ ] Message formatting for chat models
- [ ] Format auto-detection based on signature
- [ ] Provider-specific configuration
- [ ] All abstract methods implemented
- [ ] Proper error handling

## Test Data Requirements

### Signatures for Testing
```python
TEST_SIGNATURES = [
    "text -> response: str",  # Simple
    "text -> sentiment: str, confidence: float",  # Multiple outputs
    "text -> items: list[str]",  # List type
    "text -> data: dict[str, Any]",  # Dict type
    "text: str, context: str -> answer: str",  # Multiple inputs
    "image: Image -> caption: str",  # Multimodal
]
```

### Sample Responses for Testing
```python
SAMPLE_RESPONSES = {
    "valid_json": '{"sentiment": "positive", "confidence": 0.95}',
    "malformed_json": '{"sentiment": "positive", "confidence": 0.95',
    "with_explanation": 'Here is the JSON: {"result": "value"}',
    "nested_json": '{"data": {"nested": {"value": 123}}}',
}
```

## Dependencies

- Core: `logillm.core.signatures`
- Integration: `pydantic`, `pydantic_ai`
- Testing: `pytest`, `pytest-asyncio`