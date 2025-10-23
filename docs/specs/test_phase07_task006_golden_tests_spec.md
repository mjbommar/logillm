# Golden Tests Specification (Phase 07 - Task 006)

**Version**: 1.0.0
**Date**: 2025-09-26
**Status**: Draft

## Executive Summary

This specification defines comprehensive **Golden Tests** for LogiLLM v5's adapter system, focusing on baseline prompt generation, parser robustness testing, streaming validation, and cross-provider compatibility. Golden tests establish reference standards for adapter behavior and ensure consistent, reliable parsing across all supported formats and providers.

### Key Testing Areas

1. **Golden Prompt Baselines** - Reference prompts for each adapter format
2. **Parser Fuzz Testing** - Robustness with malformed inputs
3. **Streaming Test Cases** - Progressive parsing validation
4. **Cross-Adapter Compatibility** - Consistent behavior across formats
5. **Provider-Specific Validation** - Optimized for each LLM provider
6. **CI/CD Integration** - Automated regression detection

## 1. Golden Prompt Tests

### 1.1 Core Requirements

**FR-1.1: Baseline Generation**
- **Must** generate consistent, reproducible prompts for each adapter
- **Must** capture prompt variations across provider capabilities
- **Must** validate format-specific instructions and schemas
- **Must** test prompt determinism with identical inputs

**FR-1.2: Reference Standards**
- **Must** establish golden prompts for each signature type
- **Must** validate prompt structure and formatting
- **Must** test instruction clarity and completeness
- **Must** verify schema inclusion and accuracy

### 1.2 Golden Prompt Test Cases

#### JSON Adapter Golden Tests
```python
class TestJSONAdapterGoldenPrompts:
    """Golden prompt tests for JSON adapter."""

    def test_simple_classification_prompt(self):
        """Test golden prompt for simple classification."""
        # Reference signature
        sig = create_signature("text -> sentiment: str, confidence: float")
        adapter = JSONAdapter(sig, include_schema_in_prompt=True)

        # Generate golden prompt
        system_prompt = adapter.format_system_prompt()

        # Verify golden structure
        assert "structured JSON output" in system_prompt
        assert "Expected JSON Schema:" in system_prompt
        assert '"sentiment": {"type": "string"}' in system_prompt
        assert '"confidence": {"type": "number"}' in system_prompt
        assert "Field Descriptions:" in system_prompt

        # Save as golden reference
        save_golden_reference("json_classification_system", system_prompt)

    def test_complex_extraction_prompt(self):
        """Test golden prompt for complex data extraction."""
        sig = create_signature(
            "document -> title: str, entities: list[str], summary: str, metadata: dict"
        )
        adapter = JSONAdapter(sig, include_schema_in_prompt=True)

        system_prompt = adapter.format_system_prompt()
        user_prompt = adapter.format_user_prompt({
            "document": "AI research paper about neural networks..."
        })

        # Verify complex structure handling
        assert '"entities": {"type": "array"' in system_prompt
        assert '"metadata": {"type": "object"' in system_prompt
        assert "Input Data:" in user_prompt

        save_golden_reference("json_extraction_system", system_prompt)
        save_golden_reference("json_extraction_user", user_prompt)

    def test_with_examples_prompt(self):
        """Test golden prompt with few-shot examples."""
        sig = create_signature("text -> category: str")
        adapter = JSONAdapter(sig)

        examples = [
            {"input": {"text": "Great product!"}, "output": {"category": "positive"}},
            {"input": {"text": "Terrible service"}, "output": {"category": "negative"}}
        ]

        demo_text = adapter.format_demos(examples, include_labels=True)
        messages = adapter.format_messages(
            inputs={"text": "Good value"},
            examples=examples
        )

        # Verify example formatting
        assert "Examples:" in demo_text
        assert "Example 1:" in demo_text
        assert '"category": "positive"' in demo_text
        assert len(messages) == 5  # system + 2 examples + user

        save_golden_reference("json_with_examples", demo_text)
        save_golden_reference("json_chat_messages", messages)
```

#### XML Adapter Golden Tests
```python
class TestXMLAdapterGoldenPrompts:
    """Golden prompt tests for XML adapter."""

    def test_document_analysis_prompt(self):
        """Test golden XML prompt for document analysis."""
        sig = create_signature(
            "document -> title: str, sections: list[str], metadata: dict"
        )
        adapter = XMLAdapter(
            sig,
            root_element="analysis",
            include_dtd=True
        )

        system_prompt = adapter.format_system_prompt()

        # Verify XML-specific elements
        assert "structured XML output" in system_prompt
        assert "Root element must be <analysis>" in system_prompt
        assert "Document Type Definition:" in system_prompt
        assert "<!ELEMENT analysis" in system_prompt
        assert "Expected XML Structure:" in system_prompt
        assert "<sections>" in system_prompt
        assert "<item>" in system_prompt  # For list handling

        save_golden_reference("xml_analysis_system", system_prompt)

    def test_hierarchical_data_prompt(self):
        """Test XML prompt for hierarchical data structures."""
        sig = create_signature(
            "content -> structure: dict, references: list[dict]"
        )
        adapter = XMLAdapter(sig, namespace="urn:logillm:test")

        system_prompt = adapter.format_system_prompt()
        user_prompt = adapter.format_user_prompt({
            "content": "Research paper with citations..."
        })

        # Verify namespace and structure
        assert "urn:logillm:test" in system_prompt
        assert "<structure>" in system_prompt
        assert "<references>" in system_prompt

        save_golden_reference("xml_hierarchical_system", system_prompt)
        save_golden_reference("xml_hierarchical_user", user_prompt)
```

#### Chat Adapter Golden Tests
```python
class TestChatAdapterGoldenPrompts:
    """Golden prompt tests for conversational format."""

    def test_simple_qa_prompt(self):
        """Test golden prompt for Q&A format."""
        sig = create_signature("question -> answer: str, confidence: float")
        adapter = ChatAdapter(sig)

        system_prompt = adapter.format_system_prompt()
        user_prompt = adapter.format_user_prompt({
            "question": "What is machine learning?"
        })

        # Verify conversational tone
        assert "helpful assistant" in system_prompt.lower()
        assert "Question:" in user_prompt or "question:" in user_prompt

        save_golden_reference("chat_qa_system", system_prompt)
        save_golden_reference("chat_qa_user", user_prompt)

    def test_multi_turn_conversation(self):
        """Test chat adapter with conversation history."""
        sig = create_signature("message, context -> response: str")
        adapter = ChatAdapter(sig)

        # Test with conversation context
        messages = adapter.format_messages(
            inputs={
                "message": "Tell me more about that",
                "context": "Previous discussion about AI"
            }
        )

        # Verify context handling
        assert any("context" in str(msg).lower() for msg in messages)

        save_golden_reference("chat_context_messages", messages)
```

### 1.3 Provider-Specific Golden Tests

#### OpenAI-Optimized Prompts
```python
class TestOpenAIGoldenPrompts:
    """Golden prompts optimized for OpenAI models."""

    def test_gpt5_structured_output(self):
        """Test GPT-5 with native structured output."""
        sig = create_signature("text -> analysis: dict")
        adapter = JSONAdapter(sig, output_mode="native")

        # Test with GPT-5 model detection
        provider_mode = adapter.detect_provider_mode("openai:gpt-5-mini")
        assert provider_mode["supports_json_mode"] == True
        assert provider_mode["supports_response_format"] == True

        # Generate optimized prompt
        prompt = adapter.format_for_provider(
            sig,
            {"text": "Sample text"},
            provider_mode
        )

        assert "JSON format" in prompt
        save_golden_reference("openai_gpt5_structured", prompt)

    def test_function_calling_format(self):
        """Test function calling format for OpenAI."""
        sig = create_signature("query -> result: str, metadata: dict")
        adapter = JSONAdapter(sig, output_mode="tool")

        # Should generate tool-compatible format
        config = adapter.create_agent_config()
        assert "ToolOutput" in str(type(config.get("result_type", "")))

        save_golden_reference("openai_function_calling", config)
```

#### Anthropic-Optimized Prompts
```python
class TestAnthropicGoldenPrompts:
    """Golden prompts optimized for Anthropic models."""

    def test_claude_xml_preference(self):
        """Test XML format preference for Claude."""
        sig = create_signature("document -> summary: str, topics: list[str]")

        provider_mode = {"prefers_xml": True, "output_format": "xml"}
        adapter = XMLAdapter(sig)

        prompt = adapter.format_for_provider(
            sig,
            {"document": "Sample document"},
            provider_mode
        )

        assert "XML format" in prompt
        assert "proper tags" in prompt

        save_golden_reference("anthropic_xml_preferred", prompt)

    def test_claude_thinking_tags(self):
        """Test Claude-specific thinking tags."""
        sig = create_signature("problem -> solution: str, reasoning: str")
        adapter = XMLAdapter(sig, root_element="response")

        system_prompt = adapter.format_system_prompt()

        # Could include thinking patterns
        save_golden_reference("anthropic_thinking_format", system_prompt)
```

#### Google-Optimized Prompts
```python
class TestGoogleGoldenPrompts:
    """Golden prompts optimized for Google models."""

    def test_gemini_code_blocks(self):
        """Test Gemini preference for code blocks."""
        sig = create_signature("code -> analysis: str, suggestions: list[str]")

        provider_mode = {"supports_code_blocks": True, "output_format": "json"}
        adapter = JSONAdapter(sig)

        prompt = adapter.format_for_provider(
            sig,
            {"code": "def hello(): pass"},
            provider_mode
        )

        # May include code block formatting hints
        save_golden_reference("google_code_analysis", prompt)
```

## 2. Parser Fuzz Testing

### 2.1 Fuzz Testing Requirements

**FR-2.1: Malformed Input Handling**
- **Must** handle incomplete JSON/XML responses
- **Must** recover from syntax errors gracefully
- **Must** extract partial data when possible
- **Must** provide meaningful error messages

**FR-2.2: Robustness Scenarios**
- **Must** test truncated responses
- **Must** test corrupted format markers
- **Must** test mixed format responses
- **Must** test empty/null responses

### 2.2 JSON Parser Fuzz Tests

```python
class TestJSONParserFuzz:
    """Comprehensive JSON parser fuzz testing."""

    @pytest.mark.parametrize("malformed_json", [
        '{"sentiment": "positive"',  # Missing closing brace
        '{"sentiment": "positive",}',  # Trailing comma
        "{'sentiment': 'positive'}",  # Single quotes
        '{"sentiment": positive}',    # Unquoted value
        '{"sentiment": "pos\nitive"}', # Newline in string
        '{"sentiment": "positive", "confidence": }', # Missing value
        '// Comment\n{"sentiment": "positive"}',     # With comments
        '{"sentiment": "positive" "confidence": 0.9}', # Missing comma
        '{"": "positive"}',          # Empty key
        '{"sentiment": ""}',         # Empty value
        '{}',                        # Empty object
        '',                          # Empty string
        'null',                      # Null value
        '[]',                        # Array instead of object
        'Not JSON at all',           # Plain text
        '{"sentiment": "positive"}\nextra text',     # Trailing text
        '```json\n{"sentiment": "positive"}\n```',   # Markdown wrapped
        '<json>{"sentiment": "positive"}</json>',    # XML wrapped
    ])
    def test_malformed_json_recovery(self, malformed_json):
        """Test JSON parser recovery with malformed inputs."""
        sig = create_signature("text -> sentiment: str, confidence: float")
        adapter = JSONAdapter(sig, repair=True)

        # Should not crash and attempt recovery
        try:
            result = adapter.parse_response(malformed_json)

            # Verify recovery attempt
            assert isinstance(result, dict)

            # Log successful recovery
            if "sentiment" in result:
                log_fuzz_success(malformed_json, result)
            else:
                log_fuzz_partial(malformed_json, result)

        except Exception as e:
            # Log parsing failures for analysis
            log_fuzz_failure(malformed_json, str(e))

            # Some failures are acceptable for completely invalid input
            if malformed_json in ['', 'Not JSON at all']:
                pytest.skip("Expected failure for invalid input")
            else:
                # Unexpected failures should be investigated
                pytest.fail(f"Unexpected parser failure: {e}")

    def test_progressive_json_strategies(self):
        """Test progressive parsing strategies."""
        pipeline = JSONParsingPipeline(repair=True, strict=False)

        test_cases = [
            # Direct parse should work
            ('{"sentiment": "positive"}', "direct"),

            # Code block extraction
            ('```json\n{"sentiment": "positive"}\n```', "code_block"),

            # Brace extraction
            ('The answer is {"sentiment": "positive"} as shown.', "brace_extraction"),

            # Repair needed
            ('{"sentiment": "positive",}', "repair"),

            # Field extraction fallback
            ('sentiment: positive\nconfidence: 0.9', "field_extraction"),
        ]

        sig = create_signature("text -> sentiment: str, confidence: float")

        for input_text, expected_strategy in test_cases:
            result = pipeline.parse(input_text, sig)

            # Verify some result was extracted
            assert isinstance(result, dict)
            assert len(result) > 0

            # Log which strategy succeeded
            log_strategy_success(input_text, expected_strategy, result)

    def test_partial_json_streaming(self):
        """Test partial JSON parsing for streaming."""
        chunks = [
            '{"sent',
            'iment": "',
            'positive"',
            ', "confidence"',
            ': 0.9',
            '}'
        ]

        adapter = JSONAdapter(create_signature("text -> sentiment: str, confidence: float"))
        accumulated = ""
        partial_results = []

        for chunk in chunks:
            accumulated += chunk

            # Try parsing partial content
            if adapter._is_valid_partial_json(accumulated):
                try:
                    partial = json.loads(accumulated)
                    partial_results.append(partial)
                except json.JSONDecodeError:
                    pass

        # Should have successful final parse
        assert len(partial_results) > 0
        final_result = partial_results[-1]
        assert "sentiment" in final_result
        assert "confidence" in final_result
```

### 2.3 XML Parser Fuzz Tests

```python
class TestXMLParserFuzz:
    """XML parser robustness testing."""

    @pytest.mark.parametrize("malformed_xml", [
        '<response><title>Test</response>',           # Mismatched tags
        '<response><title>Test</title>',              # Unclosed root
        '<response><title>Test<title></response>',    # Unclosed inner tag
        '<response><title>Test & data</title></response>', # Unescaped ampersand
        '<response><title></title></response>',       # Empty content
        '<response/>',                                # Self-closing with no content
        '<?xml version="1.0"?><response><title>Test</title></response>', # XML declaration
        '<!DOCTYPE response><response><title>Test</title></response>',    # DOCTYPE
        '<response xmlns="test"><title>Test</title></response>',          # Namespace
        '<RESPONSE><TITLE>Test</TITLE></RESPONSE>',   # Different case
        '<response><title>Test</title><extra>data</extra></response>',   # Extra fields
        '<response>\n  <title>Test</title>\n</response>',               # Whitespace
        'Not XML at all',                             # Plain text
        '',                                           # Empty
        '<response><title>Test & more',               # Truncated
    ])
    def test_malformed_xml_recovery(self, malformed_xml):
        """Test XML parser recovery with malformed inputs."""
        sig = create_signature("input -> title: str, content: str")
        adapter = XMLAdapter(sig, root_element="response")

        try:
            result = adapter.parse_response(malformed_xml)

            assert isinstance(result, dict)

            # Log results
            if result:
                log_xml_fuzz_success(malformed_xml, result)
            else:
                log_xml_fuzz_empty(malformed_xml)

        except Exception as e:
            log_xml_fuzz_failure(malformed_xml, str(e))

            # Some failures expected for invalid input
            if malformed_xml in ['', 'Not XML at all']:
                pytest.skip("Expected failure for invalid input")

    def test_xml_repair_strategies(self):
        """Test XML repair and recovery strategies."""
        pipeline = XMLParsingPipeline(root_element="response")

        test_cases = [
            # Well-formed
            ('<response><title>Test</title></response>', "direct"),

            # Repair unclosed tags
            ('<response><title>Test</title>', "tag_repair"),

            # Extract from mixed content
            ('Here is the XML: <response><title>Test</title></response> end', "extraction"),

            # Namespace handling
            ('<ns:response xmlns:ns="test"><ns:title>Test</ns:title></ns:response>', "namespace"),
        ]

        sig = create_signature("input -> title: str")

        for xml_input, expected_strategy in test_cases:
            result = pipeline.parse(xml_input, sig)

            assert isinstance(result, dict)
            log_xml_strategy_success(xml_input, expected_strategy, result)
```

### 2.4 Cross-Format Confusion Tests

```python
class TestCrossFormatHandling:
    """Test handling of format confusion and mixed responses."""

    def test_json_in_xml_adapter(self):
        """Test JSON response when XML expected."""
        sig = create_signature("input -> data: str")
        xml_adapter = XMLAdapter(sig)

        json_response = '{"data": "test value"}'

        # Should gracefully handle format mismatch
        result = xml_adapter.parse_response(json_response)

        # May extract data or return empty dict
        assert isinstance(result, dict)

    def test_xml_in_json_adapter(self):
        """Test XML response when JSON expected."""
        sig = create_signature("input -> data: str")
        json_adapter = JSONAdapter(sig)

        xml_response = '<response><data>test value</data></response>'

        result = json_adapter.parse_response(xml_response)
        assert isinstance(result, dict)

    def test_mixed_format_detection(self):
        """Test automatic format detection."""
        responses = [
            ('{"data": "json"}', "json"),
            ('<response><data>xml</data></response>', "xml"),
            ('# Markdown\n- data: value', "markdown"),
            ('data: yaml value', "yaml"),
            ('Plain text response', "text"),
        ]

        for response, expected_format in responses:
            detected = detect_response_format(response)
            assert detected == expected_format or detected == "text"  # Fallback acceptable
```

## 3. Streaming Test Cases

### 3.1 Streaming Requirements

**FR-3.1: Progressive Parsing**
- **Must** handle chunk-by-chunk parsing
- **Must** provide incremental results when possible
- **Must** validate partial content
- **Must** handle stream interruptions gracefully

**FR-3.2: Real-Time Validation**
- **Must** detect format early in stream
- **Must** validate structure as it builds
- **Must** provide streaming metrics

### 3.2 JSON Streaming Tests

```python
class TestJSONStreaming:
    """JSON streaming and progressive parsing tests."""

    async def test_simple_json_streaming(self):
        """Test basic JSON streaming with complete object."""
        chunks = [
            '{"sent',
            'iment": "po',
            'sitive", "conf',
            'idence": 0.',
            '95}'
        ]

        adapter = JSONAdapter(create_signature("text -> sentiment: str, confidence: float"))

        async def mock_stream():
            for chunk in chunks:
                yield chunk

        partial_results = []
        async for partial in adapter.parse_streaming(mock_stream()):
            partial_results.append(partial)

        # Should eventually get complete result
        assert len(partial_results) > 0
        final_result = partial_results[-1]
        assert final_result["sentiment"] == "positive"
        assert final_result["confidence"] == 0.95

    async def test_complex_json_streaming(self):
        """Test streaming with nested objects and arrays."""
        chunks = [
            '{"analys',
            'is": {"sent',
            'iment": "positive"',
            '}, "keywords": ["good"',
            ', "excellent"',
            '], "score": 0.9',
            '5}'
        ]

        sig = create_signature(
            "text -> analysis: dict, keywords: list[str], score: float"
        )
        adapter = JSONAdapter(sig)

        async def mock_stream():
            for chunk in chunks:
                yield chunk

        results = []
        async for result in adapter.parse_streaming(mock_stream()):
            results.append(result)

        # Verify final result structure
        final = results[-1]
        assert "analysis" in final
        assert "sentiment" in final["analysis"]
        assert len(final["keywords"]) == 2
        assert final["score"] == 0.95

    async def test_streaming_with_interruption(self):
        """Test stream interruption handling."""
        chunks = [
            '{"sentiment": "po',
            'sitive", "conf',
            # Stream ends here unexpectedly
        ]

        adapter = JSONAdapter(create_signature("text -> sentiment: str, confidence: float"))

        async def interrupted_stream():
            for chunk in chunks:
                yield chunk
            # No more chunks - stream interrupted

        results = []
        async for result in adapter.parse_streaming(interrupted_stream()):
            results.append(result)

        # Should handle gracefully, may have partial data
        # At minimum, should not crash
        assert isinstance(results, list)

    async def test_streaming_validation_interval(self):
        """Test streaming with custom validation intervals."""
        chunks = ['{"a": 1', ', "b": 2', ', "c": 3}']

        adapter = JSONAdapter(create_signature("input -> a: int, b: int, c: int"))

        async def mock_stream():
            for chunk in chunks:
                yield chunk
                await asyncio.sleep(0.1)  # Simulate real streaming delay

        start_time = time.time()
        validation_times = []

        async for result in adapter.parse_streaming(
            mock_stream(),
            validation_interval=0.05
        ):
            validation_times.append(time.time() - start_time)

        # Should have multiple validation attempts
        assert len(validation_times) >= 2
```

### 3.3 XML Streaming Tests

```python
class TestXMLStreaming:
    """XML streaming tests (limited support due to well-formedness requirements)."""

    async def test_xml_streaming_simple(self):
        """Test XML streaming with simple structure."""
        chunks = [
            '<response>',
            '<title>Test Title</title>',
            '<content>Content here</content>',
            '</response>'
        ]

        adapter = XMLAdapter(
            create_signature("input -> title: str, content: str"),
            root_element="response"
        )

        async def mock_stream():
            for chunk in chunks:
                yield chunk

        # XML typically requires complete tags, so may not stream well
        # Test that it at least handles the complete result
        accumulated = "".join(chunks)
        result = adapter.parse_response(accumulated)

        assert result["title"] == "Test Title"
        assert result["content"] == "Content here"

    def test_xml_streaming_detection(self):
        """Test early XML format detection in streams."""
        initial_chunks = ['<resp', 'onse><tit', 'le>Test']

        # Should detect XML format early
        accumulated = "".join(initial_chunks)
        format_detected = detect_response_format(accumulated)

        assert format_detected == "xml"
```

### 3.4 Streaming Metrics Tests

```python
class TestStreamingMetrics:
    """Test streaming performance and metrics collection."""

    async def test_streaming_latency_metrics(self):
        """Test streaming latency measurement."""
        chunks = ['{"result": "', 'streaming test', '"}']

        adapter = JSONAdapter(create_signature("input -> result: str"))

        async def timed_stream():
            for i, chunk in enumerate(chunks):
                yield chunk
                if i == 0:  # First chunk delay
                    await asyncio.sleep(0.1)

        metrics = StreamingMetrics()

        async for result in adapter.parse_streaming(timed_stream()):
            metrics.record_chunk(result)

        # Verify metrics collected
        assert metrics.first_chunk_latency > 0
        assert metrics.total_chunks == len(chunks)
        assert metrics.parse_attempts >= 1

    async def test_streaming_throughput(self):
        """Test streaming throughput measurement."""
        # Generate larger chunks to test throughput
        large_data = {"items": [f"item_{i}" for i in range(100)]}
        json_str = json.dumps(large_data)

        # Split into chunks
        chunk_size = 50
        chunks = [json_str[i:i+chunk_size] for i in range(0, len(json_str), chunk_size)]

        adapter = JSONAdapter(create_signature("input -> items: list[str]"))

        async def throughput_stream():
            for chunk in chunks:
                yield chunk
                await asyncio.sleep(0.01)  # Small delay

        start_time = time.time()
        chunk_count = 0

        async for result in adapter.parse_streaming(throughput_stream()):
            chunk_count += 1

        duration = time.time() - start_time
        throughput = chunk_count / duration

        # Should process reasonable number of chunks per second
        assert throughput > 10  # At least 10 chunks/second
```

## 4. Cross-Adapter Compatibility Tests

### 4.1 Compatibility Requirements

**FR-4.1: Consistent Behavior**
- **Must** produce equivalent results across adapters when possible
- **Must** handle signature variations consistently
- **Must** maintain field type mappings
- **Must** preserve semantic meaning

### 4.2 Format Conversion Tests

```python
class TestCrossAdapterCompatibility:
    """Test compatibility and consistency across adapter formats."""

    def test_equivalent_outputs(self):
        """Test that different adapters produce equivalent structured data."""
        sig = create_signature("text -> sentiment: str, confidence: float")

        # Same input, different adapters
        text_input = "This product is amazing!"

        # Simulate equivalent responses in different formats
        json_response = '{"sentiment": "positive", "confidence": 0.95}'
        xml_response = '<response><sentiment>positive</sentiment><confidence>0.95</confidence></response>'

        json_adapter = JSONAdapter(sig)
        xml_adapter = XMLAdapter(sig, root_element="response")

        json_result = json_adapter.parse_response(json_response)
        xml_result = xml_adapter.parse_response(xml_response)

        # Should produce equivalent data
        assert json_result["sentiment"] == xml_result["sentiment"]
        assert abs(json_result["confidence"] - float(xml_result["confidence"])) < 0.001

    def test_type_coercion_consistency(self):
        """Test consistent type coercion across adapters."""
        sig = create_signature("input -> count: int, score: float, active: bool")

        # Different format representations of same data
        test_cases = [
            # JSON format
            ('{"count": "42", "score": "0.75", "active": "true"}', JSONAdapter),
            # XML format
            ('<response><count>42</count><score>0.75</score><active>true</active></response>', XMLAdapter),
            # Text format
            ('count: 42\nscore: 0.75\nactive: true', ChatAdapter),
        ]

        expected = {"count": 42, "score": 0.75, "active": True}

        for response, adapter_class in test_cases:
            if adapter_class == XMLAdapter:
                adapter = adapter_class(sig, root_element="response")
            else:
                adapter = adapter_class(sig)

            result = adapter.parse_response(response)

            # All should coerce to same types
            assert result["count"] == expected["count"]
            assert abs(result["score"] - expected["score"]) < 0.001
            assert result["active"] == expected["active"]

    def test_complex_type_handling(self):
        """Test complex type handling across adapters."""
        sig = create_signature(
            "input -> items: list[str], metadata: dict, tags: list[dict]"
        )

        # JSON representation
        json_data = {
            "items": ["item1", "item2"],
            "metadata": {"source": "test", "version": 1},
            "tags": [{"name": "tag1", "value": "val1"}]
        }

        json_adapter = JSONAdapter(sig)
        json_result = json_adapter.parse_response(json.dumps(json_data))

        # XML representation
        xml_response = '''
        <response>
            <items>
                <item>item1</item>
                <item>item2</item>
            </items>
            <metadata>
                <source>test</source>
                <version>1</version>
            </metadata>
            <tags>
                <item>
                    <name>tag1</name>
                    <value>val1</value>
                </item>
            </tags>
        </response>
        '''

        xml_adapter = XMLAdapter(sig, root_element="response")
        xml_result = xml_adapter.parse_response(xml_response)

        # Should handle complex structures equivalently
        assert json_result["items"] == xml_result["items"]
        assert json_result["metadata"]["source"] == xml_result["metadata"]["source"]

    def test_error_handling_consistency(self):
        """Test consistent error handling across adapters."""
        sig = create_signature("input -> required_field: str")

        adapters = [
            JSONAdapter(sig),
            XMLAdapter(sig, root_element="response"),
            ChatAdapter(sig)
        ]

        # Test with completely invalid inputs
        invalid_inputs = ["", "invalid data", None]

        for adapter in adapters:
            for invalid_input in invalid_inputs:
                try:
                    result = adapter.parse_response(invalid_input)
                    # Should either succeed with partial data or fail gracefully
                    assert isinstance(result, dict)
                except Exception as e:
                    # Exceptions should be meaningful
                    assert len(str(e)) > 0
```

### 4.3 Adapter Chain Tests

```python
class TestAdapterChaining:
    """Test adapter chaining and fallback behavior."""

    def test_json_to_xml_fallback(self):
        """Test fallback from JSON to XML adapter."""
        sig = create_signature("input -> data: str")

        chain = AdapterChain([
            JSONAdapter(sig, strict=True),
            XMLAdapter(sig, root_element="response")
        ])

        # XML response should trigger fallback
        xml_response = '<response><data>test value</data></response>'

        result = chain.parse_response(xml_response)
        assert result["data"] == "test value"

        # Verify fallback was used
        assert chain.last_successful_adapter == 1  # Second adapter (XML)

    def test_progressive_fallback_chain(self):
        """Test progressive fallback through multiple adapters."""
        sig = create_signature("input -> content: str")

        chain = AdapterChain([
            JSONAdapter(sig, strict=True),    # Strict JSON first
            JSONAdapter(sig, repair=True),    # Lenient JSON second
            XMLAdapter(sig),                  # XML third
            ChatAdapter(sig)                  # Text fallback last
        ])

        # Malformed JSON should eventually succeed
        malformed_response = '{"content": "test" // comment}'

        result = chain.parse_response(malformed_response)
        assert "content" in result

        # Should have used repair JSON adapter (index 1)
        assert chain.last_successful_adapter >= 1
```

## 5. Provider-Specific Test Suites

### 5.1 Provider Testing Requirements

**FR-5.1: Provider Optimization**
- **Must** test provider-specific format preferences
- **Must** validate provider capabilities detection
- **Must** ensure optimal adapter selection per provider

### 5.2 OpenAI Provider Tests

```python
class TestOpenAIProviderSuite:
    """Comprehensive OpenAI provider testing."""

    @pytest.mark.integration
    async def test_gpt5_structured_output(self):
        """Test GPT-5 native structured output."""
        sig = create_signature("query -> answer: str, confidence: float")

        # Configure for GPT-5 with structured output
        agent = SignatureAdapter().to_agent(
            sig,
            model="openai:gpt-5-mini",
            temperature=0.7,
            max_tokens=150
        )

        # Should use max_completion_tokens for structured output
        assert "max_completion_tokens" in str(agent)

        # Test actual inference
        result = await agent.arun("What is 2+2?")

        assert "answer" in result
        assert isinstance(result["confidence"], (int, float))

    @pytest.mark.integration
    async def test_gpt4_function_calling(self):
        """Test GPT-4 with function calling mode."""
        sig = create_signature("task -> steps: list[str], estimated_time: int")

        agent = SignatureAdapter().to_agent(
            sig,
            model="openai:gpt-4-turbo",
            output_mode="tool"
        )

        result = await agent.arun("Plan a simple breakfast")

        assert "steps" in result
        assert isinstance(result["steps"], list)
        assert len(result["steps"]) > 0
        assert isinstance(result["estimated_time"], int)

    def test_openai_json_mode_detection(self):
        """Test OpenAI JSON mode capability detection."""
        adapter = JSONAdapter(create_signature("input -> output: str"))

        capabilities = adapter.detect_provider_mode("openai:gpt-4")

        assert capabilities["supports_json_mode"] == True
        assert capabilities["supports_response_format"] == True
        assert capabilities["supports_structured_output"] == True
```

### 5.3 Anthropic Provider Tests

```python
class TestAnthropicProviderSuite:
    """Comprehensive Anthropic provider testing."""

    @pytest.mark.integration
    async def test_claude_xml_format(self):
        """Test Claude with XML format preference."""
        sig = create_signature("document -> summary: str, key_points: list[str]")

        # Claude should prefer XML format
        adapter = XMLAdapter(sig, root_element="analysis")
        provider_mode = adapter.detect_provider_mode("anthropic:claude-sonnet-4-20250514")

        assert provider_mode.get("prefers_xml") == True
        assert provider_mode.get("output_format") == "xml"

        agent = SignatureAdapter().to_agent(
            sig,
            model="anthropic:claude-sonnet-4-20250514",
            temperature=0.3
        )

        result = await agent.arun("Analyze this document: AI is transforming healthcare...")

        assert "summary" in result
        assert "key_points" in result
        assert isinstance(result["key_points"], list)

    @pytest.mark.integration
    async def test_claude_reasoning_format(self):
        """Test Claude with reasoning/thinking format."""
        sig = create_signature(
            "problem -> solution: str, reasoning: str, confidence: float"
        )

        agent = SignatureAdapter().to_agent(
            sig,
            model="anthropic:claude-3-7-sonnet-20250219",
            instructions="Think step by step and show your reasoning."
        )

        result = await agent.arun("How can we reduce energy consumption in data centers?")

        assert "solution" in result
        assert "reasoning" in result
        assert len(result["reasoning"]) > 50  # Should have detailed reasoning
        assert 0.0 <= result["confidence"] <= 1.0
```

### 5.4 Google Provider Tests

```python
class TestGoogleProviderSuite:
    """Comprehensive Google provider testing."""

    @pytest.mark.integration
    async def test_gemini_multimodal(self):
        """Test Gemini with multimodal inputs."""
        from logillm.core.types import Image

        sig = create_signature("image, question -> description: str, objects: list[str]")

        agent = SignatureAdapter().to_agent(
            sig,
            model="google-gla:gemini-2.5-flash",
            temperature=0.5
        )

        # Mock image input
        image = Image.from_path("test_image.jpg")  # Would be actual image

        result = await agent.arun(
            image=image,
            question="What do you see in this image?"
        )

        assert "description" in result
        assert "objects" in result
        assert isinstance(result["objects"], list)

    @pytest.mark.integration
    async def test_gemini_code_analysis(self):
        """Test Gemini code analysis capabilities."""
        sig = create_signature(
            "code -> bugs: list[str], suggestions: list[str], complexity: str"
        )

        agent = SignatureAdapter().to_agent(
            sig,
            model="google-gla:gemini-2.0-flash",
            temperature=0.2
        )

        code_sample = """
        def factorial(n):
            if n = 1:  # Bug: should be ==
                return 1
            return n * factorial(n-1)
        """

        result = await agent.arun(code=code_sample)

        assert "bugs" in result
        assert len(result["bugs"]) > 0
        assert "suggestions" in result
        assert result["complexity"] in ["low", "medium", "high"]
```

## 6. Performance Benchmarks

### 6.1 Performance Requirements

**FR-6.1: Parsing Performance**
- **Must** parse typical responses within SLA targets
- **Must** handle large responses efficiently
- **Must** maintain performance under load

### 6.2 Benchmark Test Suite

```python
class TestPerformanceBenchmarks:
    """Performance benchmark tests for golden standards."""

    def test_json_parsing_performance(self):
        """Benchmark JSON parsing performance."""
        sig = create_signature("input -> result: dict")
        adapter = JSONAdapter(sig)

        # Generate test data of various sizes
        test_sizes = [100, 1000, 10000, 100000]  # Character counts

        for size in test_sizes:
            # Generate JSON of specified size
            data = {"result": {"data": "x" * (size - 50)}}
            json_str = json.dumps(data)

            # Benchmark parsing
            start_time = time.perf_counter()
            result = adapter.parse_response(json_str)
            duration = time.perf_counter() - start_time

            # Performance requirements
            if size <= 1000:
                assert duration < 0.002  # 2ms for small
            elif size <= 10000:
                assert duration < 0.010  # 10ms for medium
            else:
                assert duration < 0.050  # 50ms for large

            log_performance_metric("json_parse", size, duration)

    def test_xml_parsing_performance(self):
        """Benchmark XML parsing performance."""
        sig = create_signature("input -> items: list[str]")
        adapter = XMLAdapter(sig, root_element="response")

        # Generate XML with varying numbers of elements
        element_counts = [10, 100, 1000, 5000]

        for count in element_counts:
            # Generate XML with many elements
            items = [f"<item>Item {i}</item>" for i in range(count)]
            xml_str = f"<response><items>{''.join(items)}</items></response>"

            start_time = time.perf_counter()
            result = adapter.parse_response(xml_str)
            duration = time.perf_counter() - start_time

            # XML parsing targets
            if count <= 100:
                assert duration < 0.005  # 5ms for small
            elif count <= 1000:
                assert duration < 0.020  # 20ms for medium
            else:
                assert duration < 0.100  # 100ms for large

            log_performance_metric("xml_parse", count, duration)

    async def test_streaming_performance(self):
        """Benchmark streaming parsing performance."""
        sig = create_signature("input -> data: list[dict]")
        adapter = JSONAdapter(sig)

        # Generate large JSON in chunks
        chunk_count = 1000
        chunks = ['{"data": ['] + [f'{{"item": {i}}},' for i in range(chunk_count)] + ['{}]}'

        async def performance_stream():
            for chunk in chunks:
                yield chunk

        start_time = time.perf_counter()
        results = []

        async for result in adapter.parse_streaming(performance_stream()):
            results.append(result)

        duration = time.perf_counter() - start_time
        throughput = len(chunks) / duration

        # Should process at least 1000 chunks/second
        assert throughput > 1000
        log_performance_metric("streaming_throughput", len(chunks), throughput)

    def test_memory_usage(self):
        """Test memory usage during parsing."""
        import psutil
        import os

        process = psutil.Process(os.getpid())

        sig = create_signature("input -> large_data: dict")
        adapter = JSONAdapter(sig)

        # Measure baseline memory
        baseline_memory = process.memory_info().rss

        # Parse large response
        large_data = {"large_data": {"items": [f"item_{i}" for i in range(10000)]}}
        json_str = json.dumps(large_data)

        result = adapter.parse_response(json_str)

        # Measure peak memory
        peak_memory = process.memory_info().rss
        memory_increase = peak_memory - baseline_memory

        # Memory increase should be reasonable (less than 10MB for this test)
        assert memory_increase < 10 * 1024 * 1024  # 10MB

        log_performance_metric("memory_usage", len(json_str), memory_increase)
```

## 7. Test Data Generation Strategies

### 7.1 Data Generation Requirements

**FR-7.1: Comprehensive Coverage**
- **Must** generate test data for all signature patterns
- **Must** cover edge cases and boundary conditions
- **Must** include real-world representative data
- **Must** generate both valid and invalid test cases

### 7.2 Golden Data Generation

```python
class TestDataGenerator:
    """Generate comprehensive test data for golden tests."""

    def generate_signature_variations(self) -> list[Type[Signature]]:
        """Generate diverse signature variations for testing."""
        signatures = []

        # Simple signatures
        signatures.append(create_signature("text -> sentiment: str"))
        signatures.append(create_signature("question -> answer: str, confidence: float"))

        # Complex signatures
        signatures.append(create_signature(
            "document -> title: str, entities: list[str], summary: str, metadata: dict"
        ))

        # Multimodal signatures
        signatures.append(create_signature(
            "image, question -> description: str, objects: list[str], scene: str"
        ))

        # Optional fields
        signatures.append(create_signature(
            "input -> required: str, optional: str = None, score: float = 0.0"
        ))

        # Constrained fields
        signatures.append(create_signature(
            "data -> count: int >= 0, percentage: float >= 0.0, percentage: float <= 1.0"
        ))

        return signatures

    def generate_response_variations(self, format_type: str) -> list[str]:
        """Generate diverse response variations for testing."""
        if format_type == "json":
            return self._generate_json_variations()
        elif format_type == "xml":
            return self._generate_xml_variations()
        elif format_type == "chat":
            return self._generate_chat_variations()
        else:
            return []

    def _generate_json_variations(self) -> list[str]:
        """Generate JSON response variations."""
        return [
            # Perfect JSON
            '{"sentiment": "positive", "confidence": 0.95}',

            # With extra whitespace
            '{\n  "sentiment": "positive",\n  "confidence": 0.95\n}',

            # In code blocks
            '```json\n{"sentiment": "positive", "confidence": 0.95}\n```',

            # With explanatory text
            'The analysis shows: {"sentiment": "positive", "confidence": 0.95}',

            # Nested structure
            '{"analysis": {"sentiment": "positive", "details": {"confidence": 0.95}}}',

            # Array format
            '[{"sentiment": "positive"}, {"confidence": 0.95}]',

            # Mixed types
            '{"sentiment": "positive", "confidence": 0.95, "keywords": ["good", "excellent"]}',
        ]

    def _generate_xml_variations(self) -> list[str]:
        """Generate XML response variations."""
        return [
            # Basic XML
            '<response><sentiment>positive</sentiment><confidence>0.95</confidence></response>',

            # With XML declaration
            '<?xml version="1.0"?><response><sentiment>positive</sentiment></response>',

            # With namespace
            '<response xmlns="test"><sentiment>positive</sentiment></response>',

            # Nested elements
            '<response><analysis><sentiment>positive</sentiment></analysis></response>',

            # With attributes
            '<response><sentiment type="emotion">positive</sentiment></response>',

            # CDATA sections
            '<response><sentiment><![CDATA[positive]]></sentiment></response>',

            # Mixed content
            '<response>The sentiment is <sentiment>positive</sentiment> with high confidence.</response>',
        ]

    def _generate_chat_variations(self) -> list[str]:
        """Generate chat response variations."""
        return [
            # Direct answer
            'The sentiment is positive with 95% confidence.',

            # Structured text
            'Sentiment: positive\nConfidence: 0.95',

            # Bullet points
            '• Sentiment: positive\n• Confidence: 95%',

            # Numbered list
            '1. Sentiment: positive\n2. Confidence: 0.95',

            # Paragraph format
            'Based on the analysis, the sentiment appears to be positive. I am quite confident in this assessment, with a confidence level of 0.95.',

            # Mixed formatting
            'The **sentiment** is *positive* (confidence: `0.95`)',
        ]

    def generate_malformed_responses(self, format_type: str) -> list[str]:
        """Generate malformed responses for fuzz testing."""
        if format_type == "json":
            return [
                '{"sentiment": "positive"',  # Missing closing brace
                '{"sentiment": "positive",}',  # Trailing comma
                "{'sentiment': 'positive'}",  # Single quotes
                '{"sentiment": positive}',    # Unquoted value
                '{"sentiment": "positive", "confidence": }',  # Missing value
                '{"sentiment": "positive" "confidence": 0.9}',  # Missing comma
                '{}',  # Empty object
                '',    # Empty string
                'Not JSON at all',  # Plain text
            ]
        elif format_type == "xml":
            return [
                '<response><sentiment>positive</response>',  # Mismatched tags
                '<response><sentiment>positive</sentiment>',  # Unclosed root
                '<response><sentiment></sentiment></response>',  # Empty content
                '<response/>',  # Self-closing
                'Not XML at all',  # Plain text
                '',  # Empty string
            ]
        else:
            return ["", "   ", "\n\n\n"]  # Empty variations

    def save_golden_dataset(self, dataset_name: str, data: dict):
        """Save generated dataset as golden reference."""
        golden_dir = Path("tests/golden_data")
        golden_dir.mkdir(exist_ok=True)

        with open(golden_dir / f"{dataset_name}.json", "w") as f:
            json.dump(data, f, indent=2)
```

### 7.3 Real-World Data Integration

```python
class RealWorldDataGenerator:
    """Generate test data based on real-world patterns."""

    def collect_llm_response_patterns(self) -> dict[str, list[str]]:
        """Collect patterns from actual LLM responses."""
        # This would collect from actual usage logs
        patterns = {
            "openai_json": [],
            "anthropic_xml": [],
            "google_mixed": [],
        }

        # Load from response logs or generate representative samples
        return patterns

    def generate_domain_specific_data(self, domain: str) -> list[dict]:
        """Generate domain-specific test data."""
        if domain == "sentiment_analysis":
            return [
                {"text": "I love this product!", "expected": {"sentiment": "positive", "confidence": 0.9}},
                {"text": "This is terrible.", "expected": {"sentiment": "negative", "confidence": 0.8}},
                {"text": "It's okay, I guess.", "expected": {"sentiment": "neutral", "confidence": 0.6}},
            ]
        elif domain == "document_analysis":
            return [
                {
                    "document": "Research paper on AI ethics...",
                    "expected": {
                        "title": "AI Ethics Research",
                        "topics": ["ethics", "artificial intelligence", "research"],
                        "summary": "A comprehensive study on AI ethics..."
                    }
                }
            ]
        else:
            return []
```

## 8. CI/CD Integration Requirements

### 8.1 Integration Requirements

**FR-8.1: Automated Testing**
- **Must** run golden tests on every commit
- **Must** detect prompt generation regressions
- **Must** validate parsing robustness continuously
- **Must** benchmark performance changes

**FR-8.2: Regression Detection**
- **Must** compare against golden baselines
- **Must** alert on unexpected changes
- **Must** Track performance metrics over time

### 8.2 CI/CD Pipeline Configuration

```yaml
# .github/workflows/golden_tests.yml
name: Golden Tests

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  golden_tests:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.10, 3.11, 3.12, 3.13]
        test-suite: [
          "golden_prompts",
          "parser_fuzz",
          "streaming",
          "compatibility",
          "performance"
        ]

    steps:
    - uses: actions/checkout@v4

    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v4
      with:
        python-version: ${{ matrix.python-version }}

    - name: Install dependencies
      run: |
        uv sync
        uvx pip install pytest-benchmark pytest-xdist

    - name: Run Golden Tests - ${{ matrix.test-suite }}
      run: |
        uvx pytest tests/golden/${{ matrix.test-suite }}/ \
          --benchmark-json=benchmark_${{ matrix.test-suite }}.json \
          -x -v --tb=short
      env:
        OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        GOOGLE_API_KEY: ${{ secrets.GOOGLE_API_KEY }}

    - name: Upload benchmark results
      uses: actions/upload-artifact@v3
      with:
        name: benchmark-results-${{ matrix.python-version }}-${{ matrix.test-suite }}
        path: benchmark_${{ matrix.test-suite }}.json

    - name: Compare against baselines
      run: |
        python scripts/compare_golden_baselines.py \
          --current benchmark_${{ matrix.test-suite }}.json \
          --baseline tests/golden/baselines/${{ matrix.test-suite }}_baseline.json \
          --threshold 0.05
```

### 8.3 Baseline Management

```python
class GoldenBaselineManager:
    """Manage golden test baselines and regression detection."""

    def __init__(self, baseline_dir: Path = Path("tests/golden/baselines")):
        self.baseline_dir = baseline_dir
        self.baseline_dir.mkdir(exist_ok=True)

    def save_baseline(self, test_name: str, results: dict):
        """Save test results as new baseline."""
        baseline_file = self.baseline_dir / f"{test_name}_baseline.json"

        baseline_data = {
            "version": "1.0",
            "timestamp": time.time(),
            "test_name": test_name,
            "results": results,
            "metadata": {
                "python_version": sys.version_info[:2],
                "platform": platform.platform(),
                "commit_hash": self._get_git_commit(),
            }
        }

        with open(baseline_file, "w") as f:
            json.dump(baseline_data, f, indent=2)

    def compare_results(
        self,
        test_name: str,
        current_results: dict,
        threshold: float = 0.05
    ) -> dict:
        """Compare current results against baseline."""
        baseline_file = self.baseline_dir / f"{test_name}_baseline.json"

        if not baseline_file.exists():
            return {"status": "no_baseline", "message": "No baseline found"}

        with open(baseline_file) as f:
            baseline_data = json.load(f)

        baseline_results = baseline_data["results"]
        comparison = self._compare_dicts(baseline_results, current_results, threshold)

        return {
            "status": "pass" if comparison["passed"] else "fail",
            "differences": comparison["differences"],
            "threshold": threshold,
            "baseline_version": baseline_data["version"],
            "baseline_timestamp": baseline_data["timestamp"]
        }

    def _compare_dicts(self, baseline: dict, current: dict, threshold: float) -> dict:
        """Deep compare dictionaries with threshold tolerance."""
        differences = []
        passed = True

        def compare_values(path: str, base_val: Any, curr_val: Any):
            nonlocal passed

            if isinstance(base_val, (int, float)) and isinstance(curr_val, (int, float)):
                if abs(base_val - curr_val) > threshold * abs(base_val):
                    differences.append({
                        "path": path,
                        "baseline": base_val,
                        "current": curr_val,
                        "change": curr_val - base_val,
                        "change_percent": (curr_val - base_val) / base_val * 100 if base_val != 0 else float('inf')
                    })
                    passed = False
            elif base_val != curr_val:
                differences.append({
                    "path": path,
                    "baseline": base_val,
                    "current": curr_val
                })
                passed = False

        def recurse_compare(base_dict: dict, curr_dict: dict, path: str = ""):
            for key in set(base_dict.keys()) | set(curr_dict.keys()):
                current_path = f"{path}.{key}" if path else key

                if key not in base_dict:
                    differences.append({"path": current_path, "type": "added", "value": curr_dict[key]})
                elif key not in curr_dict:
                    differences.append({"path": current_path, "type": "removed", "value": base_dict[key]})
                else:
                    base_val = base_dict[key]
                    curr_val = curr_dict[key]

                    if isinstance(base_val, dict) and isinstance(curr_val, dict):
                        recurse_compare(base_val, curr_val, current_path)
                    else:
                        compare_values(current_path, base_val, curr_val)

        recurse_compare(baseline, current)

        return {
            "passed": passed,
            "differences": differences
        }

    def _get_git_commit(self) -> str:
        """Get current git commit hash."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        except:
            return "unknown"
```

### 8.4 Performance Tracking

```python
class PerformanceTracker:
    """Track performance metrics over time."""

    def __init__(self, metrics_file: Path = Path("tests/golden/performance_history.jsonl")):
        self.metrics_file = metrics_file

    def record_performance(self, test_name: str, metrics: dict):
        """Record performance metrics with timestamp."""
        record = {
            "timestamp": time.time(),
            "test_name": test_name,
            "commit_hash": self._get_git_commit(),
            "metrics": metrics
        }

        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def analyze_performance_trends(self, test_name: str, window_days: int = 30) -> dict:
        """Analyze performance trends over time."""
        cutoff_time = time.time() - (window_days * 24 * 60 * 60)

        records = []
        if self.metrics_file.exists():
            with open(self.metrics_file) as f:
                for line in f:
                    record = json.loads(line)
                    if record["test_name"] == test_name and record["timestamp"] > cutoff_time:
                        records.append(record)

        if len(records) < 2:
            return {"status": "insufficient_data"}

        # Calculate trends
        metrics_keys = records[0]["metrics"].keys()
        trends = {}

        for key in metrics_keys:
            values = [r["metrics"][key] for r in records]
            if all(isinstance(v, (int, float)) for v in values):
                trends[key] = {
                    "current": values[-1],
                    "average": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "trend": "improving" if values[-1] < values[0] else "degrading"
                }

        return {
            "status": "success",
            "period_days": window_days,
            "record_count": len(records),
            "trends": trends
        }
```

## 9. Testing Infrastructure

### 9.1 Test Organization

```
tests/
├── golden/
│   ├── baselines/           # Golden reference files
│   │   ├── json_prompts_baseline.json
│   │   ├── xml_prompts_baseline.json
│   │   ├── parser_fuzz_baseline.json
│   │   └── performance_baseline.json
│   ├── data/               # Test datasets
│   │   ├── signatures/     # Signature variations
│   │   ├── responses/      # Response samples
│   │   └── malformed/      # Malformed inputs
│   ├── prompts/            # Golden prompt tests
│   │   ├── test_json_adapter_prompts.py
│   │   ├── test_xml_adapter_prompts.py
│   │   └── test_provider_optimized_prompts.py
│   ├── parsing/            # Parser robustness tests
│   │   ├── test_json_fuzz.py
│   │   ├── test_xml_fuzz.py
│   │   └── test_cross_format.py
│   ├── streaming/          # Streaming tests
│   │   ├── test_json_streaming.py
│   │   ├── test_xml_streaming.py
│   │   └── test_streaming_metrics.py
│   ├── compatibility/      # Cross-adapter tests
│   │   ├── test_adapter_equivalence.py
│   │   └── test_adapter_chains.py
│   ├── providers/          # Provider-specific tests
│   │   ├── test_openai_suite.py
│   │   ├── test_anthropic_suite.py
│   │   └── test_google_suite.py
│   └── performance/        # Performance benchmarks
│       ├── test_parsing_benchmarks.py
│       └── test_memory_usage.py
├── utils/
│   ├── golden_helpers.py   # Golden test utilities
│   ├── data_generators.py  # Test data generation
│   └── baseline_manager.py # Baseline management
└── conftest.py            # Shared fixtures
```

### 9.2 Shared Test Utilities

```python
# tests/utils/golden_helpers.py
def save_golden_reference(name: str, content: Any, category: str = "general"):
    """Save content as golden reference."""
    golden_dir = Path(f"tests/golden/baselines/{category}")
    golden_dir.mkdir(parents=True, exist_ok=True)

    with open(golden_dir / f"{name}.json", "w") as f:
        json.dump({
            "content": content,
            "timestamp": time.time(),
            "version": "1.0"
        }, f, indent=2)

def load_golden_reference(name: str, category: str = "general") -> Any:
    """Load golden reference content."""
    golden_file = Path(f"tests/golden/baselines/{category}/{name}.json")

    if not golden_file.exists():
        pytest.skip(f"Golden reference {name} not found")

    with open(golden_file) as f:
        data = json.load(f)
        return data["content"]

def assert_golden_match(actual: Any, reference_name: str, category: str = "general"):
    """Assert actual content matches golden reference."""
    expected = load_golden_reference(reference_name, category)
    assert actual == expected, f"Content does not match golden reference {reference_name}"

def log_fuzz_result(input_data: str, result: dict, success: bool):
    """Log fuzz testing results for analysis."""
    log_data = {
        "timestamp": time.time(),
        "input": input_data,
        "result": result,
        "success": success,
        "input_length": len(input_data)
    }

    with open("tests/golden/fuzz_results.jsonl", "a") as f:
        f.write(json.dumps(log_data) + "\n")
```

### 9.3 Test Fixtures

```python
# tests/conftest.py
@pytest.fixture
def test_signatures():
    """Provide common test signatures."""
    return {
        "simple": create_signature("text -> sentiment: str"),
        "classification": create_signature("text -> category: str, confidence: float"),
        "extraction": create_signature("document -> title: str, entities: list[str]"),
        "complex": create_signature("input -> analysis: dict, metadata: dict"),
    }

@pytest.fixture
def adapters(test_signatures):
    """Provide configured adapters for testing."""
    return {
        "json": JSONAdapter(test_signatures["classification"]),
        "xml": XMLAdapter(test_signatures["extraction"], root_element="response"),
        "chat": ChatAdapter(test_signatures["simple"]),
    }

@pytest.fixture
def mock_responses():
    """Provide mock LLM responses for testing."""
    return {
        "json_valid": '{"sentiment": "positive", "confidence": 0.95}',
        "json_malformed": '{"sentiment": "positive"',
        "xml_valid": '<response><sentiment>positive</sentiment></response>',
        "xml_malformed": '<response><sentiment>positive</response>',
        "text_plain": "The sentiment is positive with high confidence.",
    }

@pytest.fixture(scope="session")
def performance_tracker():
    """Provide performance tracking for test session."""
    tracker = PerformanceTracker()
    yield tracker
    # Could upload results at end of session

@pytest.fixture
def golden_manager():
    """Provide golden baseline manager."""
    return GoldenBaselineManager()
```

## 10. Success Metrics and KPIs

### 10.1 Test Coverage Metrics

- **Golden Prompt Coverage**: 100% of adapter formats have golden baselines
- **Fuzz Test Coverage**: 95% of malformed input patterns handled gracefully
- **Provider Coverage**: All supported providers have optimized test suites
- **Performance Coverage**: All critical parsing paths benchmarked

### 10.2 Quality Metrics

- **Parse Success Rate**: >95% for well-formed inputs across all adapters
- **Recovery Rate**: >80% for malformed inputs with partial data extraction
- **Consistency Rate**: >99% equivalent results across adapter formats
- **Regression Detection**: 100% of significant changes caught by CI

### 10.3 Performance Metrics

- **JSON Parsing**: <2ms p50, <10ms p95 for typical responses
- **XML Parsing**: <5ms p50, <20ms p95 for typical responses
- **Streaming Latency**: <100ms first chunk, >1000 chunks/sec throughput
- **Memory Usage**: <10MB peak increase during parsing

## 11. Risk Mitigation

### 11.1 Test Reliability Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Flaky golden tests | CI instability | Deterministic test data, retry logic |
| Performance variations | False alerts | Statistical analysis, confidence intervals |
| Provider API changes | Test failures | Graceful degradation, API versioning |
| Large test datasets | Slow CI | Parallel execution, test sharding |

### 11.2 Maintenance Considerations

- **Regular Baseline Updates**: Monthly review of golden baselines
- **Provider Compatibility**: Continuous monitoring of provider changes
- **Performance Drift**: Automated alerts for performance degradation
- **Test Data Freshness**: Quarterly update of test datasets

## 12. Implementation Timeline

### Phase 1: Core Golden Tests (Week 1-2)
- Implement golden prompt tests for JSON/XML adapters
- Set up basic fuzz testing framework
- Create initial CI/CD integration

### Phase 2: Advanced Testing (Week 3-4)
- Add streaming test cases
- Implement cross-adapter compatibility tests
- Create provider-specific test suites

### Phase 3: Performance & Integration (Week 5-6)
- Add comprehensive performance benchmarks
- Implement baseline management system
- Complete CI/CD pipeline integration

### Phase 4: Documentation & Validation (Week 7-8)
- Generate comprehensive test documentation
- Validate with real-world scenarios
- Performance tuning and optimization

This comprehensive golden test specification ensures LogiLLM v5's adapter system maintains high quality, reliability, and performance across all supported formats and providers. The testing strategy provides both immediate validation and long-term regression protection through automated golden baselines and continuous monitoring.