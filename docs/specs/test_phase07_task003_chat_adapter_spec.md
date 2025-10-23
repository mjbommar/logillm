# Test Specification: Phase 07, Task 003 - ChatAdapter (Conversational + NLP Parsing)

## Overview
Comprehensive test specification for ChatAdapter, focusing on conversational prompt formatting, natural language response parsing with NLP strategies, field extraction patterns, and multi-turn conversation handling.

## Test Categories

### 1. Conversational Prompt Generation Tests

#### Test: Natural Language System Prompts
```python
def test_conversational_system_prompt():
    """Test chat adapter generates natural conversational prompts."""
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = ChatAdapter(sig)

    system_prompt = adapter.format_system_prompt()

    # Check conversational style
    assert any(word in system_prompt.lower() for word in [
        "analyze", "tell me", "respond", "answer", "explain"
    ])

    # Should not contain JSON/XML format instructions
    assert "JSON" not in system_prompt
    assert "XML" not in system_prompt
    assert "```" not in system_prompt
```

#### Test: Field-Aware Prompting
```python
def test_field_aware_prompting():
    """Test prompts guide towards required fields."""
    class DetailedAnalysis(Signature):
        text: str = Input(description="Text to analyze")
        sentiment: str = Output(description="Overall sentiment (positive/negative/neutral)")
        confidence: float = Output(description="Confidence score between 0 and 1", ge=0, le=1)
        keywords: list[str] = Output(description="Key words that influenced the decision")

    adapter = ChatAdapter(DetailedAnalysis)
    system_prompt = adapter.format_system_prompt()

    # Should mention all output fields naturally
    assert "sentiment" in system_prompt.lower()
    assert "confidence" in system_prompt.lower()
    assert "keywords" in system_prompt.lower()

    # Should include field guidance
    assert "positive" in system_prompt or "negative" in system_prompt
    assert "0" in system_prompt and "1" in system_prompt  # Confidence range
```

#### Test: Conversational Few-Shot Examples
```python
def test_conversational_few_shot():
    """Test few-shot examples formatted as natural conversation."""
    adapter = ChatAdapter(sig)

    examples = [
        {
            "input": {"text": "I love this product!"},
            "output": {"sentiment": "positive", "confidence": 0.9}
        },
        {
            "input": {"text": "This is terrible quality"},
            "output": {"sentiment": "negative", "confidence": 0.85}
        }
    ]

    demos = adapter.format_demos(examples, include_labels=True)

    # Should be conversational style
    assert "User:" in demos or "Human:" in demos
    assert "Assistant:" in demos or "AI:" in demos

    # Should contain example content
    assert "love this product" in demos
    assert "positive" in demos
    assert "0.9" in demos or "90%" in demos
```

#### Test: Input Context Integration
```python
def test_input_context_integration():
    """Test user prompts integrate context naturally."""
    sig = create_signature("text: str, context: str -> analysis: str")
    adapter = ChatAdapter(sig)

    user_prompt = adapter.format_user_prompt({
        "text": "Great job everyone!",
        "context": "Team meeting feedback"
    })

    # Should integrate both inputs naturally
    assert "Great job everyone" in user_prompt
    assert "Team meeting" in user_prompt or "meeting" in user_prompt

    # Should not look like a form
    assert "text:" not in user_prompt.lower()
    assert "context:" not in user_prompt.lower()
```

### 2. Natural Language Response Parsing Tests

#### Test: Conversational Response Parsing
```python
@pytest.mark.parametrize("response,expected_sentiment,expected_confidence", [
    ("This text is clearly positive with high confidence", "positive", 0.9),
    ("I'd say this is negative, about 70% sure", "negative", 0.7),
    ("The sentiment appears to be neutral. I'm moderately confident.", "neutral", 0.6),
    ("Definitely positive! Very confident in this assessment.", "positive", 0.95),
])
def test_conversational_response_parsing(response, expected_sentiment, expected_confidence):
    """Test parsing of natural conversational responses."""
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = ChatAdapter(sig)

    parsed = adapter.parse_response(response)

    assert parsed["sentiment"] == expected_sentiment
    assert abs(parsed["confidence"] - expected_confidence) < 0.2  # Allow reasonable range
```

#### Test: Verbose Response Handling
```python
def test_verbose_response_handling():
    """Test handling of verbose, explanatory responses."""
    adapter = ChatAdapter(sig)

    verbose_response = """
    Looking at this text, I can see several indicators of sentiment.
    The word "amazing" is strongly positive, and "love" reinforces this.
    There are no negative qualifiers present.

    Based on this analysis:
    - The sentiment is clearly positive
    - My confidence level is quite high, around 92%

    The key indicators were the emotionally charged positive words.
    """

    parsed = adapter.parse_response(verbose_response)
    assert parsed["sentiment"] == "positive"
    assert parsed["confidence"] > 0.9
```

#### Test: Mixed Format Response Handling
```python
def test_mixed_format_response():
    """Test responses that mix conversational and structured elements."""
    sig = create_signature("text -> category: str, tags: list[str]")
    adapter = ChatAdapter(sig)

    mixed_response = """
    This appears to be a technical discussion.

    Category: Technology
    Relevant tags would be: programming, software, development, coding

    The technical vocabulary and context make this classification clear.
    """

    parsed = adapter.parse_response(mixed_response)
    assert parsed["category"].lower() == "technology"
    assert len(parsed["tags"]) >= 3
    assert any("programming" in tag.lower() for tag in parsed["tags"])
```

### 3. Field Extraction Strategy Tests

#### Test: Label-Based Extraction
```python
@pytest.mark.parametrize("response,field,expected", [
    ("Sentiment: positive", "sentiment", "positive"),
    ("The sentiment is negative", "sentiment", "negative"),
    ("Category: Technology", "category", "Technology"),
    ("Score: 0.85", "score", 0.85),
    ("Confidence level: 95%", "confidence", 0.95),
])
def test_label_based_extraction(response, field, expected):
    """Test extraction using field labels and patterns."""
    sig = create_signature(f"text -> {field}: {type(expected).__name__}")
    adapter = ChatAdapter(sig)

    parsed = adapter.parse_response(response)
    assert parsed[field] == expected
```

#### Test: Pattern-Based Extraction
```python
def test_pattern_based_extraction():
    """Test extraction using common linguistic patterns."""
    adapter = ChatAdapter(sig)

    patterns = [
        "The sentiment appears to be positive with 90% confidence",
        "I would classify this as positive (confidence: 0.9)",
        "This is positive - confidence level around 90%",
        "Positive sentiment detected. Certainty: high (90%)",
    ]

    for response in patterns:
        parsed = adapter.parse_response(response)
        assert parsed["sentiment"] == "positive"
        assert parsed["confidence"] >= 0.85
```

#### Test: NLP-Enhanced Extraction
```python
def test_nlp_enhanced_extraction():
    """Test extraction using NLP understanding."""
    sig = create_signature("text -> emotion: str, intensity: str")
    adapter = ChatAdapter(sig)

    # No direct labels, requires understanding
    response = """
    This text conveys a strong sense of joy and excitement.
    The emotional intensity is quite high - very pronounced feelings.
    """

    parsed = adapter.parse_response(response)
    assert parsed["emotion"] in ["joy", "happiness", "excitement"]
    assert parsed["intensity"] in ["high", "strong", "pronounced"]
```

#### Test: Contextual Value Extraction
```python
def test_contextual_value_extraction():
    """Test extraction based on context clues."""
    sig = create_signature("text -> priority: str, urgency: str")
    adapter = ChatAdapter(sig)

    response = """
    This request needs immediate attention and should be handled
    before other tasks. It's critical for the project timeline.
    """

    parsed = adapter.parse_response(response)
    assert parsed["priority"] in ["high", "critical", "important"]
    assert parsed["urgency"] in ["immediate", "urgent", "high"]
```

### 4. Type Coercion from Natural Language Tests

#### Test: Percentage to Float Conversion
```python
@pytest.mark.parametrize("text,expected", [
    ("95% confident", 0.95),
    ("about 80 percent sure", 0.8),
    ("roughly 75%", 0.75),
    ("nearly 100%", 1.0),
    ("around fifty percent", 0.5),
])
def test_percentage_conversion(text, expected):
    """Test conversion of percentages to float values."""
    sig = create_signature("text -> confidence: float")
    adapter = ChatAdapter(sig)

    parsed = adapter.parse_response(f"I am {text} about this.")
    assert abs(parsed["confidence"] - expected) < 0.1
```

#### Test: Qualitative to Quantitative Conversion
```python
@pytest.mark.parametrize("qualifier,expected_range", [
    ("very high", (0.8, 1.0)),
    ("high", (0.7, 0.9)),
    ("moderate", (0.4, 0.7)),
    ("low", (0.1, 0.4)),
    ("very low", (0.0, 0.2)),
])
def test_qualitative_conversion(qualifier, expected_range):
    """Test conversion of qualitative descriptors to numeric ranges."""
    sig = create_signature("text -> confidence: float")
    adapter = ChatAdapter(sig)

    response = f"My confidence is {qualifier}"
    parsed = adapter.parse_response(response)

    assert expected_range[0] <= parsed["confidence"] <= expected_range[1]
```

#### Test: List Extraction from Text
```python
def test_list_extraction_from_text():
    """Test extraction of lists from natural language."""
    sig = create_signature("text -> topics: list[str]")
    adapter = ChatAdapter(sig)

    response = """
    The main topics covered include machine learning, data science,
    and artificial intelligence. We also touched on programming and statistics.
    """

    parsed = adapter.parse_response(response)
    topics = [t.lower() for t in parsed["topics"]]

    assert any("machine learning" in topic for topic in topics)
    assert any("data science" in topic for topic in topics)
    assert any("artificial intelligence" in topic for topic in topics)
```

#### Test: Boolean Interpretation
```python
@pytest.mark.parametrize("response,expected", [
    ("Yes, this is correct", True),
    ("No, that's not right", False),
    ("This is accurate", True),
    ("This is incorrect", False),
    ("I agree with this assessment", True),
    ("I disagree", False),
])
def test_boolean_interpretation(response, expected):
    """Test interpretation of boolean values from text."""
    sig = create_signature("text -> is_correct: bool")
    adapter = ChatAdapter(sig)

    parsed = adapter.parse_response(response)
    assert parsed["is_correct"] == expected
```

### 5. Ambiguous Response Handling Tests

#### Test: Multiple Valid Interpretations
```python
def test_ambiguous_response_handling():
    """Test handling of responses with multiple valid interpretations."""
    sig = create_signature("text -> sentiment: str")
    adapter = ChatAdapter(sig)

    ambiguous = "This could be seen as either positive or negative"
    parsed = adapter.parse_response(ambiguous)

    # Should pick one valid interpretation
    assert parsed["sentiment"] in ["positive", "negative", "neutral", "mixed"]
```

#### Test: Confidence in Ambiguous Cases
```python
def test_confidence_in_ambiguity():
    """Test confidence scores reflect ambiguity."""
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = ChatAdapter(sig)

    clear_response = "This is definitely positive"
    ambiguous_response = "This might be positive, but it's hard to tell"

    clear_parsed = adapter.parse_response(clear_response)
    ambiguous_parsed = adapter.parse_response(ambiguous_response)

    # Ambiguous case should have lower confidence
    assert ambiguous_parsed["confidence"] < clear_parsed["confidence"]
```

#### Test: Partial Information Handling
```python
def test_partial_information_handling():
    """Test handling when response only provides some fields."""
    sig = create_signature("text -> sentiment: str, confidence: float, explanation: str")
    adapter = ChatAdapter(sig)

    partial_response = "The sentiment is clearly positive"
    parsed = adapter.parse_response(partial_response)

    assert parsed["sentiment"] == "positive"
    # Should provide reasonable defaults or extract what it can
    assert "confidence" in parsed  # May be inferred or default
```

### 6. Multi-Turn Conversation Handling Tests

#### Test: Context Accumulation
```python
def test_conversation_context_accumulation():
    """Test maintaining context across conversation turns."""
    adapter = ChatAdapter(sig)

    # First turn
    context1 = adapter.build_conversation_context([
        {"role": "user", "content": "Analyze this: 'I love it!'"},
        {"role": "assistant", "content": "This is positive with high confidence"}
    ])

    # Second turn with context
    user_prompt = adapter.format_user_prompt(
        {"text": "What about this one: 'It's okay'"},
        conversation_context=context1
    )

    # Should reference previous analysis style
    assert "similar" in user_prompt.lower() or "compare" in user_prompt.lower()
```

#### Test: Conversation History Formatting
```python
def test_conversation_history_formatting():
    """Test proper formatting of conversation history."""
    adapter = ChatAdapter(sig)

    history = [
        {"role": "user", "content": "Analyze: 'Great work!'"},
        {"role": "assistant", "content": "Positive sentiment, high confidence"},
        {"role": "user", "content": "What about: 'Not bad'"}
    ]

    messages = adapter.format_conversation_messages(history)

    assert len(messages) >= 3
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
```

#### Test: Turn-Based State Management
```python
def test_turn_based_state_management():
    """Test state management across conversation turns."""
    adapter = ChatAdapter(sig)

    # Track conversation state
    state = adapter.initialize_conversation_state()

    # Process multiple turns
    turns = [
        "Analyze this positive text",
        "Now this negative one",
        "Compare them both"
    ]

    for i, turn in enumerate(turns):
        state = adapter.update_conversation_state(state, turn, turn_number=i)

    assert state["turn_count"] == len(turns)
    assert "history" in state
```

### 7. Integration with Chat Models Tests

#### Test: OpenAI Chat Format
```python
@pytest.mark.integration
async def test_openai_chat_integration():
    """Test integration with OpenAI chat models."""
    adapter = ChatAdapter(sig)

    messages = adapter.create_openai_messages(
        inputs={"text": "I'm happy today!"},
        examples=[{
            "input": {"text": "Great day"},
            "output": {"sentiment": "positive", "confidence": 0.9}
        }]
    )

    # Check OpenAI message format
    assert isinstance(messages, list)
    assert all("role" in msg and "content" in msg for msg in messages)
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
```

#### Test: Anthropic Chat Format
```python
@pytest.mark.integration
async def test_anthropic_chat_integration():
    """Test integration with Anthropic chat models."""
    adapter = ChatAdapter(sig)

    # Anthropic format (system separate from messages)
    system_prompt = adapter.format_system_prompt()
    messages = adapter.create_anthropic_messages({"text": "Test input"})

    assert isinstance(system_prompt, str)
    assert isinstance(messages, list)
    assert messages[0]["role"] == "user"
```

#### Test: Real Model Response Parsing
```python
@pytest.mark.integration
async def test_real_model_responses():
    """Test parsing responses from real chat models."""
    adapter = ChatAdapter(sig)

    # Typical responses from different models
    responses = [
        # OpenAI style
        "Based on the text, I would say the sentiment is positive with a confidence of about 85%.",

        # Anthropic style
        "Looking at this text, the sentiment appears to be positive. I'm quite confident in this assessment - around 90%.",

        # Google style
        "Sentiment: Positive\nConfidence: High (0.87)"
    ]

    for response in responses:
        parsed = adapter.parse_response(response)
        assert "sentiment" in parsed
        assert "confidence" in parsed
        assert parsed["sentiment"] in ["positive", "negative", "neutral"]
```

### 8. Error Handling and Robustness Tests

#### Test: Unparseable Text Handling
```python
def test_unparseable_text_handling():
    """Test handling of completely unparseable responses."""
    adapter = ChatAdapter(sig)

    unparseable_responses = [
        "I don't understand the question",
        "Could you clarify what you're asking?",
        "Error: Unable to process",
        "Lorem ipsum dolor sit amet..."
    ]

    for response in unparseable_responses:
        try:
            parsed = adapter.parse_response(response)
            # Should provide reasonable defaults or indicate uncertainty
            assert isinstance(parsed, dict)
            if "confidence" in parsed:
                assert parsed["confidence"] < 0.3  # Low confidence for unclear responses
        except ParseError as e:
            # Acceptable to raise clear error
            assert "unparseable" in str(e).lower() or "unclear" in str(e).lower()
```

#### Test: Inconsistent Response Format
```python
def test_inconsistent_format_handling():
    """Test handling of responses that change format mid-stream."""
    adapter = ChatAdapter(sig)

    inconsistent = """
    The sentiment is positive but wait, let me reconsider...
    Actually, on second thought, it might be neutral.
    Final answer: I think it's positive with moderate confidence.
    """

    parsed = adapter.parse_response(inconsistent)
    # Should extract the final/clearest statement
    assert parsed["sentiment"] == "positive"
```

#### Test: Confidence Calibration
```python
def test_confidence_calibration():
    """Test that confidence scores are well-calibrated."""
    adapter = ChatAdapter(sig)

    confidence_tests = [
        ("I'm absolutely certain this is positive", 0.9),
        ("This is probably positive", 0.7),
        ("This might be positive", 0.5),
        ("I'm not sure, but maybe positive", 0.3),
    ]

    for response, expected_min in confidence_tests:
        parsed = adapter.parse_response(response)
        assert parsed["confidence"] >= expected_min
```

#### Test: Field Validation
```python
def test_field_validation():
    """Test validation of extracted field values."""
    sig = create_signature("text -> sentiment: str, confidence: float")
    adapter = ChatAdapter(sig, strict_validation=True)

    # Invalid sentiment value
    invalid_response = "The sentiment is purple with confidence 150%"

    with pytest.raises(ValidationError):
        adapter.parse_response(invalid_response)
```

## Integration Tests

### Test: End-to-End Chat Pipeline
```python
@pytest.mark.integration
async def test_end_to_end_chat_pipeline():
    """Test complete chat adapter pipeline."""
    from logillm.core.signatures import Signature

    class ReviewAnalysis(Signature):
        review: str = Input(description="Customer review text")
        sentiment: str = Output(description="Overall sentiment")
        rating: int = Output(description="Inferred rating 1-5", ge=1, le=5)
        aspects: list[str] = Output(description="Key aspects mentioned")

    adapter = ChatAdapter(ReviewAnalysis)

    # Format prompts
    system = adapter.format_system_prompt()
    user = adapter.format_user_prompt({"review": "Great product, love the design!"})

    # Simulate model response
    response = """
    This review expresses clear satisfaction with the product.
    The sentiment is definitely positive.
    Based on words like "great" and "love", I'd infer a rating of 5 out of 5.
    The key aspects mentioned are the product quality and design.
    """

    # Parse response
    result = adapter.parse_response(response)
    assert result["sentiment"] == "positive"
    assert result["rating"] == 5
    assert len(result["aspects"]) >= 2
```

### Test: Conversation Flow
```python
@pytest.mark.integration
async def test_conversation_flow():
    """Test multi-turn conversation flow."""
    adapter = ChatAdapter(sig)

    conversation = []

    # Turn 1
    user1 = adapter.format_user_prompt({"text": "I love this!"})
    conversation.append({"role": "user", "content": user1})

    response1 = "That's clearly positive with high confidence"
    conversation.append({"role": "assistant", "content": response1})

    # Turn 2 with context
    user2 = adapter.format_user_prompt(
        {"text": "What about: I hate this"},
        conversation_context=conversation
    )

    assert "contrast" in user2.lower() or "compare" in user2.lower()
```

## Performance Tests

### Test: Parsing Performance
```python
def test_nlp_parsing_performance():
    """Test NLP parsing meets performance requirements."""
    adapter = ChatAdapter(sig)

    responses = [
        "The sentiment is positive with high confidence",
        "This appears negative, about 70% sure",
        "Neutral sentiment, moderate confidence level"
    ] * 100

    import time
    start = time.perf_counter()

    for response in responses:
        adapter.parse_response(response)

    elapsed = time.perf_counter() - start

    # Should parse 300 responses in reasonable time
    assert elapsed < 5.0  # < 5 seconds for 300 parses
```

### Test: Memory Usage
```python
def test_memory_efficiency():
    """Test adapter doesn't leak memory with many parses."""
    import psutil
    import gc

    adapter = ChatAdapter(sig)

    process = psutil.Process()
    initial_memory = process.memory_info().rss

    # Parse many responses
    for i in range(1000):
        response = f"Sentiment {i % 3}: positive, confidence: {0.5 + (i % 5) * 0.1}"
        adapter.parse_response(response)

        if i % 100 == 0:
            gc.collect()

    final_memory = process.memory_info().rss
    memory_growth = final_memory - initial_memory

    # Should not grow memory significantly
    assert memory_growth < 50 * 1024 * 1024  # < 50MB growth
```

## Acceptance Criteria Validation

- [ ] Natural conversation-style prompts generated
- [ ] Field descriptions integrated naturally into prompts
- [ ] Multiple NLP parsing strategies with fallbacks
- [ ] Label-based, pattern-based, and contextual extraction
- [ ] Robust type coercion from natural language
- [ ] Percentage and qualitative-to-quantitative conversion
- [ ] Multi-turn conversation context management
- [ ] Integration with major chat model formats
- [ ] Graceful handling of ambiguous/unparseable responses
- [ ] Confidence scores reflect extraction certainty
- [ ] Performance suitable for production use
- [ ] Memory efficient for long conversations

## Test Data Requirements

### Sample Chat Responses
```python
SAMPLE_CHAT_RESPONSES = {
    "direct": "The sentiment is positive with 85% confidence",
    "verbose": "Looking at this text, I can see clear positive indicators...",
    "conversational": "I'd say this is definitely positive! Pretty confident about it.",
    "analytical": "Analysis: Positive sentiment. Confidence level: High (0.9)",
    "mixed_format": "Sentiment: positive\nI'm quite confident in this assessment",
    "ambiguous": "This could be positive or neutral, hard to say",
    "incomplete": "The sentiment appears to be positive",
    "unparseable": "I don't understand what you're asking",
}
```

### Conversation Examples
```python
CONVERSATION_EXAMPLES = [
    {
        "turns": [
            {"role": "user", "content": "Analyze: 'Great product!'"},
            {"role": "assistant", "content": "Positive sentiment, high confidence"},
            {"role": "user", "content": "What about: 'It's okay'"}
        ]
    }
]
```

## Dependencies

- Core: `re`, `string` (stdlib for basic parsing)
- NLP: `spacy` or `transformers` (optional, for enhanced extraction)
- Integration: `pydantic`, `pydantic_ai`
- Testing: `pytest`, `pytest-asyncio`