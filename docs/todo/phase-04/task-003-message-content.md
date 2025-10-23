# Task 003: Message & Content Support (Multimodal)

Goal
- Enable LogiLLM signatures to work with pydantic-ai's multimodal content types.
- Support text, image, audio, and tool calls through pydantic-ai's native message system.

Acceptance Criteria
- LogiLLM signatures can include Image, Audio, and other pydantic-ai content types
- Multimodal inputs work seamlessly through the signature adapter
- Content types are properly validated and passed to pydantic-ai agents

Implementation Notes
- Leverage pydantic-ai's built-in multimodal support (Image, Audio, etc.)
- Extend signature parsing to handle multimodal field types
- No custom content type system needed - use pydantic-ai's types directly

Examples
```python
# Multimodal signature
from pydantic_ai import Image
from logillm import predict

# Text + image analysis
analyzer = predict("text: str, image: Image -> analysis: str")
result = analyzer(text="Describe this", image=Image.from_path("photo.jpg"))

# Audio transcription
transcriber = predict("audio: Audio -> transcript: str, confidence: float")
```

References
- pydantic-ai multimodal content types
- Phase 01 signature field type system
- pydantic-ai message handling in reference/

