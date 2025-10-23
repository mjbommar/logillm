"""
LogiLLM v3 Signature System

Modern, Pydantic-based signature system with natural Python ergonomics.
Built on pure Pydantic BaseModel patterns that developers already know.

Key Features:
- Pure Pydantic BaseModel foundation
- Comprehensive syntax support: "classify(text: str) -> sentiment: str, confidence: float"
- Clean Input() and Output() field markers
- Flexible @signature decorator
- Universal create_signature() function
- Type-safe field validation
- Excellent error messages with suggestions

Usage Examples:

    # Direct class definition (recommended)
    class ClassifySignature(Signature):
        text: str = Input(description="Text to classify")
        sentiment: str = Output(description="Predicted sentiment")
        confidence: float = Output(description="Confidence score")

    # Create from string (multiple syntaxes supported)
    sig = create_signature("classify(text: str) -> sentiment: str, confidence: float")
    sig = create_signature("text: str -> sentiment: str")
    sig = create_signature("question -> answer")  # simple

    # Use decorator for progressive enhancement
    @signature("summarize(text: str) -> summary: str")
    def summarize_text(text):
        return llm_call(text)

    # Create from examples
    examples = [
        {"input": {"text": "I love this!"}, "output": {"sentiment": "positive"}},
        {"input": {"text": "This is awful"}, "output": {"sentiment": "negative"}}
    ]
    sig = create_signature(examples)

    # Create from function annotations
    def classify(text: str) -> str:
        '''Classify text sentiment'''
        pass

    sig = create_signature(classify)

Advanced Usage:

    # Complex types are fully supported
    sig = create_signature("process(items: list[str]) -> summary: dict[str, int]")

    # Optional fields with defaults
    sig = create_signature("generate(prompt: str, max_tokens: int = 100) -> text: str")

    # Multiple outputs
    sig = create_signature("analyze(text: str) -> sentiment: str, confidence: float, keywords: list[str]")

Migration from v2:
    The v3 API is largely compatible, but prefer the new create_signature() function
    and direct class definition approach for new code.
"""

# Core signature classes
from .base import DynamicSignature, Signature

# Decorator system
from .decorator import (
    enhance,  # Semantic alias
    enhance_existing,
    get_signature,
    has_signature,
    sig,  # Short alias
    signature,
    signature_info,
)

# Examples system
from .examples import Example, ExampleSet, create_example, create_examples

# Factory and introspection
from .factory import (
    SignatureFactory,
    SignatureInspector,
    create_signature,
    default_factory,
    load_signature,
    save_signature,
)

# Field definition functions
from .fields import (
    Input,
    # Backward compatibility
    InputField,
    Output,
    OutputField,
)

# Parsing utilities
from .parser import parse_function_signature, parse_signature_string, signature_to_string


# Convenience functions and aliases
def make_signature(*args, **kwargs) -> DynamicSignature:
    """Alias for create_signature for v2 compatibility."""
    return create_signature(*args, **kwargs)


def ensure_signature(obj) -> DynamicSignature:
    """Ensure an object has a signature, creating one if needed."""
    sig = get_signature(obj)
    if sig is not None:
        return sig

    # Try to create from the object
    if isinstance(obj, str):
        return create_signature(obj)
    elif callable(obj):
        return create_signature(obj)
    else:
        raise ValueError(f"Cannot ensure signature for object of type: {type(obj)}")


# Export the clean public API
__all__ = [
    # Core classes - Signature is the main one users should use
    "Signature",
    "DynamicSignature",  # For advanced use cases
    # Field definition functions
    "Input",
    "Output",
    # Main creation function - the universal entry point
    "create_signature",
    # Decorators
    "signature",
    "sig",
    "enhance",
    # Parsing (for advanced usage)
    "parse_signature_string",
    "parse_function_signature",
    "signature_to_string",
    # Examples
    "Example",
    "ExampleSet",
    "create_example",
    "create_examples",
    # Introspection
    "get_signature",
    "has_signature",
    "signature_info",
    # Factory classes (for advanced usage)
    "SignatureFactory",
    "SignatureInspector",
    # Utilities
    "save_signature",
    "load_signature",
    "enhance_existing",
    # Backward compatibility
    "InputField",
    "OutputField",
    "make_signature",
    "ensure_signature",
]

# Version info
__version__ = "3.0.0"
__signature_system_version__ = "3.0.0"
