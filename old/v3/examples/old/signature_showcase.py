#!/usr/bin/env python
"""
LogiLLM v3 Signature System Showcase
=====================================

This example demonstrates the power and simplicity of LogiLLM's signature system.
The signature system provides type-safe I/O contracts for LLM operations with
incredible developer ergonomics.
"""

from logillm.core.signatures import (
    Signature,
    create_signature,
    signature,
    Input,
    Output,
)
from typing import Optional, List


def demo_simple_string_syntax():
    """The simplest way to create signatures - just like writing a function."""
    print("\n=== Simple String Syntax ===")
    
    # Basic arrow syntax - intuitive and clean
    BasicQA = create_signature("question -> answer")
    print(f"Basic Q&A: {BasicQA}")
    
    # Typed fields for better control
    Analysis = create_signature("text: str -> sentiment: str, confidence: float")
    print(f"Analysis: {Analysis}")
    
    # Method style - familiar to developers
    Classifier = create_signature("classify(text: str, context: str) -> category: str")
    print(f"Classifier: {Classifier}")
    
    # Complex types work seamlessly
    DataProc = create_signature("items: list[str] -> summary: dict[str, int]")
    print(f"Data Processing: {DataProc}")


def demo_class_based_signatures():
    """For complex use cases, use class-based signatures with full control."""
    print("\n=== Class-Based Signatures ===")
    
    class EmailAnalysis(Signature):
        """Analyze customer emails for intent and priority."""
        
        # Input fields with descriptions
        email: str = Input("The customer email content")
        sender_info: Optional[str] = Input("Optional sender metadata")
        
        # Output fields with clear types
        intent: str = Output("Primary intent: billing, support, complaint, other")
        priority: int = Output("Priority level 1-5 (5 = urgent)")
        sentiment: str = Output("Overall sentiment: positive, neutral, negative")
        action_required: bool = Output("Whether immediate action is needed")
    
    print(f"Email Analysis fields:")
    # Create an instance to access field methods
    instance = EmailAnalysis(email="test", intent="test", priority=1, sentiment="test", action_required=True)
    print(f"  Inputs: {list(instance.get_input_fields().keys())}")
    print(f"  Outputs: {list(instance.get_output_fields().keys())}")


def demo_decorator_patterns():
    """Use decorators for progressive enhancement of functions."""
    print("\n=== Decorator Patterns ===")
    
    # Simple decoration with string signature
    @signature("text -> summary")
    def summarize(text: str) -> str:
        """This function now has a LogiLLM signature attached."""
        return "Summary placeholder"
    
    # Decorator with instructions
    @signature(instructions="Extract key points from the text")
    def extract_points(text: str) -> List[str]:
        """Extract main points from text."""
        return ["point1", "point2"]
    
    # Method-style signature
    @signature("debug(code: str, error: str) -> analysis: str, fix: str")
    def debug_code(code: str, error: str):
        """Debug code with AI assistance."""
        pass
    
    print(f"Summarize signature: {summarize.get_signature()}")
    print(f"Extract signature: {extract_points.get_signature()}")
    print(f"Debug signature: {debug_code.get_signature()}")


def demo_validation_and_examples():
    """Signatures provide built-in validation and example management."""
    print("\n=== Validation & Examples ===")
    
    # Create a signature with examples
    ReviewAnalyzer = create_signature(
        "review: str -> rating: int, summary: str",
        instructions="Analyze product reviews",
        examples=[
            {"inputs": {"review": "Amazing product! Works perfectly."}, 
             "outputs": {"rating": 5, "summary": "positive"}},
            {"inputs": {"review": "Completely broken, waste of money."}, 
             "outputs": {"rating": 1, "summary": "negative"}}
        ]
    )
    
    print(f"Created ReviewAnalyzer signature: {ReviewAnalyzer}")
    print(f"  Instruction: {getattr(ReviewAnalyzer, '_instructions', 'Analyze product reviews')}")
    print(f"  Number of examples: {len(getattr(ReviewAnalyzer, '_examples', []))}")
    
    # Show the signature structure
    if hasattr(ReviewAnalyzer, '__mro__'):  # It's a class
        fields = ReviewAnalyzer.model_fields if hasattr(ReviewAnalyzer, 'model_fields') else {}
    else:  # It's an instance
        fields = type(ReviewAnalyzer).model_fields if hasattr(type(ReviewAnalyzer), 'model_fields') else {}
    field_names = list(fields.keys())
    print(f"  Fields: {field_names}")


def demo_dynamic_signatures():
    """Create signatures dynamically at runtime."""
    print("\n=== Dynamic Signatures ===")
    
    # Create from examples - AI can infer the schema
    examples = [
        {"inputs": {"code": "print(x)"}, "outputs": {"is_valid": False, "error": "NameError"}},
        {"inputs": {"code": "print(42)"}, "outputs": {"is_valid": True, "error": None}}
    ]
    
    CodeValidator = create_signature(
        examples,
        instructions="Validate Python code snippets"
    )
    
    print(f"Inferred signature: {CodeValidator}")
    print(f"Example count: {len(getattr(CodeValidator, '_examples', []))}")
    
    # Create from function annotations
    def translate(text: str, target_language: str = "es") -> str:
        """Translate text to target language."""
        pass
    
    TranslateSignature = create_signature(translate)
    print(f"Function signature: {TranslateSignature}")


def demo_pydantic_ai_integration():
    """Show how signatures integrate with pydantic-ai for type-safe LLM ops."""
    print("\n=== pydantic-ai Integration ===")
    
    # Signatures work as pydantic-ai result types
    EmailSig = create_signature("email: str -> intent: str, priority: int")
    
    # Check if it's a valid signature
    is_class = hasattr(EmailSig, '__mro__')
    is_signature = is_class and issubclass(EmailSig, Signature) if is_class else False
    has_fields = hasattr(type(EmailSig), 'model_fields') if not is_class else hasattr(EmailSig, 'model_fields')
    print(f"Signature is valid: {is_signature or has_fields}")
    print(f"Has typed fields: {has_fields}")
    print(f"Ready for pydantic-ai: result_type={getattr(EmailSig, '__name__', 'DynamicSignature')}")
    
    # Example of how it would integrate (pseudo-code)
    print("""
    # Direct integration with pydantic-ai:
    agent = Agent(
        model='openai:gpt-4o',
        result_type=EmailSig,  # Type-safe structured output
        system_prompt=EmailSig.get_instructions()
    )
    
    result = await agent.run(email_content)
    typed_result: EmailSig = result.data  # Fully typed!
    """)


def main():
    """Run all demonstrations."""
    print("=" * 60)
    print("LogiLLM v3 Signature System Showcase")
    print("=" * 60)
    
    demo_simple_string_syntax()
    demo_class_based_signatures()
    demo_decorator_patterns()
    demo_validation_and_examples()
    demo_dynamic_signatures()
    demo_pydantic_ai_integration()
    
    print("\n" + "=" * 60)
    print("Summary: LogiLLM signatures provide:")
    print("  ✅ Intuitive string syntax for quick prototyping")
    print("  ✅ Type-safe class definitions for production")
    print("  ✅ Decorator patterns for progressive enhancement")
    print("  ✅ Built-in validation and example management")
    print("  ✅ Dynamic creation from multiple sources")
    print("  ✅ Seamless pydantic-ai integration")
    print("=" * 60)


if __name__ == "__main__":
    main()