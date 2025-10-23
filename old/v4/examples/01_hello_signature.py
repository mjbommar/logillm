#!/usr/bin/env python3
"""
Hello World Signature Example for LogiLLM

This demonstrates the simplest use of signatures in LogiLLM.
Similar to DSPy, signatures define the input/output behavior.
"""

from logillm import Predict
from logillm.core.signatures import Signature, Input, Output

# Method 1: Using inline signature string (simplest)
def hello_inline():
    """Simplest possible signature - just like DSPy"""
    predict = Predict("question -> answer", model="gpt-5-mini")
    result = predict(question="What is the capital of France?")
    print(f"Inline: {result.answer}")


# Method 2: Using string with types
def hello_typed():
    """Signature with explicit types"""
    predict = Predict("question: str -> answer: str", model="gpt-5-mini")
    result = predict(question="What is 2+2?")
    print(f"Typed: {result.answer}")


# Method 3: Using class-based signature (more control)
class QASignature(Signature):
    """Answer questions accurately."""

    question: str = Input(description="The question to answer")
    answer: str = Output(description="The answer to the question")


def hello_class():
    """Using a class-based signature for more control"""
    predict = Predict(QASignature, model="gpt-5-mini")
    result = predict(question="Who wrote Romeo and Juliet?")
    print(f"Class-based: {result.answer}")


# Method 4: Multiple outputs
def hello_multiple():
    """Signature with multiple outputs"""
    predict = Predict(
        "text -> sentiment: str, confidence: float",
        model="gpt-5-mini"
    )
    result = predict(text="I absolutely love this product!")
    print(f"Sentiment: {result.sentiment}, Confidence: {result.confidence}")


# Method 5: With instructions
def hello_instructions():
    """Signature with specific instructions"""
    from logillm.core.signatures import create_signature

    sig = create_signature("text -> summary")
    sig.instructions = "Summarize in exactly one sentence."

    predict = Predict(sig, model="gpt-5-mini")
    result = predict(
        text="Python is a high-level programming language. It was created by Guido van Rossum. Python emphasizes code readability and simplicity."
    )
    print(f"Summary: {result.summary}")


if __name__ == "__main__":
    print("LogiLLM Signature Examples\n" + "=" * 50)

    print("\n1. Inline signature (simplest):")
    hello_inline()

    print("\n2. Typed signature:")
    hello_typed()

    print("\n3. Class-based signature:")
    hello_class()

    print("\n4. Multiple outputs:")
    hello_multiple()

    print("\n5. With instructions:")
    hello_instructions()