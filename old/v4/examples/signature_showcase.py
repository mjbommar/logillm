#!/usr/bin/env python3
"""
LogiLLM Signature Showcase

Demonstrates practical use cases for signatures in LogiLLM.
Shows how signatures can handle complex real-world tasks.
"""

from typing import List, Dict, Optional
from logillm import Predict
from logillm.core.signatures import Signature, Input, Output
from logillm.core.modules import ChainOfThought, Refine


# Example 1: Data Extraction
class ExtractContactInfo(Signature):
    """Extract contact information from text."""

    text: str = Input(description="Text containing contact information")
    name: Optional[str] = Output(description="Person's name")
    email: Optional[str] = Output(description="Email address")
    phone: Optional[str] = Output(description="Phone number")
    company: Optional[str] = Output(description="Company name")


def extract_contacts():
    """Extract structured contact info from unstructured text"""
    text = """
    Hi, I'm John Smith from Acme Corp. You can reach me at
    john.smith@acme.com or call me at (555) 123-4567.
    """

    predict = Predict(ExtractContactInfo, model="gpt-5-mini")
    result = predict(text=text)

    print("Extracted Contact Info:")
    print(f"  Name: {result.name}")
    print(f"  Email: {result.email}")
    print(f"  Phone: {result.phone}")
    print(f"  Company: {result.company}")


# Example 2: Code Generation
def generate_code():
    """Generate code with explanation"""
    # Using inline signature with multiple outputs
    predict = Predict(
        "task: str -> code: str, explanation: str, language: str",
        model="gpt-5-mini"
    )

    result = predict(
        task="Write a function to calculate fibonacci numbers"
    )

    print("Generated Code:")
    print(f"Language: {result.language}")
    print(f"Code:\n{result.code}")
    print(f"Explanation: {result.explanation}")


# Example 3: Chain of Thought Reasoning
class MathProblem(Signature):
    """Solve math problems step by step."""

    problem: str = Input(description="Math problem to solve")
    solution: str = Output(description="Final answer")


def solve_with_reasoning():
    """Use ChainOfThought for step-by-step reasoning"""
    # ChainOfThought automatically adds reasoning field
    predict = ChainOfThought(MathProblem, model="gpt-5-mini")

    result = predict(
        problem="If a train travels 120 miles in 2 hours, and then 90 miles in 1.5 hours, what is its average speed?"
    )

    print("Math Problem Solution:")
    print(f"Reasoning: {result.reasoning}")
    print(f"Solution: {result.solution}")


# Example 4: Iterative Refinement
class WritingTask(Signature):
    """Write content based on requirements."""

    topic: str = Input(description="Topic to write about")
    requirements: List[str] = Input(description="Writing requirements")
    content: str = Output(description="Written content")


def refine_writing():
    """Use Refine module for iterative improvement"""
    predict = Refine(WritingTask, model="gpt-5-mini")

    result = predict(
        topic="Benefits of test-driven development",
        requirements=[
            "Keep it under 100 words",
            "Include at least 3 benefits",
            "Use simple language"
        ]
    )

    print("Refined Writing:")
    print(result.content)


# Example 5: Classification with Confidence
class SentimentAnalysis(Signature):
    """Analyze sentiment with detailed breakdown."""

    text: str = Input(description="Text to analyze")
    sentiment: str = Output(description="Overall sentiment: positive, negative, or neutral")
    confidence: float = Output(description="Confidence score (0-1)")
    emotions: List[str] = Output(description="Detected emotions")
    key_phrases: List[str] = Output(description="Key phrases influencing sentiment")


def analyze_sentiment():
    """Perform detailed sentiment analysis"""
    predict = Predict(SentimentAnalysis, model="gpt-5-mini")

    text = "I was really excited about the product, but the shipping took forever and the packaging was damaged. The product itself works great though!"

    result = predict(text=text)

    print("Sentiment Analysis:")
    print(f"  Sentiment: {result.sentiment}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Emotions: {', '.join(result.emotions)}")
    print(f"  Key phrases: {', '.join(result.key_phrases)}")


# Example 6: Dynamic Signatures
def dynamic_signature_example():
    """Create signatures dynamically from strings"""
    from logillm.core.signatures import create_signature

    # Create a signature from a complex string
    sig = create_signature(
        "analyze(text: str, aspects: List[str]) -> "
        "summary: str, ratings: Dict[str, float], recommendations: List[str]"
    )

    predict = Predict(sig, model="gpt-5-mini")

    result = predict(
        text="The restaurant had amazing food but terrible service. The ambiance was nice.",
        aspects=["food", "service", "ambiance", "value"]
    )

    print("Dynamic Analysis:")
    print(f"  Summary: {result.summary}")
    print(f"  Ratings: {result.ratings}")
    print(f"  Recommendations: {', '.join(result.recommendations)}")


if __name__ == "__main__":
    print("LogiLLM Signature Showcase\n" + "=" * 50)

    print("\n1. Contact Extraction:")
    print("-" * 30)
    extract_contacts()

    print("\n2. Code Generation:")
    print("-" * 30)
    generate_code()

    print("\n3. Math with Chain of Thought:")
    print("-" * 30)
    solve_with_reasoning()

    print("\n4. Writing with Refinement:")
    print("-" * 30)
    refine_writing()

    print("\n5. Sentiment Analysis:")
    print("-" * 30)
    analyze_sentiment()

    print("\n6. Dynamic Signatures:")
    print("-" * 30)
    dynamic_signature_example()