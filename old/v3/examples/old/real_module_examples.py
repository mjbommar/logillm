#!/usr/bin/env python3
"""
Real LogiLLM v3 Examples - Actually Working Code
=================================================

These examples demonstrate real LogiLLM functionality with actual LLM providers.
No fake data, no simulations - just real API calls and real results.

Prerequisites:
    export OPENAI_API_KEY="your-key"
    # or ANTHROPIC_API_KEY, or GOOGLE_API_KEY
"""

import asyncio
import os
from typing import List, Dict, Any
from logillm.core.signatures import Signature, Input, Output
from logillm.providers import OpenAIProvider, AnthropicProvider, GoogleProvider
from logillm.config.providers import OpenAIConfig, AnthropicConfig, GoogleConfig


# Example 1: Real Text Analysis with Signatures
class AnalyzeText(Signature):
    """Analyze text for sentiment, key points, and improvements."""
    
    text: str = Input(desc="Text to analyze")
    
    sentiment: str = Output(desc="Sentiment: positive, negative, or neutral")
    key_points: List[str] = Output(desc="Main points extracted from the text")
    suggested_improvements: str = Output(desc="How to improve this text")


async def example_real_analysis():
    """Demonstrate real text analysis using actual LLM."""
    print("\n" + "="*60)
    print("REAL TEXT ANALYSIS")
    print("="*60)
    
    # Use whichever provider you have configured with DEFAULT models
    if os.getenv("OPENAI_API_KEY"):
        config = OpenAIConfig(api_key=os.getenv("OPENAI_API_KEY"))
        provider = OpenAIProvider(config=config)  # Uses gpt-5-mini by default
    elif os.getenv("ANTHROPIC_API_KEY"):
        config = AnthropicConfig(api_key=os.getenv("ANTHROPIC_API_KEY"))
        provider = AnthropicProvider(config=config)  # Uses claude-sonnet-4-20250514 by default
    elif os.getenv("GOOGLE_API_KEY"):
        config = GoogleConfig(api_key=os.getenv("GOOGLE_API_KEY"))
        provider = GoogleProvider(config=config)  # Uses gemini-2.5-flash by default
    else:
        print("Error: No API key found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY")
        return
    
    analyzer = AnalyzeText(provider=provider)
    
    # Analyze a real piece of text
    sample_text = """
    The new product launch was moderately successful. Sales exceeded projections 
    by 15% in the first quarter, but customer feedback has been mixed. While users 
    appreciate the innovative features, many report a steep learning curve and 
    inadequate documentation. The support team has been overwhelmed with basic 
    questions that better onboarding could have prevented.
    """
    
    print(f"Analyzing text:\n{sample_text}")
    
    result = await analyzer.execute(text=sample_text)
    
    print(f"\nSentiment: {result.sentiment}")
    print(f"\nKey Points:")
    for i, point in enumerate(result.key_points, 1):
        print(f"  {i}. {point}")
    print(f"\nSuggested Improvements:\n{result.suggested_improvements}")


# Example 2: Real Code Generation
class GenerateFunction(Signature):
    """Generate a Python function based on requirements."""
    
    description: str = Input(desc="What the function should do")
    parameters: List[str] = Input(desc="Expected parameters")
    return_type: str = Input(desc="Expected return type")
    
    code: str = Output(desc="Generated Python function")
    explanation: str = Output(desc="How the function works")
    test_cases: List[str] = Output(desc="Example test cases")


async def example_real_code_generation():
    """Generate real, working code using an LLM."""
    print("\n" + "="*60)
    print("REAL CODE GENERATION")
    print("="*60)
    
    if os.getenv("OPENAI_API_KEY"):
        config = OpenAIConfig(api_key=os.getenv("OPENAI_API_KEY"))
        provider = OpenAIProvider(config=config)
    elif os.getenv("ANTHROPIC_API_KEY"):
        config = AnthropicConfig(api_key=os.getenv("ANTHROPIC_API_KEY"))
        provider = AnthropicProvider(config=config)
    else:
        print("Error: No API key found")
        return
    
    generator = GenerateFunction(provider=provider)
    
    result = await generator.execute(
        description="Calculate compound interest with monthly contributions",
        parameters=["principal", "rate", "years", "monthly_contribution"],
        return_type="float"
    )
    
    print("Generated Code:")
    print(result.code)
    print(f"\nExplanation:\n{result.explanation}")
    print(f"\nTest Cases:")
    for test in result.test_cases:
        print(f"  {test}")
    
    # Actually test if the generated code works
    print("\nTesting generated code...")
    try:
        exec(result.code, globals())
        # The function name might vary, but let's try to find it
        import re
        match = re.search(r'def (\w+)\(', result.code)
        if match:
            func_name = match.group(1)
            func = globals()[func_name]
            # Run a test
            result_val = func(1000, 0.05, 10, 100)
            print(f"Test run: {func_name}(1000, 0.05, 10, 100) = ${result_val:.2f}")
    except Exception as e:
        print(f"Code execution error: {e}")


# Example 3: Real Multi-Step Reasoning
class SolveStepByStep(Signature):
    """Solve a problem step by step with clear reasoning."""
    
    problem: str = Input(desc="Problem to solve")
    constraints: List[str] = Input(desc="Any constraints or requirements")
    
    steps: List[Dict[str, str]] = Output(desc="Solution steps with reasoning")
    final_answer: str = Output(desc="The final answer")
    verification: str = Output(desc="How to verify the answer is correct")


async def example_real_reasoning():
    """Demonstrate real step-by-step problem solving."""
    print("\n" + "="*60)
    print("REAL PROBLEM SOLVING")
    print("="*60)
    
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print("Error: No API key found")
        return
    
    if os.getenv("OPENAI_API_KEY"):
        config = OpenAIConfig(api_key=os.getenv("OPENAI_API_KEY"))
        provider = OpenAIProvider(config=config)
    else:
        config = AnthropicConfig(api_key=os.getenv("ANTHROPIC_API_KEY"))
        provider = AnthropicProvider(config=config)
    
    solver = SolveStepByStep(provider=provider)
    
    result = await solver.execute(
        problem="A train leaves Chicago at 2 PM traveling 60 mph. Another train leaves St. Louis at 3 PM traveling 75 mph toward Chicago. If the cities are 300 miles apart, when and where do they meet?",
        constraints=["Show all calculations", "Express time in hours and minutes", "Give location as miles from Chicago"]
    )
    
    print("Solution Steps:")
    for i, step in enumerate(result.steps, 1):
        print(f"\nStep {i}: {step.get('action', 'Unknown action')}")
        print(f"  Reasoning: {step.get('reasoning', 'No reasoning provided')}")
        if 'calculation' in step:
            print(f"  Calculation: {step['calculation']}")
    
    print(f"\nFinal Answer: {result.final_answer}")
    print(f"\nVerification Method:\n{result.verification}")


# Example 4: Real Data Extraction
class ExtractStructuredData(Signature):
    """Extract structured information from unstructured text."""
    
    text: str = Input(desc="Unstructured text containing information")
    
    entities: List[Dict[str, str]] = Output(desc="Extracted entities with types and values")
    relationships: List[Dict[str, str]] = Output(desc="Relationships between entities")
    summary: str = Output(desc="Brief summary of extracted information")


async def example_real_extraction():
    """Extract real structured data from text."""
    print("\n" + "="*60)
    print("REAL DATA EXTRACTION")
    print("="*60)
    
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print("Error: No API key found")
        return
    
    if os.getenv("OPENAI_API_KEY"):
        config = OpenAIConfig(api_key=os.getenv("OPENAI_API_KEY"))
        provider = OpenAIProvider(config=config)
    else:
        config = AnthropicConfig(api_key=os.getenv("ANTHROPIC_API_KEY"))
        provider = AnthropicProvider(config=config)
    
    extractor = ExtractStructuredData(provider=provider)
    
    document = """
    Tesla Inc. reported Q3 2024 earnings of $2.17 billion, with CEO Elon Musk 
    announcing plans to expand the Gigafactory in Austin, Texas. The company 
    delivered 435,000 vehicles in the quarter, a 27% increase from Q3 2023. 
    CFO Vaibhav Taneja noted that operating margins improved to 19.3%. The 
    Model Y remains the best-selling electric vehicle globally, while the 
    Cybertruck production is ramping up at the Texas facility.
    """
    
    result = await extractor.execute(text=document)
    
    print("Extracted Entities:")
    for entity in result.entities:
        print(f"  - {entity.get('type', 'Unknown')}: {entity.get('value', 'Unknown')}")
    
    print("\nRelationships:")
    for rel in result.relationships:
        print(f"  - {rel.get('subject', '?')} -> {rel.get('relation', '?')} -> {rel.get('object', '?')}")
    
    print(f"\nSummary:\n{result.summary}")


# Example 5: Real Retry Behavior with Rate Limiting
class SimpleQuery(Signature):
    """Simple query to demonstrate retry behavior."""
    question: str = Input(desc="Question to answer")
    answer: str = Output(desc="Answer to the question")


async def example_real_retry():
    """Demonstrate real retry behavior with actual API calls."""
    print("\n" + "="*60)
    print("REAL RETRY BEHAVIOR")
    print("="*60)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: This example requires OPENAI_API_KEY")
        return
    
    # Use default model with retry configuration
    config = OpenAIConfig(
        api_key=os.getenv("OPENAI_API_KEY"),
        max_retries=3,
        base_delay=1.0
    )
    provider = OpenAIProvider(config=config)
    
    query = SimpleQuery(provider=provider)
    
    # Fire multiple requests rapidly to potentially trigger rate limiting
    questions = [
        "What is the capital of France?",
        "What is 2+2?",
        "Who wrote Hamlet?",
        "What year did WW2 end?",
        "What is the speed of light?"
    ]
    
    print("Sending multiple requests rapidly...")
    tasks = []
    for q in questions:
        tasks.append(query.execute(question=q))
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    for i, (question, result) in enumerate(zip(questions, results)):
        if isinstance(result, Exception):
            print(f"{i+1}. Q: {question}")
            print(f"   Error: {result}")
        else:
            print(f"{i+1}. Q: {question}")
            print(f"   A: {result.answer}")


async def main():
    """Run all real examples."""
    print("\nLOGILLM V3 - REAL WORKING EXAMPLES")
    print("No fake data, no simulations - actual LLM calls")
    print("="*60)
    
    # Check for API keys
    has_key = False
    if os.getenv("OPENAI_API_KEY"):
        print("Using OpenAI API")
        has_key = True
    elif os.getenv("ANTHROPIC_API_KEY"):
        print("Using Anthropic API")
        has_key = True
    elif os.getenv("GOOGLE_API_KEY"):
        print("Using Google API")
        has_key = True
    
    if not has_key:
        print("\nERROR: No API key found!")
        print("Set one of these environment variables:")
        print("  export OPENAI_API_KEY='your-key'")
        print("  export ANTHROPIC_API_KEY='your-key'")
        print("  export GOOGLE_API_KEY='your-key'")
        return
    
    # Run examples
    await example_real_analysis()
    await example_real_code_generation()
    await example_real_reasoning()
    await example_real_extraction()
    await example_real_retry()
    
    print("\n" + "="*60)
    print("All examples completed with real LLM responses")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())