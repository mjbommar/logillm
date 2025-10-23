#!/usr/bin/env python3
"""
LogiLLM Hello World - The Simplest Example

This is the most basic example of using LogiLLM, showing that
it's as simple as DSPy for basic use cases.

Prerequisites:
    export OPENAI_API_KEY="your-api-key"
    (or any supported provider: ANTHROPIC_API_KEY, etc.)
"""

from logillm import Predict

# That's it! Just like DSPy, you can use a simple signature string
predict = Predict("question -> answer", model="gpt-5-mini")

# Call it synchronously (the default, simple case)
result = predict(question="What is the meaning of life?")

print(f"Answer: {result.answer}")

# Want async? Use acall explicitly
import asyncio


async def ask_async():
    result = await predict.acall(question="What is the speed of light?")
    print(f"Async answer: {result.answer}")


# Only run async if needed
if __name__ == "__main__":
    print("\nSync example (default):")
    print("-" * 30)
    result = predict(question="What year did Python first release?")
    print(f"Answer: {result.answer}")

    print("\nAsync example (explicit):")
    print("-" * 30)
    asyncio.run(ask_async())