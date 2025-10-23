#!/usr/bin/env python3
"""
Real Working Examples of LogiLLM v3 Modules
===========================================

This demonstrates the 5 foundational modules we built:
- Explain: Shows step-by-step reasoning
- Retry: Handles failures with exponential backoff
- Refine: Iteratively improves content
- Learn: Few-shot learning from examples
- Act: Executes actions with tools

These are the actual module implementations from logillm/core/modules/
"""

import asyncio
from logillm.core.modules import (
    Explain, ExplainConfig,
    Retry, RetryConfig,
    Refine, RefineConfig,
    Learn, LearnConfig,
    Act, ActConfig
)
from logillm.core.modules.types import ExecutionContext


async def demo_explain():
    """Demonstrate the Explain module with real execution."""
    print("\n" + "="*60)
    print("EXPLAIN MODULE - Step-by-step reasoning")
    print("="*60)
    
    # Create module with configuration
    config = ExplainConfig(
        max_steps=5,
        include_confidence=True,
        detail_level="detailed"
    )
    module = Explain(config)
    
    # Create execution context
    context = ExecutionContext(
        session_id="demo-001",
        user_id="user-123"
    )
    
    # Execute the module
    result = await module.execute_with_context(
        context,
        task="Write a Python function to calculate factorial",
        requirements=["Handle edge cases", "Include type hints", "Add docstring"]
    )
    
    if result.success:
        print(f"\nExecution successful!")
        print(f"Time taken: {result.execution_time:.2f}s")
        print(f"\nExplanation steps generated:")
        # The actual data structure depends on implementation
        print(result.data)
    else:
        print(f"Error: {result.error}")


async def demo_retry():
    """Demonstrate the Retry module with failure handling."""
    print("\n" + "="*60)
    print("RETRY MODULE - Resilient execution")
    print("="*60)
    
    config = RetryConfig(
        max_attempts=3,
        base_delay=1.0,
        exponential_base=2.0,
        enable_circuit_breaker=True
    )
    module = Retry(config)
    
    context = ExecutionContext(session_id="demo-002")
    
    # Define a function that fails initially
    call_count = 0
    
    async def flaky_operation():
        nonlocal call_count
        call_count += 1
        print(f"  Attempt {call_count}...")
        
        if call_count < 2:
            raise ConnectionError("Network timeout")
        return f"Success on attempt {call_count}"
    
    # Execute with retry
    result = await module.execute_with_context(
        context,
        func=flaky_operation
    )
    
    if result.success:
        print(f"\nOperation succeeded after {call_count} attempts")
        print(f"Result: {result.data}")
    else:
        print(f"Failed after all retries: {result.error}")


async def demo_refine():
    """Demonstrate the Refine module with iterative improvement."""
    print("\n" + "="*60)
    print("REFINE MODULE - Iterative improvement")
    print("="*60)
    
    config = RefineConfig(
        max_iterations=3,
        improvement_threshold=0.1,
        track_history=True
    )
    module = Refine(config)
    
    context = ExecutionContext(session_id="demo-003")
    
    # Initial content to refine
    initial_content = "this function calculate the sum of numbers but it dont handle errors good"
    
    result = await module.execute_with_context(
        context,
        content=initial_content,
        target_quality=0.9,
        criteria=["grammar", "clarity", "technical accuracy"]
    )
    
    if result.success:
        print(f"\nRefinement complete!")
        print(f"Iterations: {result.metadata.get('iterations', 'unknown')}")
        print(f"Final content: {result.data}")
    else:
        print(f"Refinement failed: {result.error}")


async def demo_learn():
    """Demonstrate the Learn module with few-shot learning."""
    print("\n" + "="*60)
    print("LEARN MODULE - Few-shot learning")
    print("="*60)
    
    config = LearnConfig(
        max_examples=10,
        similarity_threshold=0.7,
        min_examples_for_learning=3
    )
    module = Learn(config)
    
    context = ExecutionContext(session_id="demo-004")
    
    # Add training examples
    examples = [
        {"input": {"language": "Python", "paradigm": "OOP"}, "output": "class-based"},
        {"input": {"language": "Haskell", "paradigm": "FP"}, "output": "functional"},
        {"input": {"language": "C", "paradigm": "procedural"}, "output": "structured"},
        {"input": {"language": "Java", "paradigm": "OOP"}, "output": "class-based"},
    ]
    
    # Learn from examples
    result = await module.execute_with_context(
        context,
        operation="learn",
        examples=examples
    )
    
    if result.success:
        print(f"\nLearning complete!")
        print(f"Patterns identified: {result.metadata.get('patterns_learned', 0)}")
        
        # Now make a prediction
        predict_result = await module.execute_with_context(
            context,
            operation="predict",
            input_data={"language": "C++", "paradigm": "OOP"}
        )
        
        if predict_result.success:
            print(f"\nPrediction for C++ with OOP:")
            print(f"Result: {predict_result.data}")


async def demo_act():
    """Demonstrate the Act module with tool execution."""
    print("\n" + "="*60)
    print("ACT MODULE - Tool execution")
    print("="*60)
    
    config = ActConfig(
        max_retries=2,
        timeout=30.0,
        parallel_execution=True
    )
    module = Act(config)
    
    context = ExecutionContext(session_id="demo-005")
    
    # Define some tools
    def calculate(operation: str, a: float, b: float) -> float:
        operations = {
            "add": a + b,
            "subtract": a - b,
            "multiply": a * b,
            "divide": a / b if b != 0 else 0
        }
        return operations.get(operation, 0)
    
    def format_text(text: str, style: str) -> str:
        styles = {
            "upper": text.upper(),
            "lower": text.lower(),
            "title": text.title()
        }
        return styles.get(style, text)
    
    # Execute actions
    result = await module.execute_with_context(
        context,
        action="Calculate the sum of 15 and 27",
        tools={"calculate": calculate, "format": format_text}
    )
    
    if result.success:
        print(f"\nAction executed successfully!")
        print(f"Result: {result.data}")
        print(f"Tool used: {result.metadata.get('tool_used', 'unknown')}")


async def main():
    """Run all module demonstrations."""
    print("\nLOGILLM V3 MODULE DEMONSTRATIONS")
    print("Real working examples of our 5 foundational modules")
    print("="*60)
    
    try:
        # Run each demonstration
        await demo_explain()
        await demo_retry()
        await demo_refine()
        await demo_learn()
        await demo_act()
        
        print("\n" + "="*60)
        print("MODULE SUMMARY")
        print("="*60)
        print("""
The 5 foundational modules provide:

1. EXPLAIN - Breaks down complex tasks into clear steps
2. RETRY - Handles failures gracefully with smart backoff
3. REFINE - Iteratively improves content to meet quality standards
4. LEARN - Learns patterns from examples for predictions
5. ACT - Executes actions using available tools

These modules can be composed together to build powerful workflows!
        """)
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())