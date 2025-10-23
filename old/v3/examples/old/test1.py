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

if __name__ == "__main__":
    asyncio.run(demo_explain())
