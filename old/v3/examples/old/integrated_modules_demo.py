#!/usr/bin/env python3
"""
LogiLLM v3 Integrated Module Examples
======================================

Shows how to integrate the module patterns with real LLM signatures.
These are practical, working examples that combine the module architecture
with actual provider calls.
"""

import asyncio
import os
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from logillm.core.signatures import Signature, Input, Output
from logillm.providers import OpenAIProvider, AnthropicProvider


# ============================================================================
# EXPLAIN MODULE - Real step-by-step reasoning with LLMs
# ============================================================================

class ExplainTask(Signature):
    """Break down a task into clear, reasoned steps."""
    
    task: str = Input(desc="Task to explain")
    context: Dict[str, Any] = Input(desc="Additional context", default_factory=dict)
    max_steps: int = Input(desc="Maximum number of steps", default=5)
    
    steps: List[Dict[str, str]] = Output(desc="List of steps with descriptions and reasoning")
    prerequisites: List[str] = Output(desc="What's needed before starting")
    expected_outcome: str = Output(desc="What success looks like")


class RealExplainModule:
    """Explain module that actually uses LLMs to break down tasks."""
    
    def __init__(self, provider=None):
        self.provider = provider or self._get_default_provider()
        self.signature = ExplainTask(provider=self.provider)
    
    def _get_default_provider(self):
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIProvider(model="gpt-4o-mini")
        elif os.getenv("ANTHROPIC_API_KEY"):
            return AnthropicProvider(model="claude-3-haiku-20240307")
        else:
            raise ValueError("No API key found")
    
    async def explain(self, task: str, context: Optional[Dict] = None, max_steps: int = 5):
        """Explain a task with real LLM reasoning."""
        result = await self.signature.execute(
            task=task,
            context=context or {},
            max_steps=max_steps
        )
        return result


# ============================================================================
# RETRY MODULE - Real retry logic with actual API failures
# ============================================================================

class RetryableQuery(Signature):
    """A query that might fail and need retrying."""
    
    query: str = Input(desc="Query to process")
    attempt_number: int = Input(desc="Which attempt this is", default=1)
    
    response: str = Output(desc="Query response")
    processing_time: float = Output(desc="Time taken to process")


class RealRetryModule:
    """Retry module that handles real API failures and rate limits."""
    
    def __init__(self, provider=None, max_attempts: int = 3, base_delay: float = 1.0):
        self.provider = provider or self._get_default_provider()
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.attempt_history = []
    
    def _get_default_provider(self):
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIProvider(model="gpt-4o-mini", max_retries=0)  # We handle retries
        else:
            raise ValueError("No API key found")
    
    async def execute_with_retry(self, query: str) -> Dict[str, Any]:
        """Execute a query with automatic retry on failure."""
        last_error = None
        
        for attempt in range(1, self.max_attempts + 1):
            try:
                start_time = time.time()
                
                # Create signature for this attempt
                sig = RetryableQuery(provider=self.provider)
                result = await sig.execute(query=query, attempt_number=attempt)
                
                # Record successful attempt
                self.attempt_history.append({
                    'attempt': attempt,
                    'success': True,
                    'time': time.time() - start_time,
                    'response': result.response
                })
                
                return {
                    'success': True,
                    'response': result.response,
                    'attempts': attempt,
                    'total_time': sum(h['time'] for h in self.attempt_history)
                }
                
            except Exception as e:
                last_error = e
                self.attempt_history.append({
                    'attempt': attempt,
                    'success': False,
                    'error': str(e),
                    'time': time.time() - start_time
                })
                
                if attempt < self.max_attempts:
                    delay = self.base_delay * (2 ** (attempt - 1))  # Exponential backoff
                    print(f"  Attempt {attempt} failed: {e}")
                    print(f"  Retrying in {delay:.1f} seconds...")
                    await asyncio.sleep(delay)
        
        # All attempts failed
        return {
            'success': False,
            'error': str(last_error),
            'attempts': self.max_attempts,
            'history': self.attempt_history
        }


# ============================================================================
# REFINE MODULE - Real iterative improvement with LLMs
# ============================================================================

class RefineContent(Signature):
    """Refine and improve content based on feedback."""
    
    content: str = Input(desc="Content to refine")
    feedback: str = Input(desc="Specific feedback for improvement")
    iteration: int = Input(desc="Current iteration number")
    
    refined_content: str = Output(desc="Improved version of the content")
    changes_made: List[str] = Output(desc="List of improvements made")
    quality_score: float = Output(desc="Quality score from 0 to 1")


class RealRefineModule:
    """Refine module that actually improves content using LLMs."""
    
    def __init__(self, provider=None, max_iterations: int = 3):
        self.provider = provider or self._get_default_provider()
        self.max_iterations = max_iterations
        self.refinement_history = []
    
    def _get_default_provider(self):
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIProvider(model="gpt-4o-mini")
        elif os.getenv("ANTHROPIC_API_KEY"):
            return AnthropicProvider(model="claude-3-haiku-20240307")
        else:
            raise ValueError("No API key found")
    
    async def refine(self, content: str, target_criteria: Dict[str, str]) -> Dict[str, Any]:
        """Iteratively refine content based on criteria."""
        current_content = content
        
        for iteration in range(1, self.max_iterations + 1):
            # Generate feedback based on criteria
            feedback_items = []
            for criterion, target in target_criteria.items():
                feedback_items.append(f"Ensure {criterion} is {target}")
            feedback = "; ".join(feedback_items)
            
            # Refine the content
            sig = RefineContent(provider=self.provider)
            result = await sig.execute(
                content=current_content,
                feedback=feedback,
                iteration=iteration
            )
            
            # Store history
            self.refinement_history.append({
                'iteration': iteration,
                'content': result.refined_content,
                'changes': result.changes_made,
                'quality_score': result.quality_score
            })
            
            # Check if we've reached satisfactory quality
            if result.quality_score >= 0.9:
                break
            
            current_content = result.refined_content
        
        return {
            'final_content': current_content,
            'iterations': len(self.refinement_history),
            'history': self.refinement_history,
            'quality_improvement': (
                self.refinement_history[-1]['quality_score'] - 
                (self.refinement_history[0]['quality_score'] if self.refinement_history else 0)
            )
        }


# ============================================================================
# LEARN MODULE - Real few-shot learning with examples
# ============================================================================

class LearnFromExamples(Signature):
    """Learn patterns from examples and make predictions."""
    
    examples: List[Dict[str, Any]] = Input(desc="Training examples")
    new_input: Dict[str, Any] = Input(desc="New input to predict")
    
    prediction: str = Output(desc="Predicted output")
    confidence: float = Output(desc="Confidence in prediction (0-1)")
    reasoning: str = Output(desc="How the prediction was made")
    similar_examples: List[int] = Output(desc="Indices of most similar examples used")


class RealLearnModule:
    """Learn module that uses few-shot learning with real LLMs."""
    
    def __init__(self, provider=None):
        self.provider = provider or self._get_default_provider()
        self.examples = []
    
    def _get_default_provider(self):
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIProvider(model="gpt-4o-mini")
        else:
            raise ValueError("No API key found")
    
    def add_example(self, input_data: Dict[str, Any], output: str):
        """Add a training example."""
        self.examples.append({'input': input_data, 'output': output})
    
    async def predict(self, new_input: Dict[str, Any]) -> Dict[str, Any]:
        """Make a prediction based on learned examples."""
        if not self.examples:
            return {'error': 'No examples to learn from'}
        
        sig = LearnFromExamples(provider=self.provider)
        result = await sig.execute(
            examples=self.examples,
            new_input=new_input
        )
        
        return {
            'prediction': result.prediction,
            'confidence': result.confidence,
            'reasoning': result.reasoning,
            'based_on_examples': [self.examples[i] for i in result.similar_examples[:3]]
        }


# ============================================================================
# ACT MODULE - Real tool use and function calling
# ============================================================================

class ExecuteWithTools(Signature):
    """Execute an action using available tools."""
    
    action: str = Input(desc="Action to perform")
    available_tools: List[Dict[str, str]] = Input(desc="List of available tools with descriptions")
    parameters: Dict[str, Any] = Input(desc="Parameters for the action")
    
    tool_selected: str = Output(desc="Which tool to use")
    tool_parameters: Dict[str, Any] = Output(desc="Parameters to pass to the tool")
    expected_result: str = Output(desc="What the tool should return")


class RealActModule:
    """Act module that demonstrates real tool selection and execution."""
    
    def __init__(self, provider=None):
        self.provider = provider or self._get_default_provider()
        self.tools = {}
        self.execution_history = []
    
    def _get_default_provider(self):
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIProvider(model="gpt-4o-mini")
        else:
            raise ValueError("No API key found")
    
    def register_tool(self, name: str, func: callable, description: str):
        """Register a real Python function as a tool."""
        self.tools[name] = {
            'function': func,
            'description': description
        }
    
    async def execute_action(self, action: str, **kwargs) -> Dict[str, Any]:
        """Execute an action by selecting and calling the appropriate tool."""
        if not self.tools:
            return {'error': 'No tools registered'}
        
        # Prepare tool descriptions
        tool_list = [
            {'name': name, 'description': info['description']}
            for name, info in self.tools.items()
        ]
        
        # Let LLM decide which tool to use
        sig = ExecuteWithTools(provider=self.provider)
        result = await sig.execute(
            action=action,
            available_tools=tool_list,
            parameters=kwargs
        )
        
        # Execute the selected tool
        tool_name = result.tool_selected
        if tool_name in self.tools:
            try:
                # Call the actual Python function
                tool_func = self.tools[tool_name]['function']
                if asyncio.iscoroutinefunction(tool_func):
                    tool_result = await tool_func(**result.tool_parameters)
                else:
                    tool_result = tool_func(**result.tool_parameters)
                
                # Record execution
                self.execution_history.append({
                    'action': action,
                    'tool': tool_name,
                    'parameters': result.tool_parameters,
                    'result': tool_result,
                    'success': True
                })
                
                return {
                    'success': True,
                    'tool_used': tool_name,
                    'result': tool_result,
                    'parameters': result.tool_parameters
                }
            except Exception as e:
                return {
                    'success': False,
                    'error': str(e),
                    'tool': tool_name
                }
        else:
            return {
                'success': False,
                'error': f'Tool {tool_name} not found'
            }


# ============================================================================
# DEMONSTRATION FUNCTIONS
# ============================================================================

async def demo_explain():
    """Demonstrate real explanation with LLM."""
    print("\n" + "="*60)
    print("EXPLAIN MODULE - Real LLM Reasoning")
    print("="*60)
    
    explainer = RealExplainModule()
    
    result = await explainer.explain(
        task="Deploy a Python web application to production",
        context={"framework": "FastAPI", "cloud": "AWS"},
        max_steps=5
    )
    
    print(f"\nTask: Deploy a FastAPI app to AWS")
    print(f"\nPrerequisites:")
    for prereq in result.prerequisites:
        print(f"  - {prereq}")
    
    print(f"\nSteps:")
    for step in result.steps:
        print(f"\n  {step.get('step', 'Step')}: {step.get('description', '')}")
        print(f"    Why: {step.get('reasoning', '')}")
    
    print(f"\nExpected Outcome: {result.expected_outcome}")


async def demo_retry():
    """Demonstrate real retry with potential failures."""
    print("\n" + "="*60)
    print("RETRY MODULE - Real API Retry Logic")
    print("="*60)
    
    retrier = RealRetryModule(max_attempts=3, base_delay=0.5)
    
    # This might actually fail and retry with rate limits
    result = await retrier.execute_with_retry(
        "Generate a random UUID and explain what it's for"
    )
    
    if result['success']:
        print(f"\nSuccess after {result['attempts']} attempt(s)")
        print(f"Response: {result['response']}")
        print(f"Total time: {result['total_time']:.2f}s")
    else:
        print(f"\nFailed after {result['attempts']} attempts")
        print(f"Error: {result['error']}")
        print("History:", result['history'])


async def demo_refine():
    """Demonstrate real content refinement."""
    print("\n" + "="*60)
    print("REFINE MODULE - Real Content Improvement")
    print("="*60)
    
    refiner = RealRefineModule(max_iterations=3)
    
    initial_text = "the code dont work good and has bugs that makes it crash sometimes when u use it"
    
    print(f"Initial text: {initial_text}")
    
    result = await refiner.refine(
        content=initial_text,
        target_criteria={
            "grammar": "professional",
            "clarity": "high",
            "technical_accuracy": "precise"
        }
    )
    
    print(f"\nFinal text: {result['final_content']}")
    print(f"\nIterations: {result['iterations']}")
    print(f"Quality improvement: +{result['quality_improvement']:.0%}")
    
    for hist in result['history']:
        print(f"\n  Iteration {hist['iteration']} (score: {hist['quality_score']:.2f}):")
        for change in hist['changes'][:2]:  # Show first 2 changes
            print(f"    - {change}")


async def demo_learn():
    """Demonstrate real few-shot learning."""
    print("\n" + "="*60)
    print("LEARN MODULE - Real Few-Shot Learning")
    print("="*60)
    
    learner = RealLearnModule()
    
    # Add real examples
    learner.add_example(
        {'language': 'Python', 'type': 'interpreted', 'typing': 'dynamic'},
        'scripting'
    )
    learner.add_example(
        {'language': 'C++', 'type': 'compiled', 'typing': 'static'},
        'systems'
    )
    learner.add_example(
        {'language': 'JavaScript', 'type': 'interpreted', 'typing': 'dynamic'},
        'web'
    )
    learner.add_example(
        {'language': 'Rust', 'type': 'compiled', 'typing': 'static'},
        'systems'
    )
    
    # Make prediction
    result = await learner.predict({
        'language': 'Go',
        'type': 'compiled',
        'typing': 'static'
    })
    
    print(f"\nPredicting category for Go (compiled, static)")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.0%}")
    print(f"Reasoning: {result['reasoning']}")
    print(f"\nBased on examples:")
    for ex in result.get('based_on_examples', []):
        print(f"  - {ex['input']['language']}: {ex['output']}")


async def demo_act():
    """Demonstrate real tool execution."""
    print("\n" + "="*60)
    print("ACT MODULE - Real Tool Execution")
    print("="*60)
    
    actor = RealActModule()
    
    # Register real Python functions as tools
    import hashlib
    import json
    
    def calculate_hash(text: str, algorithm: str = 'sha256') -> str:
        """Calculate hash of text."""
        h = hashlib.new(algorithm)
        h.update(text.encode())
        return h.hexdigest()
    
    def parse_json(json_string: str) -> dict:
        """Parse JSON string to dictionary."""
        return json.loads(json_string)
    
    def format_number(value: float, decimals: int = 2) -> str:
        """Format number with specified decimal places."""
        return f"{value:.{decimals}f}"
    
    actor.register_tool('hash', calculate_hash, 'Calculate cryptographic hash of text')
    actor.register_tool('json', parse_json, 'Parse JSON string to dictionary')
    actor.register_tool('format', format_number, 'Format number with decimal places')
    
    # Execute actions
    actions = [
        ("Calculate SHA256 of 'hello world'", {'text': 'hello world'}),
        ("Parse this JSON: {\"name\": \"test\", \"value\": 123}", {'json_string': '{"name": "test", "value": 123}'}),
        ("Format pi to 5 decimal places", {'value': 3.14159265359, 'decimals': 5})
    ]
    
    for action, params in actions:
        print(f"\nAction: {action}")
        result = await actor.execute_action(action, **params)
        if result['success']:
            print(f"  Tool used: {result['tool_used']}")
            print(f"  Parameters: {result['parameters']}")
            print(f"  Result: {result['result']}")
        else:
            print(f"  Error: {result['error']}")


async def main():
    """Run all demonstrations."""
    print("\nLOGILLM V3 - INTEGRATED MODULE DEMONSTRATIONS")
    print("Real LLM integration with module patterns")
    print("="*60)
    
    # Check for API keys
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print("\nERROR: No API key found!")
        print("Set one of these environment variables:")
        print("  export OPENAI_API_KEY='your-key'")
        print("  export ANTHROPIC_API_KEY='your-key'")
        return
    
    # Run demonstrations
    try:
        await demo_explain()
        await demo_retry()
        await demo_refine()
        await demo_learn()
        await demo_act()
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Demonstrations complete - all using real LLM calls")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())