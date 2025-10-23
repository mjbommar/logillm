# Test Specifications for Module Types

## Overview
Test specifications for the 6 module types in LogiLLM v5:
1. Predict
2. ChainOfThought
3. ReAct
4. Retry
5. Refine
6. Program

## 1. Predict Module

### Core Functionality
- Basic LLM predictions with signature I/O
- Few-shot learning support
- Inherits all base module capabilities

### Test Cases
1. **Basic Prediction**
   - Input: Simple signature with text input
   - Expected: Correct output matching signature
   - Validation: Output type and content

2. **Few-Shot Learning**
   - Input: Signature with examples
   - Expected: Model uses examples for better predictions
   - Validation: Output follows example patterns

3. **Multi-field Output**
   - Input: Signature with multiple output fields
   - Expected: All fields populated correctly
   - Validation: Each field matches its type

4. **Error Handling**
   - Input: Invalid inputs
   - Expected: Proper error messages
   - Validation: No crashes, clear errors

## 2. ChainOfThought Module

### Core Functionality
- Adds reasoning field to signatures
- Step-by-step thinking before answer
- Improves reasoning quality

### Test Cases
1. **Math Problem with Reasoning**
   - Input: Math word problem
   - Expected: Step-by-step solution then answer
   - Validation: Reasoning field contains steps, answer is correct

2. **Logic Puzzle**
   - Input: Logic puzzle requiring deduction
   - Expected: Clear reasoning chain
   - Validation: Each reasoning step follows logically

3. **Custom Reasoning Field Name**
   - Input: Specify custom field name
   - Expected: Uses custom field name
   - Validation: Field name matches specification

4. **Reasoning Quality**
   - Input: Complex problem
   - Expected: Detailed reasoning
   - Validation: Reasoning actually explains answer

## 3. ReAct Module

### Core Functionality
- Tool-using agent
- Reasoning before actions
- Multiple tool calls in sequence

### Test Cases
1. **Single Tool Use**
   - Input: Task requiring one tool
   - Expected: Calls tool correctly
   - Validation: Tool called with right params

2. **Multi-Tool Workflow**
   - Input: Task requiring multiple tools
   - Expected: Calls tools in sequence
   - Validation: Correct tool order and params

3. **Tool Error Handling**
   - Input: Tool that fails
   - Expected: Graceful recovery
   - Validation: Retries or alternative approach

4. **Max Iterations Limit**
   - Input: Complex task
   - Expected: Stops at max iterations
   - Validation: Doesn't exceed limit

## 4. Retry Module

### Core Functionality
- Wraps other modules with retry logic
- Exponential backoff
- Error classification

### Test Cases
1. **Successful Retry**
   - Input: Module that fails then succeeds
   - Expected: Retries and returns success
   - Validation: Correct number of attempts

2. **Exponential Backoff**
   - Input: Multiple failures
   - Expected: Increasing wait times
   - Validation: Wait times follow pattern

3. **Max Retries Exceeded**
   - Input: Always failing module
   - Expected: Stops after max attempts
   - Validation: Returns final error

4. **Non-Retryable Errors**
   - Input: Fatal error type
   - Expected: Doesn't retry
   - Validation: Fails immediately

## 5. Refine Module

### Core Functionality
- Iterative improvement
- Quality assessment
- Feedback loops

### Test Cases
1. **Basic Refinement**
   - Input: Initial draft text
   - Expected: Improved version
   - Validation: Quality increases

2. **Quality Threshold Met**
   - Input: Already good content
   - Expected: Stops refining early
   - Validation: Doesn't over-refine

3. **Max Iterations**
   - Input: Content needing many improvements
   - Expected: Stops at max iterations
   - Validation: Respects iteration limit

4. **Custom Quality Metrics**
   - Input: Specify quality criteria
   - Expected: Uses custom metrics
   - Validation: Evaluates based on criteria

## 6. Program Module

### Core Functionality
- Multi-step workflows
- State passing between steps
- Conditional execution

### Test Cases
1. **Sequential Steps**
   - Input: Multi-step task
   - Expected: Executes steps in order
   - Validation: Each step gets previous output

2. **Conditional Branching**
   - Input: Task with conditions
   - Expected: Follows correct branch
   - Validation: Skips irrelevant steps

3. **State Management**
   - Input: Steps needing shared state
   - Expected: State passed correctly
   - Validation: Later steps access earlier data

4. **Error in Middle Step**
   - Input: Step that fails
   - Expected: Handles gracefully
   - Validation: Either retries or stops appropriately

## Integration Tests

### Cross-Module Composition
1. **ChainOfThought + Retry**
   - Retry a reasoning module
   - Validate both features work together

2. **ReAct + Refine**
   - Refine tool-using agent output
   - Validate tools called during refinement

3. **Program with Mixed Modules**
   - Program using different module types
   - Validate state passing and execution

### Real Model Tests
- Test with OpenAI (gpt-5-mini)
- Test with Anthropic (claude-sonnet-4-20250514)
- Test with Google (google-gla:gemini-2.5-flash)
- Verify consistency across providers

## Performance Requirements
- Module overhead < 50ms
- Streaming support where applicable
- Memory efficient for long conversations
- Concurrent execution support