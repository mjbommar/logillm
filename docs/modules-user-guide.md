# LogiLLM v5 Modules - User Guide

## Quick Start

LogiLLM modules provide powerful, production-ready AI capabilities with minimal setup.

### Installation

```bash
# Install LogiLLM
uv add logillm

# Set API keys
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
export GOOGLE_API_KEY="your-key"
```

### Your First Module

```python
from logillm.core.modules import LogiLLMModule

# Create a simple Q&A module
qa = LogiLLMModule(
    signature="question: str -> answer: str",
    model="openai:gpt-5-mini"
)

# Use it
answer = await qa.acall(question="What is the capital of France?")
print(answer)  # "Paris"
```

## Module Types

### Predict - Simple Predictions

Best for: Classification, extraction, simple transformations

```python
from logillm.core.modules import Predict

# Sentiment analysis
sentiment = Predict(
    signature="text: str -> sentiment: str, confidence: float",
    model="openai:gpt-5-mini"
)

result = await sentiment.acall(
    text="I love this product! It's amazing!"
)
print(f"Sentiment: {result.sentiment}")  # "positive"
print(f"Confidence: {result.confidence}")  # 0.95
```

### ChainOfThought - Step-by-Step Reasoning

Best for: Math problems, complex analysis, multi-step tasks

```python
from logillm.core.modules import ChainOfThought

# Math problem solver
math_solver = ChainOfThought(
    signature="problem: str -> solution: float, steps: list[str]",
    model="openai:gpt-5-mini"
)

result = await math_solver.acall(
    problem="If I have 15 apples and give away 7, how many do I have?"
)
print(f"Solution: {result.solution}")  # 8.0
print(f"Steps: {result.steps}")  # ["Started with 15 apples", "Gave away 7", "15 - 7 = 8"]
```

### ReAct - Reasoning with Actions

Best for: Research tasks, data gathering, tool usage

```python
from logillm.core.modules import ReAct

# Research assistant
researcher = ReAct(
    signature="query: str -> answer: str, sources: list[str]",
    model="anthropic:claude-sonnet-4-20250514"
)

# Add search capability
@researcher.tool
async def search_web(query: str) -> list[str]:
    """Search for information."""
    # Your search implementation
    return ["Result 1", "Result 2"]

result = await researcher.acall(
    query="What are the latest AI developments?"
)
```

### Retry - Automatic Error Recovery

Best for: Unreliable operations, network calls, critical tasks

```python
from logillm.core.modules import Retry

# Robust API caller
api_caller = Retry(
    signature="request: str -> response: str",
    model="openai:gpt-5-mini",
    max_retries=3
)

# Will automatically retry on failures
response = await api_caller.acall(
    request="Process this important data"
)
```

### Refine - Iterative Improvement

Best for: Content generation, optimization, quality improvement

```python
from logillm.core.modules import Refine

# Content improver
writer = Refine(
    signature="draft: str -> improved: str, changes: list[str]",
    model="anthropic:claude-sonnet-4-20250514"
)

result = await writer.acall(
    draft="The cat sat on mat."
)
print(result.improved)  # "The sleek gray cat curled up contentedly on the worn welcome mat."
print(result.changes)  # ["Added descriptive adjectives", "Improved verb choice", ...]
```

### Program - Structured Execution

Best for: Data extraction, form processing, structured outputs

```python
from logillm.core.modules import Program
from pydantic import BaseModel

class ExtractedData(BaseModel):
    name: str
    age: int
    email: str

# Data extractor
extractor = Program(
    signature="text: str -> data: ExtractedData",
    model="openai:gpt-5-mini"
)

result = await extractor.acall(
    text="John Doe, 30 years old, contact: john@example.com"
)
print(result.data.name)  # "John Doe"
print(result.data.age)   # 30
print(result.data.email) # "john@example.com"
```

## Processing Multiple Inputs

### Batch Processing

Process multiple inputs efficiently:

```python
module = LogiLLMModule(
    signature="text: str -> summary: str",
    model="openai:gpt-5-mini"
)

# Process multiple documents
documents = [
    {"text": "First document content..."},
    {"text": "Second document content..."},
    {"text": "Third document content..."}
]

summaries = await module.batch_process(documents)
for i, summary in enumerate(summaries):
    print(f"Document {i+1}: {summary}")
```

### Parallel Processing

Process with concurrency control:

```python
# Process 100 items, 5 at a time
items = [{"text": f"Item {i}"} for i in range(100)]

results = await module.parallel_process(
    items,
    max_concurrency=5  # Limit to 5 concurrent calls
)
```

### Multiple Completions

Get multiple variations:

```python
# Get 3 different summaries
module.n = 3
summaries = await module.acall(text="Long document...")
# Returns list of 3 different summaries
```

## Adding Tools/Functions

Extend modules with custom functionality:

```python
from logillm.core.modules import LogiLLMModule

module = LogiLLMModule(
    signature="query: str -> result: str",
    model="openai:gpt-5-mini"
)

# Add a calculation tool
@module.tool
def calculate(expression: str) -> float:
    """Calculate a mathematical expression."""
    # Safe evaluation
    allowed = set("0123456789+-*/(). ")
    if all(c in allowed for c in expression):
        return float(eval(expression))
    return 0.0

# Add an async tool
@module.tool
async def fetch_weather(city: str) -> dict:
    """Get weather for a city."""
    # Your weather API call
    return {"temp": 72, "condition": "sunny"}

# Module will automatically use tools when needed
result = await module.acall(query="What's 5 times 8?")
# Module uses calculate tool internally
```

## Monitoring and Costs

### Track Token Usage and Costs

```python
module = LogiLLMModule(
    signature="text: str -> summary: str",
    model="openai:gpt-5-mini",
    enable_observability=True
)

# Process some text
await module.acall(text="Long document...")

# Check metrics
metrics = module.get_observability_metrics()
print(f"Tokens used: {metrics['total_tokens']}")
print(f"Cost: ${metrics['total_cost']:.4f}")
print(f"Latency: {metrics['last_latency']:.2f}s")
print(f"Requests: {metrics['total_calls']}")
```

### Export Metrics

```python
# Export to JSONL for analysis
module.export_metrics_jsonl("metrics.jsonl")

# Get aggregated stats
stats = module.get_metrics_aggregation(window_minutes=60)
print(f"Hourly cost: ${stats['total_cost']:.2f}")
print(f"Avg latency: {stats['avg_latency']:.2f}s")
```

## Configuration

### Set Model Parameters

```python
module = LogiLLMModule(
    signature="text: str -> creative_text: str",
    model="openai:gpt-5-mini"
)

# Adjust creativity
module.set_parameter("temperature", 0.9)  # More creative
module.set_parameter("max_tokens", 500)   # Limit length
module.set_parameter("top_p", 0.95)       # Nucleus sampling

# Add instructions
module.set_parameter(
    "instruction",
    "Be creative and use vivid imagery"
)
```

### Provider Selection

```python
# OpenAI models
module = LogiLLMModule(signature="...", model="openai:gpt-5-mini")
module = LogiLLMModule(signature="...", model="openai:gpt-5")

# Anthropic models
module = LogiLLMModule(signature="...", model="anthropic:claude-sonnet-4-20250514")
module = LogiLLMModule(signature="...", model="anthropic:claude-opus-4-20250514")

# Google models
module = LogiLLMModule(signature="...", model="google-gla:gemini-2.5-flash")
module = LogiLLMModule(signature="...", model="google-gla:gemini-2.5-pro")
```

## Error Handling

### Configure Resilience

```python
from logillm.core.modules import ResilienceConfig

config = ResilienceConfig(
    max_retries=3,              # Retry up to 3 times
    retry_base_delay=1.0,       # Start with 1 second delay
    retry_strategy="exponential", # Exponential backoff
    circuit_breaker_enabled=True, # Stop after repeated failures
    circuit_breaker_threshold=5   # Trip after 5 failures
)

module = LogiLLMModule(
    signature="text: str -> output: str",
    model="openai:gpt-5-mini",
    enable_resilience=True,
    resilience_config=config
)
```

## Real-World Examples

### Customer Support Bot

```python
from logillm.core.modules import ChainOfThought

support_bot = ChainOfThought(
    signature="""
        customer_message: str ->
        response: str,
        sentiment: str,
        escalate: bool,
        category: str
    """,
    model="openai:gpt-5-mini"
)

# Add knowledge base search
@support_bot.tool
def search_kb(query: str) -> list[str]:
    """Search knowledge base."""
    # Your KB search
    return ["Article about refunds", "Return policy"]

support_bot.set_parameter(
    "instruction",
    "Be helpful and empathetic. Escalate if customer is very upset."
)

result = await support_bot.acall(
    customer_message="I want to return this broken product!"
)

if result.escalate:
    print("Escalating to human agent...")
else:
    print(f"Response: {result.response}")
```

### Content Moderator

```python
from logillm.core.modules import Predict

moderator = Predict(
    signature="""
        content: str ->
        safe: bool,
        categories: list[str],
        confidence: float,
        explanation: str
    """,
    model="openai:gpt-5-mini",
    enable_observability=True
)

moderator.set_parameter("temperature", 0)  # Deterministic
moderator.set_parameter(
    "instruction",
    "Check for hate speech, violence, and inappropriate content"
)

result = await moderator.acall(content="User message here...")

if not result.safe:
    print(f"Blocked: {result.categories}")
    print(f"Reason: {result.explanation}")
```

### Data Pipeline

```python
from logillm.core.modules import Program
from pydantic import BaseModel
from typing import List

class Product(BaseModel):
    name: str
    price: float
    category: str
    in_stock: bool

# Extract product data
extractor = Program(
    signature="html: str -> products: List[Product]",
    model="openai:gpt-5-mini"
)

# Process in batches
html_pages = load_html_pages()  # Your data source

products = await extractor.parallel_process(
    [{"html": page} for page in html_pages],
    max_concurrency=10
)

# Export results
for product_list in products:
    for product in product_list.products:
        save_to_database(product)
```

## Performance Tips

1. **Choose the Right Model**
   - Use smaller models (mini/flash) for simple tasks
   - Use larger models only when needed
   - Consider cost vs quality tradeoffs

2. **Optimize Token Usage**
   - Set max_tokens appropriately
   - Use clear, concise prompts
   - Remove unnecessary output fields

3. **Use Caching**
   - Cache repeated queries
   - Store commonly accessed results
   - Implement TTL for time-sensitive data

4. **Batch and Parallelize**
   - Process multiple items together
   - Use parallel_process for large datasets
   - Control concurrency to avoid rate limits

5. **Monitor Costs**
   - Enable observability
   - Set budget alerts
   - Review metrics regularly
   - Optimize expensive operations

## Troubleshooting

### Module returns unexpected results
- Check your signature format
- Verify instruction parameters
- Try different temperature settings
- Use more specific output types

### High costs
- Monitor token usage with observability
- Use smaller models when possible
- Reduce max_tokens
- Cache repeated queries

### Slow performance
- Use parallel processing
- Enable streaming for long outputs
- Choose appropriate model size
- Check network connectivity

### Tool not being used
- Ensure tool has clear docstring
- Check tool returns expected type
- Verify tool is properly registered
- Test tool function separately

## Next Steps

- Explore [example modules](../tests/agents/example_modules.py) for more patterns
- Read the [developer guide](modules-developer-guide.md) to create custom modules
- Check [API reference](api-reference.md) for detailed documentation
- Join our community for support and updates