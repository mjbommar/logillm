# LogiLLM v5 - Redesign Based on Pydantic AI

> **🚧 Active Redesign in Progress** - This is a complete rewrite of LogiLLM based on the latest Pydantic AI architecture

## Project Overview

LogiLLM is a Python framework for programming language models with structured inputs and outputs, built for production use. This v5 redesign combines:

- **LogiLLM's Philosophy**: Structured I/O, hybrid optimization, production-first design
- **Pydantic AI's Architecture**: Modern agent framework, graph-based execution, type safety

## Why This Redesign?

### What LogiLLM Did Well (v1-v4)

1. **Hybrid Optimization** - Unique capability to optimize both prompts AND hyperparameters simultaneously
2. **Signature Syntax** - Intuitive "input -> output" specifications
3. **Comprehensive Optimizers** - 15+ optimization strategies including SIMBA, MIPROv2, COPRO
4. **Production Features** - JSONL logging, persistence, zero-dependency core

### What Pydantic AI Brings

1. **Modern Agent Architecture** - Generic agents with dependency injection `Agent[DepsT, OutputT]`
2. **Graph-Based Execution** - State machine approach for complex workflows
3. **Industry Standards** - MCP (Model Context Protocol), A2A (Agent-to-Agent), AG-UI
4. **Durable Execution** - Handle long-running workflows with reliability
5. **Native Observability** - OpenTelemetry integration, Pydantic Logfire support

## Architecture Vision

```
┌─────────────────────────────────────────────────┐
│           User Application Layer                 │
│  (Type-safe agents with structured I/O)         │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│              Agent System                        │
│  (Pydantic AI's Agent[DepsT, OutputT])          │
│  - Dependency injection via RunContext           │
│  - Tool registration and management              │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│           Signature & Schema Layer               │
│  (LogiLLM's intuitive syntax + Pydantic v2)     │
│  - "input -> output" parsing                     │
│  - Field validation and types                    │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│           Optimization Framework                 │
│  (LogiLLM's hybrid optimization suite)           │
│  - Prompt + hyperparameter optimization          │
│  - Bootstrap, SIMBA, MIPROv2, etc.               │
└─────────────────────┬───────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────┐
│            Provider Layer                        │
│  (Unified model interface)                       │
│  - OpenAI, Anthropic, Google, etc.               │
│  - Streaming, retries, error handling            │
└──────────────────────────────────────────────────┘
```

## Project Structure

```
.
├── reference/                  # Reference implementations
│   ├── pydantic-ai/           # Latest Pydantic AI source
│   └── dspy/                  # DSPy for comparison
│
├── old/                       # Previous LogiLLM versions
│   ├── v1/                    # Early prototypes
│   ├── v2/                    # Core architecture
│   ├── v3/                    # Optimizer refinement
│   └── v4/                    # Most complete version
│
├── logillm/                   # New v5 implementation (to be created)
│   ├── agent/                 # Agent system (based on Pydantic AI)
│   ├── signatures/            # Signature parsing and validation
│   ├── optimizers/            # Hybrid optimization framework
│   ├── providers/             # LLM provider integrations
│   └── tools/                 # Tool system and MCP support
│
├── tests/                     # Comprehensive test suite
├── examples/                  # Working examples
└── docs/                      # Documentation
```

## Key Features (Planned)

### From LogiLLM Heritage

- ✅ Intuitive signature syntax: `"text -> sentiment: str"`
- ✅ Hybrid optimization (prompts + hyperparameters)
- ✅ Comprehensive optimizer suite (15+ strategies)
- ✅ JSONL logging for reproducibility
- ✅ Built-in persistence

### From Pydantic AI

- ✅ Type-safe agents with dependency injection
- ✅ Graph-based execution for complex workflows
- ✅ MCP (Model Context Protocol) support
- ✅ Durable execution for reliability
- ✅ Native streaming with validation
- ✅ OpenTelemetry observability

### New in v5

- 🎯 Unified agent + optimization framework
- 🎯 Seamless provider switching
- 🎯 Production-grade error handling
- 🎯 Comprehensive type safety
- 🎯 Modern Python (3.10+) throughout

## Quick Example (Target API)

```python
from logillm import Agent, Signature, optimize

# Define what you want with LogiLLM's signature syntax
class SentimentAnalysis(Signature):
    """Analyze sentiment of customer feedback"""
    text: str -> sentiment: str, confidence: float, issues: list[str]

# Create a type-safe agent (Pydantic AI style)
agent = Agent(
    signature=SentimentAnalysis,
    model="openai:gpt-4",
    instructions="Be precise and identify specific issues"
)

# Use it
result = await agent.run(text="The product broke after one day of use")
print(result.sentiment)    # "negative"
print(result.confidence)   # 0.95
print(result.issues)       # ["product durability", "quality control"]

# Optimize with training data (LogiLLM's strength)
from logillm.optimizers import HybridOptimizer

training_data = [...]  # Your labeled examples
optimized_agent = await optimize(
    agent=agent,
    data=training_data,
    strategy="hybrid"  # Optimizes prompts + hyperparameters
)

# Save for production
optimized_agent.save("sentiment_model.json")
```

## Development Status

### ✅ Completed
- Project structure analysis
- Reference implementation review
- Architecture planning
- Context module for CLAUDE.md

### 🔄 In Progress
- Core agent system design
- Signature parser implementation
- Provider integration planning

### 📋 TODO
- [ ] Implement core agent system
- [ ] Port signature parsing from v4
- [ ] Integrate provider layer
- [ ] Port optimization framework
- [ ] Add MCP support
- [ ] Implement durable execution
- [ ] Create comprehensive tests
- [ ] Write documentation

## Getting Started (Development)

```bash
# Clone the repository
git clone <repository>
cd logillm

# Set up Python environment (3.10+)
uv python pin 3.10
uv venv
uv sync

# Run tests (when available)
uvx pytest tests/

# Check types
uvx ty check

# Format code
uvx ruff format .
```

## Contributing

This is an active redesign project. Key areas for contribution:

1. **Architecture Review** - Feedback on design decisions
2. **Optimizer Porting** - Help port optimizers from v4
3. **Provider Integration** - Add new LLM providers
4. **Testing** - Comprehensive test coverage
5. **Documentation** - Examples and tutorials

## References

- [Pydantic AI](https://github.com/pydantic/pydantic-ai) - Modern agent framework
- [LogiLLM v4](old/v4/) - Previous version with optimization suite
- [DSPy](reference/dspy/) - Original inspiration

## License

[To be determined based on project requirements]

---

**Note**: This is an active redesign. The API and structure are subject to change as we combine the best of LogiLLM and Pydantic AI.