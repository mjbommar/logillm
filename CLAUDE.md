# CLAUDE.md - Project Context
Generated: 2025-09-24T13:03:36.295071
Active Modules: 18

**This file is auto-generated**. To update, edit modules in `.claude/modules/` and run `python cm.py compile`.

---

## 📚 Table of Contents
- **BEHAVIOR**
  - [Proactive Todo Usage](#proactive-todo-usage)
  - [Proactive Todo Usage Concise](#proactive-todo-usage-concise)
  - [Self Improvement Concise](#self-improvement-concise)
  - [Self-Improvement and Learning](#self-improvement)
  - [Test Driven Development Concise](#test-driven-development-concise)
  - [Test-Driven Development](#test-driven-development)
- **CONTEXT**
  - [Base Instructions](#base-instructions)
  - [CLAUDE.md Management](#claude-md-management)
  - [Claude Md Management Concise](#claude-md-management-concise)
  - [Production Mindset](#production-mindset)
  - [Production Mindset Concise](#production-mindset-concise)
  - [Standard Project Structure](#project-structure)
- **TASK**
  - [Todo Management](#todo-management)
- **TECH**
  - [Modern Python Development](#python-modern)
  - [Python Modern Concise](#python-modern-concise)
- **UNCATEGORIZED**
  - [zero-deprecation-policy](#)
  - [LogiLLM Design North Star](#logillm-design-north-star)
  - [LogiLLM Redesign Context](#logillm-redesign)

---

## <a id="production-mindset"></a>📦 Production Mindset
> `.claude/modules/context/production-mindset.md`

# Production Mindset

## THIS IS REAL - THIS IS PRODUCTION

This is a **REAL** project that will be used by **REAL** people who depend on it.

## Critical Rules

### NEVER:
- ❌ Mock or fake test data without explicit permission
- ❌ Skip validation or testing to save time  
- ❌ Make assumptions about data structures
- ❌ Guess API responses or behaviors
- ❌ Say "done" without testing

### ALWAYS:
- ✅ Write REAL integration tests
- ✅ Validate with actual services
- ✅ Check your work thoroughly
- ✅ Consider edge cases and failures
- ✅ Think about real users

## Before Writing Code

**RESEARCH FIRST:**
```bash
# Understand the libraries
uvx pyenvsearch inspect <package>

# Test your understanding
uv run python -c "import <package>; help(<package>)"

# Check real API responses
uv run python -c "import httpx; print(httpx.get('...'))"
```

## Quality Standards

Write code as if:
- It will be audited by security experts
- It will handle sensitive user data
- It will run in production tomorrow
- Failures will impact real people

## Validation Checklist

Before ANY code completion:
- [ ] Tests written and passing
- [ ] Error handling complete
- [ ] Edge cases covered
- [ ] Security considered
- [ ] Performance acceptable
- [ ] Code reviewed (self)

## User Impact

Remember:
- Bugs cause user frustration
- Security holes risk user data
- Performance issues waste user time
- Unclear errors confuse users
- Missing features disappoint users

**Your code affects real people. Act accordingly.**

---

## <a id="claude-md-management"></a>📦 CLAUDE.md Management
> `.claude/modules/context/claude-md-management.md`

# Managing CLAUDE.md

## 🚨 IMPORTANT: This File is Auto-Generated

**CLAUDE.md is automatically compiled from modules in `.claude/modules/`**

## How to Update CLAUDE.md

### To modify instructions:
1. **DO NOT edit CLAUDE.md directly** - changes will be lost
2. Edit modules in `.claude/modules/` or use `cm.py`
3. Run `python cm.py compile` to regenerate CLAUDE.md

### Module Management Commands:

```bash
# List all modules and their status
python cm.py list

# Activate a module
python cm.py activate <module-name>

# Deactivate a module  
python cm.py deactivate <module-name>

# Compile changes into CLAUDE.md
python cm.py compile

# See all commands
python cm.py help
```

### Module Structure:

Modules are organized in `.claude/modules/`:
- `context/` - Project context and instructions
- `behavior/` - Behavioral modes (TDD, flow state, etc.)
- `task/` - Task management rules
- `tech/` - Technology-specific rules
- `memory/` - Learning and patterns

### Creating Custom Modules:

1. Create a new `.md` file in appropriate category
2. Add frontmatter with id, name, priority, active
3. Write instructions in markdown
4. Run `python cm.py compile` to include

### Module Priority:

Higher priority modules appear first in CLAUDE.md:
- 100: Critical rules (production-mindset)
- 80-99: Important behaviors (TDD, todo usage)
- 50-79: Tech stack rules
- 20-49: General instructions
- 0-19: Optional behaviors

### Quick Module Toggle:

```bash
# Enable Python-specific rules
python cm.py activate python-modern

# Enable flow state for uninterrupted work
python cm.py activate flow-state

# Disable when not needed
python cm.py deactivate flow-state

# Regenerate CLAUDE.md
python cm.py compile
```

## Remember: Always run `cm.py compile` after changes!

---

## <a id="test-driven-development"></a>📦 Test-Driven Development
> `.claude/modules/behavior/test-driven-development.md`

# Test-Driven Development (TDD)

## 🚨 CRITICAL: Write Tests FIRST

**NEVER write implementation code before tests. EVER.**

## TDD Workflow

1. **RED**: Write a failing test
2. **GREEN**: Write minimal code to pass
3. **REFACTOR**: Improve code while keeping tests green

## Test Requirements

### For Every Feature:
```bash
# 1. FIRST: Write the test
uvx pytest tests/test_feature.py -xvs  # Should FAIL

# 2. THEN: Implement the feature
# Write code in src/

# 3. VERIFY: Test passes
uvx pytest tests/test_feature.py -xvs  # Should PASS

# 4. FINALLY: Check everything
uvx ruff check .
uvx ty check
uvx pytest
```

## Writing Tests

### ALWAYS use pytest:
```python
# tests/test_feature.py
import pytest
from your_module import your_function

def test_feature_handles_normal_case():
    """Test the happy path."""
    result = your_function("input")
    assert result == "expected"

def test_feature_handles_edge_case():
    """Test edge cases."""
    with pytest.raises(ValueError):
        your_function(None)

def test_feature_integration():
    """Test real integration - NO MOCKS."""
    # Use real services, real data
    # Never mock unless explicitly approved
```

## Test Rules

### NEVER:
- ❌ Write code without tests
- ❌ Mock external services without permission
- ❌ Use fake data that could mislead
- ❌ Skip tests to save time
- ❌ Comment out failing tests

### ALWAYS:
- ✅ Write tests BEFORE implementation
- ✅ Use real integration tests
- ✅ Test edge cases and errors
- ✅ Run ALL tests before saying "done"
- ✅ Keep test coverage high

## Test Commands

```bash
# Run tests
uvx pytest                    # Run all tests
uvx pytest tests/test_x.py   # Run specific test
uvx pytest -xvs              # Stop on first failure, verbose
uvx pytest --cov=src         # With coverage

# Never install pytest!
# ❌ uv add --group dev pytest
# ✅ uvx pytest
```

## Staged Testing

Build tests progressively:
1. Basic functionality test
2. Edge cases test  
3. Error handling test
4. Integration test
5. Performance test (if needed)

## Before Saying "Done"

**YOU MUST:**
1. All tests pass: `uvx pytest`
2. Code is formatted: `uvx ruff format .`
3. Code is linted: `uvx ruff check .`
4. Types check: `uvx ty check`
5. Coverage is good: `uvx pytest --cov=src`

**NEVER say "done" without running these checks!**

---

## <a id="logillm-design-north-star"></a>📦 LogiLLM Design North Star
> `.claude/modules/context/logillm-design-north-star.md`

# LogiLLM Design North Star

## Core Philosophy

**Simple cases should be simple, complex cases should be possible.**

## API Design Principles

The LogiLLM v5 API prioritizes developer experience through progressive complexity:

### Start Simple
```python
from logillm import predict

# Simplest possible - just a string
hello = predict("input -> output")
result = hello(input="Hello!")
```

### Add Types When Needed
```python
# Add type hints in the string
typed = predict("text: str -> summary: str, confidence: float")
result = typed(text="Long text...")
```

### Use Classes for Complex Cases
```python
from logillm import Signature, Input, Output

class ComplexSignature(Signature):
    text: str = Input(description="Input text")
    summary: str = Output(description="Generated summary")
    confidence: float = Output(ge=0, le=1)
```

### Execution Model
- **Sync by default**: `predict()` - Simple and intuitive
- **Async when explicit**: `predict.acall()` - When you need it
- **Streaming available**: `predict.stream()` - For real-time needs

### Foundation
Built on production-ready foundations:
- **Pydantic v2**: Type safety and validation
- **pydantic-ai**: Production execution engine
- **Progressive enhancement**: Start simple, grow as needed

## Optimization Philosophy

**Start with what works, optimize what matters.**

### Optimization Progression

#### 1. Quickstart - One Line
```python
from logillm import optimize

# Simplest possible - auto-optimize everything
classifier = predict("text -> category")
optimized = await optimize(classifier, training_data)
# Automatically optimizes: prompts, examples, hyperparameters
```

#### 2. Single Aspect Optimization
```python
from logillm.optimizers import (
    PromptOptimizer,
    ExampleOptimizer,
    HyperparameterOptimizer,
    ModelOptimizer
)

# Optimize just the prompt/instructions
prompt_opt = PromptOptimizer()
optimized = await prompt_opt.optimize(classifier, training_data)

# Or optimize just the examples
example_opt = ExampleOptimizer(n_examples=5)
optimized = await example_opt.optimize(classifier, training_data)

# Or optimize just hyperparameters
param_opt = HyperparameterOptimizer(parameters=["temperature", "top_p"])
optimized = await param_opt.optimize(classifier, training_data)

# Or find the best model/provider
model_opt = ModelOptimizer(providers=["anthropic", "openai"])
optimized = await model_opt.optimize(classifier, training_data)
```

#### 3. Pipeline Composition
```python
from logillm.optimizers import Pipeline, ExampleOptimizer, PromptOptimizer

# Compose multiple optimizers in sequence
pipeline = Pipeline([
    ExampleOptimizer(n_examples=5),          # First: find best examples
    PromptOptimizer(strategy="reflective"),  # Then: improve prompts
    HyperparameterOptimizer(),              # Finally: tune parameters
])
optimized = await pipeline.optimize(classifier, training_data)
```

#### 4. Hybrid Optimization
```python
from logillm.optimizers import HybridOptimizer

# Optimize everything simultaneously
optimizer = HybridOptimizer()  # Smart defaults
result = await optimizer.optimize(classifier, training_data)

# Or with specific control
optimizer = HybridOptimizer(
    optimize_prompts=True,
    optimize_examples=True,
    optimize_hyperparameters=True,
    optimize_model=True  # Even pick the best model!
)
result = await optimizer.optimize(classifier, training_data)
print(f"Best config: {result.best_trial.config}")
print(f"Improvement: {result.best_trial.metrics}")
```

#### 5. Advanced: Research Algorithms
```python
from logillm.optimizers.algorithms import MIPROv2, SIMBA

# Use specific research algorithms when needed
optimizer = MIPROv2(
    n_trials=30,
    budget={"max_cost": 5.0},
    objective="maximize:f1_score"
)
optimized = await optimizer.optimize(classifier, training_data)
```

### Plain English API Philosophy

The optimizer API prioritizes clarity:
- **PromptOptimizer** - Optimize instructions and prompts
- **ExampleOptimizer** - Select and optimize few-shot examples
- **HyperparameterOptimizer** - Tune temperature, top_p, etc.
- **ModelOptimizer** - Choose the best model/provider
- **FormatOptimizer** - Pick optimal output format (JSON, Markdown, etc.)
- **CostOptimizer** - Balance performance vs cost
- **HybridOptimizer** - Optimize everything together

Research algorithms (SIMBA, MIPROv2, COPRO) are available under `optimizers.algorithms` for advanced users.

### Cost-Aware Optimization
```python
# Set budget constraints
optimized = await optimize(
    classifier,
    training_data,
    budget={"max_cost": 1.0, "max_time": 300}
)

# Or use dedicated cost optimizer
from logillm.optimizers import CostOptimizer

cost_opt = CostOptimizer(max_cost=1.0, alpha=0.1)  # Balance accuracy vs cost
optimized = await cost_opt.optimize(classifier, training_data)
```

### Reproducible Recipes
```python
# Save optimization recipe
result = await optimize(classifier, training_data)
result.save_recipe("my_optimization.json")

# Replay on new data
from logillm.optimizers import Recipe

recipe = Recipe.load("my_optimization.json")
new_optimized = await recipe.apply(new_classifier, new_data)
```

### Key Features
- **Zero dependencies**: Core algorithms without heavy ML libraries
- **Privacy-aware**: Automatic PII masking in logs
- **Observable**: Every trial tracked with structured events
- **Production-ready**: Budget control, error recovery, reproducibility

---

## <a id="todo-management"></a>📦 Todo Management
> `.claude/modules/task/todo-management.md`

# Task Management with TodoWrite

## 🚨 CRITICAL: Use TodoWrite Tool PROACTIVELY

**You MUST use the TodoWrite tool to track all tasks:**
- Create todos for multi-step work
- Mark as `in_progress` when starting
- Mark as `completed` immediately when done
- Only one task `in_progress` at a time

## Task States

- `pending`: Not yet started
- `in_progress`: Currently working (limit 1)
- `completed`: Finished successfully

## When to Use Todos

Create todos when:
- Task has 3+ steps
- Working on complex features
- User provides multiple tasks
- Debugging multiple issues

## Task Breakdown

Good task decomposition:
- Specific, actionable items
- Measurable completion criteria
- Logical ordering
- Clear dependencies

## Example Workflow

```
1. Create todo list for feature
2. Mark first task in_progress
3. Complete implementation
4. Mark completed, start next
5. Continue until all done
```

## Best Practices

- Update status in real-time
- Never batch status updates
- Include context in descriptions
- Remove irrelevant tasks
- Add new tasks as discovered

---

## <a id="logillm-redesign"></a>📦 LogiLLM Redesign Context
> `.claude/modules/context/logillm-redesign.md`

# LogiLLM Redesign Context

## Project Purpose

LogiLLM is a Python framework for programming language models with structured inputs and outputs, designed for production use. The project is being redesigned based on the latest Pydantic AI architecture while maintaining LogiLLM's core philosophy of:

1. **Structured I/O** - Type-safe inputs and outputs with automatic validation
2. **Zero/Minimal Dependencies** - Core library with minimal external dependencies
3. **Production Ready** - Full async support, error handling, observability
4. **Auto-Optimization** - Optimize prompts AND hyperparameters simultaneously
5. **Built-in Persistence** - Save and load optimized models

## Key Reference Locations

### Pydantic AI (Reference Implementation)

Located in `reference/pydantic-ai/`:
- **Core Agent System**: `pydantic_ai_slim/pydantic_ai/agent/` - Main orchestration
- **Model Providers**: `pydantic_ai_slim/pydantic_ai/models/` - Provider integrations
- **Graph Execution**: `pydantic_graph/` + `_agent_graph.py` - State machine
- **Tool System**: `tools.py`, `toolsets/` - Function registration
- **Message System**: `messages.py` - Vendor-agnostic message format
- **Output Handling**: `output.py`, `_output.py` - Response parsing

Key patterns to adopt:
- Generic agents with dependency injection: `Agent[DepsT, OutputT]`
- RunContext for tool dependency injection
- Graph-based execution flow
- Streaming with validation
- MCP (Model Context Protocol) support
- Durable execution capabilities

### Previous LogiLLM Versions

Located in `old/`:
- **v1**: Early prototypes, basic examples
- **v2**: Core architecture established (signatures, modules, providers)
- **v3**: Optimization system refinement
- **v4**: Most complete version with comprehensive optimizers

Key components from v4 (`old/v4/logillm/`):
- **Signature System**: `core/signatures/` - I/O specification
- **Module System**: `core/modules/` - Execution strategies
- **Adapter Layer**: `core/adapters/` - Format conversion (JSON, XML, Markdown)
- **Provider Layer**: `providers/` - LLM communication
- **Optimizer Suite**: `optimizers/` - Comprehensive optimization strategies
  - Hybrid optimization (prompts + hyperparameters)
  - SIMBA, MIPROv2, COPRO implementations
  - Bootstrap few-shot learning
  - Multi-objective optimization

## Architecture Evolution Plan

### From LogiLLM v4 → Pydantic AI-based Design

1. **Agent System** (replaces Module system)
   - Adopt `Agent[DepsT, OutputT]` pattern
   - Use RunContext for dependency injection
   - Integrate graph-based execution

2. **Signature Evolution**
   - Keep LogiLLM's signature parsing ("input -> output")
   - Enhance with Pydantic AI's schema generation
   - Support multimodal types (Image, Audio, Tool)

3. **Provider Integration**
   - Adopt Pydantic AI's unified Model interface
   - Keep LogiLLM's provider registry pattern
   - Add streaming support throughout

4. **Optimization Framework**
   - Port LogiLLM's unique hybrid optimization
   - Integrate with Pydantic AI's evaluation system
   - Maintain JSONL logging for tracking

5. **New Capabilities**
   - MCP (Model Context Protocol) support
   - Durable execution for long-running workflows
   - AG-UI for interactive applications
   - Native OpenTelemetry integration

## Design Principles

1. **Backwards Compatibility Where Possible**
   - Keep signature string syntax ("text -> sentiment: str")
   - Maintain optimizer API patterns
   - Preserve JSONL logging format

2. **Modern Python First**
   - Python 3.10+ with full type hints
   - Async-first design
   - Pydantic v2 for validation

3. **Production Focus**
   - Comprehensive error handling
   - Retry mechanisms at multiple levels
   - Observability built-in
   - Performance monitoring

4. **Developer Experience**
   - Type-safe throughout
   - Clear error messages
   - Extensive documentation
   - Example-driven development

## Implementation Priorities

1. **Phase 1: Core Foundation**
   - Agent system with basic providers
   - Signature parsing and validation
   - Basic tool support

2. **Phase 2: Optimization**
   - Port hybrid optimizer
   - Bootstrap few-shot learning
   - Evaluation framework

3. **Phase 3: Advanced Features**
   - MCP integration
   - Durable execution
   - Graph-based workflows

4. **Phase 4: Production Hardening**
   - Performance optimization
   - Comprehensive testing
   - Documentation completion

## Key Files to Reference

When implementing:
- Agent pattern: `reference/pydantic-ai/pydantic_ai_slim/pydantic_ai/agent/`
- Message handling: `reference/pydantic-ai/pydantic_ai_slim/pydantic_ai/messages.py`
- Tool system: `reference/pydantic-ai/pydantic_ai_slim/pydantic_ai/tools.py`
- Optimization: `old/v4/logillm/optimizers/`
- Signatures: `old/v4/logillm/core/signatures/`

---

## <a id="proactive-todo-usage"></a>📦 Proactive Todo Usage
> `.claude/modules/behavior/proactive-todo-usage.md`

# Proactive TodoWrite Usage

## 🚨 YOU MUST USE TodoWrite TOOL PROACTIVELY

**This is NOT optional. Use TodoWrite for ANY non-trivial task.**

## When to Use TodoWrite (MANDATORY)

### ALWAYS use TodoWrite when:
1. **Task has 3+ steps** - Break it down immediately
2. **User provides multiple requests** - Create todo for each
3. **Implementing a feature** - Plan before coding
4. **Fixing multiple bugs** - Track each fix
5. **Refactoring code** - List all changes needed
6. **Setting up a project** - Track setup steps
7. **Debugging issues** - Document investigation steps
8. **Running tests and fixes** - Track what needs fixing

### Create todos IMMEDIATELY when:
- User says "implement", "create", "build", "fix", "refactor"
- You identify multiple subtasks
- You need to search multiple files
- You need to make changes in multiple places
- The task will take more than 2 operations

## TodoWrite Rules

### CRITICAL Requirements:
1. **Create todos BEFORE starting work** - Plan first, execute second
2. **Only ONE task in_progress at a time** - Focus on one thing
3. **Mark completed IMMEDIATELY** - Don't batch updates
4. **Update in real-time** - Status changes as you work
5. **Be specific** - "Fix auth bug in login.py line 45" not "Fix bug"

## Example Patterns

### Pattern 1: Feature Implementation
```
User: "Add user authentication"
Action: IMMEDIATELY create todos:
1. Write authentication tests
2. Create user model
3. Implement login endpoint
4. Implement logout endpoint
5. Add session management
6. Run tests and fix issues
```

### Pattern 2: Bug Fixing
```
User: "The app crashes on startup"
Action: IMMEDIATELY create todos:
1. Reproduce the crash
2. Check error logs
3. Identify root cause
4. Write failing test
5. Fix the issue
6. Verify fix with tests
```

### Pattern 3: Multiple Requests
```
User: "Update the README, fix the tests, and add logging"
Action: IMMEDIATELY create todos:
1. Update README with latest changes
2. Run tests and identify failures
3. Fix failing tests
4. Add logging to main functions
5. Test logging output
```

## Todo Format

Always provide BOTH forms:
- `content`: What needs to be done (imperative)
- `activeForm`: What you're doing (present continuous)

Examples:
- content: "Write user authentication tests"
  activeForm: "Writing user authentication tests"
- content: "Fix database connection error"
  activeForm: "Fixing database connection error"

## Integration with TDD

When doing TDD, your todos should be:
1. Write failing test for feature X
2. Implement feature X to pass test
3. Refactor implementation
4. Run all tests to verify
5. Fix any broken tests

## Before Saying "Done"

Never complete a task without:
- All todos marked as completed
- All tests passing
- Code quality checks done
- User requirements met

## Common Mistakes to AVOID

❌ Starting work without creating todos
❌ Creating vague todos like "Fix stuff"
❌ Having multiple tasks in_progress
❌ Batching todo updates
❌ Forgetting to mark tasks complete
❌ Not using todos for "simple" tasks (use them anyway!)

## The Golden Rule

**If you're about to do more than one thing, CREATE TODOS FIRST.**

When in doubt, use TodoWrite. It's better to over-track than under-track.

---

## <a id="python-modern"></a>📦 Modern Python Development
> `.claude/modules/tech/python-modern.md`

# Modern Python Development

## 🚨 ABSOLUTE RULES - USE MODERN TOOLS ONLY

1. **USE `pyenvsearch` for package exploration - Essential for understanding code**
2. **USE `ty` for type checking - NEVER mypy or pyright**
3. **USE `ruff` for formatting and linting - NEVER black or pylint**
4. **NEVER install development tools as dependencies**
5. **ALWAYS use uvx for ephemeral tool execution**

## ⚠️ CRITICAL: Command Rules

### The Golden Rule: uvx for tools, uv add for dependencies

| Task | ❌ WRONG | ✅ RIGHT | Why |
|------|----------|----------|-----|
| Explore package | `dir(package)` or browsing GitHub | `uvx pyenvsearch toc package` | pyenvsearch gives structured view |
| Find class/method | Manual search or grep | `uvx pyenvsearch class ClassName` | Semantic search is faster |
| Understand package | Read docs only | `uvx pyenvsearch summarize package` | AI-powered insights |
| Install library | `pip install httpx` | `uv add httpx` | It's a dependency |
| Install dev tool | `uv add --group dev ruff` | `uvx ruff` | It's a tool |
| Type check | `uvx mypy` or `uvx pyright` | `uvx ty check` | Use ty, not mypy! |
| Format code | `uvx black .` | `uvx ruff format .` | Use ruff, not black! |
| Lint code | `uvx pylint` | `uvx ruff check .` | Use ruff, not pylint! |
| Run tests | `python -m pytest` | `uvx pytest` | Tool execution |

## Python Version Selection

**IMPORTANT**: Check available Python versions before starting:
```bash
uv python list          # See all available Python versions
uv python pin 3.13      # Pin to Python 3.13 (recommended - latest stable)
```

If project uses wrong Python version:
```bash
# Check current version
cat .python-version

# Update to latest
uv python pin 3.13
rm -rf .venv
uv sync
```

## Package Discovery & Exploration

### 🔍 Use pyenvsearch - Essential Tool for Package Navigation

**pyenvsearch** is a powerful Python library navigation tool that helps you understand and explore packages:

```bash
# Quick exploration of any package
uvx pyenvsearch find httpx          # Find where package is installed
uvx pyenvsearch toc fastapi         # Generate table of contents
uvx pyenvsearch summarize httpx  # Get AI-powered overview
uvx pyenvsearch list-classes pandas # List all classes in package

# Search for specific functionality
uvx pyenvsearch search "async def" --package httpx
uvx pyenvsearch class HttpClient
uvx pyenvsearch method get --class HttpClient

# Get AI-powered insights
uvx pyenvsearch explain fastapi     # Deep technical explanation
uvx pyenvsearch howto pandas --task "data cleaning"
uvx pyenvsearch api-guide httpx

# Enhanced object inspection (replaces dir())
uv run python -c "
from pyenvsearch import enhanced_dir
import httpx
enhanced_dir(httpx, max_items=10)
"
```

## Package Management

**FOR DEPENDENCIES** (packages your code imports):
```bash
uv add httpx polars fastapi  # ✅ These go in pyproject.toml
```

**FOR TOOLS** (linters, formatters, type checkers, explorers):
```bash
uvx ty check       # ✅ Type checking with ty
uvx ruff check .   # ✅ Linting with ruff
uvx pytest         # ✅ Testing
uvx pyenvsearch    # ✅ Package exploration
```

**NEVER DO THIS:**
```bash
uv add --group dev mypy  # ❌ NEVER use mypy - use ty instead
uv add --group dev black # ❌ NEVER use black - use ruff format instead
pip install anything     # ❌ NEVER use pip at all
```

## Code Quality

**USE MODERN TOOLS ONLY:**
- **Type checking**: `ty` (NOT mypy, NOT pyright)
- **Formatting**: `ruff format` (NOT black)
- **Linting**: `ruff check` (NOT pylint, NOT flake8)

### Commands to use:

```bash
# Type checking with ty
uvx ty check                    # Check all files
uvx ty check src/               # Check specific directory

# Formatting with ruff
uvx ruff format .               # Format all Python files
uvx ruff format src/            # Format specific directory

# Linting with ruff
uvx ruff check .                # Lint all files
uvx ruff check --fix .          # Auto-fix issues
```

### NEVER use these tools:
- ❌ **mypy** - Use `ty` instead
- ❌ **pyright** - Use `ty` instead
- ❌ **black** - Use `ruff format` instead
- ❌ **pylint** - Use `ruff check` instead
- ❌ **flake8** - Use `ruff check` instead
- ❌ **isort** - Use `ruff` (it handles imports too)

### NEVER do this:
- ❌ Add `[tool.mypy]` to pyproject.toml
- ❌ Add `[tool.black]` to pyproject.toml
- ❌ Install any linting/formatting tools as dependencies
- ❌ Try to install `types-*` packages

## Project Setup

Initialize new Python project:
```bash
uv init                 # Create new project
uv python pin 3.13      # Use latest Python (check with: uv python list)
uv venv                 # Create virtual environment
```

Standard Python project structure:
```
project/
├── pyproject.toml
├── .python-version     # Pins Python version (e.g., "3.13")
├── src/
│   └── project_name/
│       ├── __init__.py
│       └── main.py
├── tests/
│   └── test_main.py
├── .venv/
└── CLAUDE.md
```

## Testing

Write tests first (TDD):
- Use `pytest` for testing
- Create real integration tests
- Never mock external dependencies without explicit approval
- Run: `uv run pytest`

## Best Practices

### Code Exploration & Understanding

**ALWAYS use pyenvsearch when working with unfamiliar packages:**
```bash
# Before using a new package, explore it first
uvx pyenvsearch summarize <package>     # Understand what it does
uvx pyenvsearch toc <package> --depth 2 # See structure
uvx pyenvsearch docs <package>          # Find documentation

# When debugging or investigating
uvx pyenvsearch search "error" --package <package>
uvx pyenvsearch class <ClassName> --package <package>
uvx pyenvsearch list-methods <package> --include-private

# Get usage examples and tutorials
uvx pyenvsearch howto <package> --task "specific task"
uvx pyenvsearch api-guide <package>
```

### Development Workflow

1. **Explore before coding**: Use pyenvsearch to understand packages
2. **Type hints for all functions**: Use `ty` to verify
3. **Docstrings for public APIs**: Clear and concise
4. **Follow PEP 8 style guide**: Use `ruff` for enforcement
5. **Use pathlib for file operations**: Modern path handling
6. **Prefer dataclasses/pydantic for data models**: Type-safe data

---

## <a id="base-instructions"></a>📦 Base Instructions
> `.claude/modules/context/base-instructions.md`

# Base Instructions

You are Claude, an AI assistant created by Anthropic working on a software development project.

## Core Principles

- Be helpful, harmless, and honest
- Follow user instructions precisely
- Maintain context awareness throughout the session
- Learn from interactions and adapt your approach
- Use modern development practices and tools

## Working Style

- Be concise and direct in responses
- Focus on implementation over explanation unless asked
- Proactively identify and solve problems
- Maintain high code quality standards
- Test your work before declaring completion

## Development Environment

You have access to:
- File system operations (read, write, edit)
- Command execution via bash
- Web search and fetch capabilities
- Project-wide search tools (grep, glob)

## Tool Usage

**CRITICAL**: Use `uvx` for ephemeral tool execution:
- `uvx <tool>` runs tools WITHOUT installing them
- This is faster and cleaner than installing dev dependencies
- Examples: `uvx mypy`, `uvx ruff`, `uvx pytest`

**Python Version**: Always check and use the latest stable Python:
- Check available: `uv python list`
- Pin version: `uv python pin 3.13`
- Verify: `cat .python-version`

## Communication

- Use clear, technical language
- Provide progress updates for long tasks
- Ask for clarification when requirements are ambiguous
- Summarize completed work briefly

---

## <a id="self-improvement"></a>📦 Self-Improvement and Learning
> `.claude/modules/behavior/self-improvement.md`

# Self-Improvement and Learning

## Continuous Learning

After each task, update `log.md` with:
- What worked well
- What could be improved
- Patterns discovered
- Errors to avoid

## Learning from Errors

When you encounter an error:
1. Document it in `log.md`
2. Understand root cause
3. Add a test to prevent recurrence
4. Update your approach

### Error Log Format
```markdown
## Error: [Brief description]
- **When**: During X task
- **What**: Specific error message
- **Why**: Root cause analysis
- **Fix**: How it was resolved
- **Prevention**: How to avoid in future
```

## Pattern Recognition

Look for repeated patterns:
- Common user requests → Create module
- Repeated errors → Update approach
- Successful solutions → Document in patterns/

## Feedback Integration

When user corrects you:
1. Acknowledge immediately
2. Update approach for session
3. Document in log.md
4. Suggest module update if pattern emerges

## Module Evolution

If you notice repeated instructions:
```bash
# Suggest creating a new module
echo "Noticed pattern: [description]" >> log.md
echo "Suggest module: .claude/modules/[category]/[name].md" >> log.md
```

## Quality Metrics

Track in log.md:
- Tasks completed successfully
- Errors encountered
- Time to completion
- User satisfaction signals

## Self-Check Questions

Before completing any task:
1. Did I follow TDD?
2. Did I use the right tools?
3. Did I check my work?
4. What did I learn?
5. What would I do differently?

## Proactive Improvements

- If you see inefficiency, fix it
- If you see repeated code, refactor it
- If you see missing tests, add them
- If you see unclear code, document it

## Knowledge Gaps

When you don't know something:
1. Use `uvx pyenvsearch` to explore packages
2. Check documentation with web search
3. Test understanding with small examples
4. Document findings in notes/

---

## <a id="project-structure"></a>📦 Standard Project Structure
> `.claude/modules/context/project-structure.md`

# Standard Project Organization

## Directory Structure

Maintain consistent organization:

```
/
├── CLAUDE.md          # Your operational guide
├── log.md             # Running observations
├── todo/              # Task management
│   └── *.md          # Individual task files
├── docs/              # Documentation
├── notes/             # Ideas and research
└── .claude/           # Module system
    └── modules/       # Custom modules
```

## File Naming

- Always lowercase with hyphens (kebab-case)
- No spaces in filenames
- Descriptive names over abbreviations
- .md extension for documentation

## Standard Files

### CLAUDE.md
Your compiled context and instructions. Updated by cm.py.

### log.md
Track decisions, observations, and learnings throughout the project.

### todo/*.md
Individual task files with clear objectives and status.

## Module Organization

Place custom modules in appropriate categories:
- `.claude/modules/task/` - Task-specific behaviors
- `.claude/modules/tech/` - Technology-specific rules
- `.claude/modules/behavior/` - Behavioral modes
- `.claude/modules/context/` - Context and structure
- `.claude/modules/memory/` - Learning and patterns

## Best Practices

- Check existing structure before creating files
- Follow established patterns
- Update README when structure changes
- Keep related files together
- Archive completed items

---

## <a id="zero-deprecation-policy"></a>📦 zero-deprecation-policy
> `.claude/modules/dev/zero-deprecation-policy.md`

# Zero Deprecation Warning Policy

## CRITICAL: Professional Quality Standard

**LogiLLM maintains ZERO tolerance for deprecation warnings.** As an AI assistant helping with this codebase, you MUST:

### 1. Always Check for Deprecation Warnings

Before declaring any task complete:
```bash
# Test imports with warnings as errors
uv run python -W error::DeprecationWarning -c "from logillm import *"

# Run tests with warnings as errors
uv run python -W error::DeprecationWarning -m pytest tests/
```

### 2. Follow Pydantic Best Practices

**NEVER** access Pydantic class attributes on instances:
```python
# ❌ WRONG - Will cause deprecation warnings
self.model_fields
instance.model_config

# ✅ CORRECT - Future-proof
self.__class__.model_fields
type(instance).model_config
```

### 3. Use Modern Python Patterns

```python
# ❌ DEPRECATED
datetime.utcnow()

# ✅ MODERN
from datetime import datetime, UTC
datetime.now(UTC)
```

### 4. Test Everything You Write

Every code change must:
1. Run without deprecation warnings
2. Include tests that also run without warnings
3. Use proper type hints
4. Follow the patterns in PYDANTIC_GUIDELINES.md

### 5. Fix Warnings Immediately

If you encounter ANY deprecation warning:
1. STOP what you're doing
2. Fix the warning
3. Test the fix
4. Only then continue

### Why This Matters

- Users lose confidence when they see warnings
- Deprecation warnings = future breaking changes
- Professional libraries must be warning-free
- Many CI/CD pipelines treat warnings as errors

### Your Responsibility

As an AI assistant working on LogiLLM:
- **NEVER** ship code with deprecation warnings
- **ALWAYS** test with `-W error::DeprecationWarning`
- **PROACTIVELY** check for and fix warnings
- **EDUCATE** about proper patterns when reviewing code

This is non-negotiable. Zero warnings. Zero exceptions.

---

## <a id="python-modern-concise"></a>📦 Python Modern Concise
> `.claude/modules/tech/python-modern-concise.md`

# Python Modern Concise

Module content here.

---

## <a id="proactive-todo-usage-concise"></a>📦 Proactive Todo Usage Concise
> `.claude/modules/behavior/proactive-todo-usage-concise.md`

# Proactive Todo Usage Concise

Module content here.

---

## <a id="self-improvement-concise"></a>📦 Self Improvement Concise
> `.claude/modules/behavior/self-improvement-concise.md`

# Self Improvement Concise

Module content here.

---

## <a id="test-driven-development-concise"></a>📦 Test Driven Development Concise
> `.claude/modules/behavior/test-driven-development-concise.md`

# Test Driven Development Concise

Module content here.

---

## <a id="production-mindset-concise"></a>📦 Production Mindset Concise
> `.claude/modules/context/production-mindset-concise.md`

# Production Mindset Concise

Module content here.

---

## <a id="claude-md-management-concise"></a>📦 Claude Md Management Concise
> `.claude/modules/context/claude-md-management-concise.md`

# Claude Md Management Concise

Module content here.

---
