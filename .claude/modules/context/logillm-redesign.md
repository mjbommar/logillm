---
id: logillm-redesign
name: LogiLLM Redesign Context
priority: 90
active: true
---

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