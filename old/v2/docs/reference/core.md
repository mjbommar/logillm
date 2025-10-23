# Reference — Core

A quick map of core building blocks with links to deeper explanations and examples.

## Modules

| Class | Purpose | Path | Example |
|---|---|---|---|
| `Predict` | Structured generation from inputs | `logillm/core/predict.py` | `examples/getting_started/01_quickstart_single.py` |
| `ChainOfThought` | Step-by-step reasoning + final answer | `logillm/core/predict.py` | `examples/getting_started/06_chain_of_thought.py` |
| `Refine` | Iterative refinement with feedback | `logillm/core/refine.py` | see [Modules](../core-concepts/modules.md) |

## Signatures

| Class | Purpose | Path | Docs |
|---|---|---|---|
| `Signature` | Declarative I/O schema + instructions | `logillm/core/signatures/signature.py` | [Signatures](../core-concepts/signatures.md) |
| `make_signature` | String → signature factory | `logillm/core/signatures/factory.py` | [Signatures](../core-concepts/signatures.md) |

## Adapters

| Class | Purpose | Path | Docs |
|---|---|---|---|
| `ChatAdapter` | General prompts, simple outputs | `logillm/core/adapters/chat.py` | [Adapters](../core-concepts/adapters.md) |
| `JSONAdapter` | Multi-field, lists, robust parsing | `logillm/core/adapters/json_adapter.py` | [Adapters](../core-concepts/adapters.md) |
| `MarkdownAdapter` | Human-readable outputs | `logillm/core/adapters/markdown.py` | [Adapters](../core-concepts/adapters.md) |
| `XMLAdapter` | Hierarchical outputs | `logillm/core/adapters/xml.py` | [Adapters](../core-concepts/adapters.md) |

## Providers

| Function/Class | Purpose | Path | Docs |
|---|---|---|---|
| `create_provider` | Build provider for model | `logillm/providers/__init__.py` | [Providers](../core-concepts/providers.md) |
| `register_provider` | Set default provider | `logillm/providers/__init__.py` | [Providers](../core-concepts/providers.md) |

## Callbacks & Logging

| Class/Func | Purpose | Path | Docs |
|---|---|---|---|
| `JSONLCallback` | Module/provider JSONL logging | `logillm/core/jsonl_callback.py` | [Logging & Debugging](../core-concepts/logging-debugging.md) |
| `OptimizationJSONLCallback` | Optimization JSONL logs | `logillm/core/jsonl_callback.py` | [Optimization Overview](../optimization/overview.md) |
| `register_jsonl_logger` | Helper to wire JSONL logs | `logillm/core/jsonl_callback.py` | [Strategies](../optimization/strategies.md) |

## Persistence

| Class/Func | Purpose | Path | Docs |
|---|---|---|---|
| `ModuleSaver` | Save module to disk | `logillm/core/persistence.py` | [Persistence](../core-concepts/persistence.md) |
| `ModuleLoader` | Load module from disk | `logillm/core/persistence.py` | [Persistence](../core-concepts/persistence.md) |

## Tools

| Item | Purpose | Path | Docs |
|---|---|---|---|
| `Tool`, `ToolRegistry`, `tool(...)` | Register and invoke tools | `logillm/core/tools/base.py` | [Multimodal Tools](../multimodal/tools.md) |

See also
- [Architecture — Overview](../architecture/overview.md)
- [Reference — Optimizers](./optimizers.md)
