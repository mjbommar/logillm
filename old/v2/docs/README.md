# LogiLLM Documentation Book

Welcome. This "book" guides you from first principles to production patterns with clear, runnable Python examples (OpenAI provider), diagrams, and a consistent learning path.

## Prerequisites

Set your environment before running examples:

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...  # required for all examples
```

## Table of Contents

**Part I — Foundations**
- [Philosophy: From Prompting to Meta‑Prompting](./foundations/01_philosophy.md)
- [DSPy Comparison](./foundations/02_dspy_comparison.md)
- [Structure at a Glance](./foundations/03_structure.md)

**Part II — Getting Started**
- [Installation](./getting-started/installation.md)
- [Quickstart](./getting-started/quickstart.md)
- [First Program](./getting-started/first-program.md)
- [Troubleshooting](./getting-started/troubleshooting.md)

**Part III — Core Concepts**
- [Signatures](./core-concepts/signatures.md)
- [Modules](./core-concepts/modules.md)
- [Adapters](./core-concepts/adapters.md)
- [Providers](./core-concepts/providers.md)
- [Persistence](./core-concepts/persistence.md)
- [Logging & Debugging](./core-concepts/logging-debugging.md)

**Part IV — Architecture**
- [Architecture Overview](./architecture/overview.md)
- [Optimization Architecture](./architecture/optimization.md)
- [Source Tour](./architecture/source-tour.md)

**Part V — Optimization**
- [Overview](./optimization/overview.md)
- [Metrics](./optimization/metrics.md)
- [Strategies](./optimization/strategies.md)
- [Pipelines](./optimization/pipelines.md)
- [Datasets](./optimization/datasets.md)
- [Demonstrations](./optimization/demos.md)

**Part VI — Multimodal & Tools**
- [Multimodal](./multimodal/multimodal.md)
- [Tools & Function Schemas](./multimodal/tools.md)

**Part VII — Advanced**
- [Callbacks](./advanced/callbacks.md)
- [Configuration & Validation](./advanced/configuration.md)
- [Performance](./advanced/performance.md)

**Part VIII — Guides**
- [Migration from DSPy](./guides/migration-from-dspy.md)
- [Patterns](./guides/patterns.md)

**Appendix — Reference**
- [Core](./reference/core.md)
- [Optimizers](./reference/optimizers.md)
- [Providers](./reference/providers.md)
- [Glossary](./appendix/glossary.md)

## Getting Started

New to LogiLLM? Start here:

1. [Installation](./getting-started/installation.md) - Set up LogiLLM and dependencies
2. [Quickstart](./getting-started/quickstart.md) - Your first structured predictions
3. [First Program](./getting-started/first-program.md) - Class-based signatures and validation

## Examples

All documentation includes runnable examples. See the complete examples index at `examples/README.md`.

## Contributing

Contributions and improvements are welcome. Build something great.
