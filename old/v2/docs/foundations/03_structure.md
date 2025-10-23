# Structure at a Glance

This chapter shows how LogiLLM fits together and where optimization and evaluation plug in.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Architecture
```mermaid
graph LR
  A[Signature\n(Inputs/Outputs/Types)] --> B[Adapter\n(Chat/JSON/XML/MD)]
  B --> C[Provider\n(OpenAI gpt-4.1-*)]
  C --> D[Completion\n(text + usage)]
  D --> E[Adapter Parse\n→ Structured Outputs]
  E --> F[Validation\n(Signature Spec)]
  F --> G[Prediction\n(outputs, usage, metadata)]

  subgraph Optimization & Evaluation
    H[Optimizers\n(prompt/param/reflective)]
    I[Pipelines\n(sequential/iterative/branching)]
    J[Metrics\n(Accuracy/F1/ROUGE/BLEU)]
  end

  G -. traces/logs .-> H
  H --> I --> G
  G -. evaluate .-> J
```

## Layers
- Signature: Declare I/O fields, types, descriptions, optional instructions.
- Adapter: Format messages and parse responses; JSON is auto‑selected for multi‑field and list outputs.
- Module: Orchestrates request/response given a signature and adapter (`Predict`, `ChainOfThought`).
- Provider: LLM backend (OpenAI). Configure with `create_provider` + `register_provider`.
- Optimization: Improve prompts and parameters on labeled data; compose stages via pipelines.
- Evaluation: Define metrics and objectives to quantify performance.

## Minimal end‑to‑end example
```python
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider
from logillm.core.adapters.json_adapter import JSONAdapter


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)

    # Use JSON for robust multi-field, list parsing
    summarize = Predict("text -> summary: str, keywords: list[str]", adapter=JSONAdapter())
    res = await summarize(text="LogiLLM introduces structured meta‑prompting with adapters and optimization.")
    print(res.summary)
    print(res.keywords)


if __name__ == "__main__":
    asyncio.run(main())
```

## Examples

- `examples/foundations/03_structure_summary_keywords.py`

## Next Steps

- Getting Started → [Installation](../getting-started/installation.md) and [Quickstart](../getting-started/quickstart.md)
- Core Concepts → [Signatures](../core-concepts/signatures.md), [Modules](../core-concepts/modules.md), [Adapters](../core-concepts/adapters.md), [Providers](../core-concepts/providers.md)
- Optimization → [Metrics](../optimization/metrics.md), [Strategies](../optimization/strategies.md), [Pipelines](../optimization/pipelines.md)

## Links

- Previous: [DSPy Comparison](./02_dspy_comparison.md)
- Next: [Getting Started](../getting-started/installation.md)
