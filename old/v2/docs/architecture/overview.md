# Architecture — Overview

This page orients you to the main moving parts of LogiLLM and how they fit together during normal inference and development.

## Big Picture

```mermaid
flowchart LR
    U[User Code] --> M[Module]
    subgraph Core
      M -- uses --> S[Signature]
      M -- uses --> A[Adapter]
      M -- calls --> P[Provider]
      M -- emits --> C[Callbacks]
      M -- optional --> D[Demos]
      M -- saves/loads --> R[Persistence]
    end
    P -- sends --> L[LLM API]
    L -- returns --> P
    P -- response --> A
    A -- parse --> M
    M -- returns --> O[Prediction / Result]
    C -- JSONL/logs --> F[Files / Observability]
```

Key ideas
- Modules: Orchestrate I/O. A `Predict` is the usual workhorse.
- Signatures: Declare inputs/outputs and optional instructions.
- Adapters: Format prompts and parse responses (Chat/JSON/XML/Markdown).
- Providers: Bridge to model backends (OpenAI by default).
- Callbacks: Emit rich events (module + provider + optimization) to JSONL or elsewhere.
- Persistence: Save/load configured modules to reuse in apps or pipelines.

## Minimal Usage

```python
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider

provider = create_provider("openai", model="gpt-4.1-nano")
register_provider(provider, set_default=True)

mod = Predict("text -> sentiment: str")
out = await mod(text="I love this library!")
print(out.sentiment)
```

Further reading
- Core Concepts: [Signatures](../core-concepts/signatures.md), [Adapters](../core-concepts/adapters.md), [Modules](../core-concepts/modules.md), [Providers](../core-concepts/providers.md)
- Logging: [Logging & Debugging](../core-concepts/logging-debugging.md)
- Examples: `examples/getting_started/*`
