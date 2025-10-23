# Architecture — Optimization

Optimization coordinates several components to improve a module over labeled data.

## Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant O as Optimizer
    participant E as Evaluator
    participant M as Module
    participant P as Provider
    participant L as LLM API
    participant J as Objective
    participant C as Callback

    U->>O: run(module, dataset, objective)
    O->>C: optimization_start
    loop trials
        O->>E: evaluate(candidate)
        loop dataset items
            E->>M: call(inputs)
            M->>P: create request
            P->>L: send
            L-->>P: response
            P-->>M: response
            M-->>E: parsed outputs
        end
        E->>J: aggregate(scores)
        J-->>O: fitness
        O->>C: evaluation_end (fitness, metrics)
        O->>O: update best / propose next
    end
    O->>C: optimization_end (best, trials)
    O-->>U: result (best module)
```

## Components

| Component | Responsibility | Key Types |
|---|---|---|
| Optimizer | Propose trials, track best | `PromptTemplateTuner`, `BayesianParameterTuner`, `ReflectiveOptimizer`, `SequentialOptimizationPipeline` |
| Evaluator | Run module over dataset | `DatasetEvaluator` |
| Objective | Scoring and aggregation | `Objective`, `MetricSpec`, `MetricDirection` |
| Budget | Early stop / limits | `Budget` |
| Runtime | Trial records, best fitness | `OptimizationResult` |
| Callbacks | JSONL events for audit | `OptimizationJSONLCallback` |

## Pipelines

```mermaid
flowchart LR
    subgraph Stage 1
      A[Prompt Template Tuner]\ntry N templates
    end
    subgraph Stage 2
      B[Parameter Tuner]\nBayesian search
    end
    A --> B --> C[(Best Module)]
```

References
- Concepts: [Optimization Overview](../optimization/overview.md)
- Strategies & examples: [strategies.md](../optimization/strategies.md), [pipelines.md](../optimization/pipelines.md)
- Demos/bootstrapping: [demos.md](../optimization/demos.md)
