# Architecture — Source Tour

This tour maps the `logillm/` source tree to key responsibilities, with pointers to APIs, examples, and further reading.

## Top-Level Layout

| Path | Purpose | Notable |
|---|---|---|
| `logillm/core/` | Core runtime: modules, signatures, adapters, tools, persistence, callbacks | `predict.py`, `signatures/*`, `adapters/*`, `jsonl_callback.py` |
| `logillm/optimizers/` | Optimization: strategies, pipelines, evaluators, objectives, metrics, budget | `prompt/*`, `parameters/*`, `reflective/*`, `pipelines/*`, `evaluate/*` |
| `logillm/providers/` | Providers (OpenAI by default) | `__init__.py` |
| `logillm/evaluate/` | Standalone evaluators (if used outside optimizers) | `dataset_evaluator.py` |
| `logillm/utils/` | Shared helpers | `…` |
| `logillm/exceptions/` | Error types | `…` |
| `logillm/protocols/` | Typing protocols | `…` |

## Core

| File | What it defines | See also |
|---|---|---|
| `core/predict.py` | `Predict`, `ChainOfThought` | Examples: `examples/getting_started/*` |
| `core/signatures/signature.py` | `Signature` base class | Docs: [Signatures](../core-concepts/signatures.md) |
| `core/signatures/factory.py` | String → signature factory | Docs: [Signatures](../core-concepts/signatures.md) |
| `core/adapters/json_adapter.py` | `JSONAdapter` | Docs: [Adapters](../core-concepts/adapters.md) |
| `core/adapters/chat.py` | `ChatAdapter` | Docs: [Adapters](../core-concepts/adapters.md) |
| `core/jsonl_callback.py` | `JSONLCallback`, `OptimizationJSONLCallback`, `register_jsonl_logger` | Docs: [Logging & Debugging](../core-concepts/logging-debugging.md) |
| `core/persistence.py` | `ModuleSaver`, `ModuleLoader` | Docs: [Persistence](../core-concepts/persistence.md) |

## Optimizers

| Area | Key files | What they do |
|---|---|---|
| Prompt | `prompt/prompt_template_tuner.py` | Try instruction templates from a catalog |
| Parameters | `parameters/parameter_tuner.py` | Bayesian search over generation params |
| Reflective | `reflective/reflective_optimizer.py` | LLM proposes next changes |
| Pipelines | `pipelines/core.py` | Chain multiple stages (e.g., prompt → params) |
| Evaluate | `evaluate/dataset_evaluator.py` | Score a module on dataset items |
| Objectives | `objectives/objective.py` | Metrics and aggregation |
| Metrics | `metrics/spec.py` | `MetricSpec` + direction |
| Budget | `budget/types.py` | Stop criteria (trials/time/etc.) |

Examples
- `examples/optimization/01_tune_prompt_templates.py`
- `examples/optimization/02_tune_parameters_bayesian.py`
- `examples/optimization/03_pipeline_prompt_then_params.py`
- `examples/optimization/04_optimize_reflectively.py`

## Providers

| File | What | Notes |
|---|---|---|
| `providers/__init__.py` | `create_provider`, `register_provider` | OpenAI-only in examples; extensible interface |

## Where to Start
- Read [Architecture Overview](./overview.md) to see runtime flow.
- Skim [Reference — Core](../reference/core.md) and [Reference — Optimizers](../reference/optimizers.md).
- Run examples in `examples/getting_started/*`, then `examples/optimization/*`.
