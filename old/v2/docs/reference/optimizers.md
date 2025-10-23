# Reference — Optimizers

Key optimization components, with succinct descriptions and links.

## Optimizers

| Class | What it does | Path | Example |
|---|---|---|---|
| `PromptTemplateTuner` | Search a catalog of prompt instructions | `logillm/optimizers/prompt/prompt_template_tuner.py` | `examples/optimization/01_tune_prompt_templates.py` |
| `BayesianParameterTuner` | Tune params (e.g., temperature, top_p) via Bayesian search | `logillm/optimizers/parameters/parameter_tuner.py` | `examples/optimization/02_tune_parameters_bayesian.py` |
| `SequentialOptimizationPipeline` | Chain multiple stages (prompt → params) | `logillm/optimizers/pipelines/core.py` | `examples/optimization/03_pipeline_prompt_then_params.py` |
| `ReflectiveOptimizer` | Propose improvements via LLM “self-reflection” | `logillm/optimizers/reflective/reflective_optimizer.py` | `examples/optimization/04_optimize_reflectively.py` |
| `BootstrappedDemoSelector` | Select few-shot demos from data | `logillm/optimizers/demos/bootstrapped_demo_selector.py` | `examples/optimization/05_select_demos_bootstrapped.py` |

## Objectives & Metrics

| Item | Purpose | Path | Docs |
|---|---|---|---|
| `Objective` | Wraps metric specs and aggregation | `logillm/optimizers/objectives/objective.py` | [Overview](../optimization/overview.md) |
| `MetricSpec` | Metric name, direction, scorer | `logillm/optimizers/metrics/spec.py` | [Metrics](../optimization/metrics.md) |
| `MetricDirection` | MAXIMIZE/MINIMIZE | `logillm/optimizers/base/runtime.py` | [Metrics](../optimization/metrics.md) |

## Evaluation

| Item | Purpose | Path | Docs |
|---|---|---|---|
| `DatasetEvaluator` | Evaluate module on dataset | `logillm/optimizers/evaluate/dataset_evaluator.py` | [Overview](../optimization/overview.md) |

## Budget & Runtime

| Item | Purpose | Path | Docs |
|---|---|---|---|
| `Budget` | Limits (max trials, time) | `logillm/optimizers/budget/types.py` | [Overview](../optimization/overview.md) |
| `OptimizationResult` | Trials, best fitness, module | `logillm/core/types.py` | [Strategies](../optimization/strategies.md) |

Further reading
- [Architecture — Optimization](../architecture/optimization.md)
- [Optimization Strategies](../optimization/strategies.md)
