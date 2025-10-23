# New Optimizers: Atomic, Composable, Observable

A clean‑slate, atomic redesign for the `logillm/optimizers/` subsystem. The intent is to turn today’s brittle and monolithic optimizers into a small set of well‑named building blocks that compose into clear workflows with first‑class evaluation, metrics, and budgets.

---

## Table of Contents

- [Status Tracker](#status-tracker)
- [Goals](#goals)
- [Directory Layout](#directory-layout)
- [Design Principles](#design-principles)
- [Core Concepts](#core-concepts)
  - [Trials and Mutations](#trials-and-mutations)
  - [Metrics and Objectives](#metrics-and-objectives)
  - [Budgets and Early Stopping](#budgets-and-early-stopping)
  - [Evaluator and Datasets](#evaluator-and-datasets)
  - [Persistence and Observability](#persistence-and-observability)
- [Modules, Protocols, ABCs, Concrete Classes, Enums](#modules-protocols-abcs-concrete-classes-enums)
  - [optimizers/base.py](#optimizersbasepy)
  - [optimizers/metrics/](#optimizersmetricss)
  - [optimizers/objectives/](#optimizersobjectivess)
  - [optimizers/budget/](#optimizersbudgets)
  - [optimizers/search/](#optimizerssearchs)
  - [optimizers/parameters/](#optimizersparameterss)
  - [optimizers/prompt/](#optimizersprompts)
  - [optimizers/demos/](#optimizersdemoss)
  - [optimizers/workflow.py](#optimizersworkflowpy)
  - [optimizers/persistence.py](#optimizerspersistencepy)
  - [optimizers/adapters/](#optimizersadapterss)
- [Integration Points](#integration-points)
- [Testing Plan](#testing-plan)
- [Migration Plan](#migration-plan)
- [Examples](#examples)

---

## Status Tracker

| Component | Status | Notes |
|---|---|---|
| Base contracts (Optimizer, Trial, Evaluator, Objective, Budget) | Planned | Define ABCs + minimal impls |
| Metrics module (specs, scorers, aggregators) | Planned | ExactMatch, F1, Cost, Latency, etc. |
| Objective (single/multi, constraints) | Planned | Weighted sum + Pareto/lexicographic |
| Budget controller | Planned | Tokens/cost/time/calls limits + patience |
| Search strategies (grid, random) | Planned | Bayesian via optional adapter |
| Param tuners (grid/random) | Planned | Atomic |
| Prompt tuners (template/instruction) | Planned | Catalog + heuristic/LLM‑proposed |
| Demos (curator, bootstrapped curator) | Planned | Top‑K, MMR, diversity/coverage |
| Workflows (sequential, loop) | Planned | Composition of atomic blocks |
| Persistence (session, trials) | Planned | JSONL + resume |
| Adapters (Optuna/Nevergrad) | Planned | Optional deps |
| Evaluator + dataset API | Planned | Reusable across optimizers |
| Docs and examples | Planned | This document + code examples |

---

## Goals

- Atomic: small, single‑purpose optimizers (parameters, prompt, few‑shot) with narrow, explicit responsibilities.
- Composable: pipelines that combine atomic blocks into larger strategies.
- Observable: first‑class callbacks, metrics, and provenance for every trial.
- Budget‑aware: keep time/cost/tokens under control with early stopping.
- Deterministic options: when desired, enable reproducible sweeps.

---

## Directory Layout

```
logillm/optimizers/
  base.py           # ABCs, protocols, core types (Trial, TrialResult, etc.)
  workflow.py       # Pipeline orchestrators (Sequential, Loop)
  persistence.py    # Sessions, trial logs, resume
  metrics/          # MetricSpec, scorers, aggregators, reliability
  objectives/       # Objective composition (single/multi + constraints)
  budget/           # Budget/limits + early stopping
  search/           # Grid, Random (+ adapters e.g., Optuna)
  parameters/       # ParamTuner variants
  prompt/           # TemplateTuner, PromptTuner
  demos/            # DemoCurator, BootstrappedDemoCurator
  adapters/         # External optimizer library adapters (optional)
```

---

## Design Principles

- Clear boundaries: prompt vs parameter vs few‑shot are independent knobs; their optimizers should be named and scoped accordingly.
- Separate “search” from “evaluation”: searchers propose candidates, evaluators score them against an objective.
- Trials are immutable artifacts: contain mutations applied to a baseline module to produce a candidate.
- Metrics are robust to LLM variance: configurable aggregation, reliability, confidence intervals.
- Constraints are explicit: reject or penalize violations (e.g., safety/cost/latency caps).

---

## Core Concepts

### Trials and Mutations

- A `Trial` represents a candidate evaluated by the optimizer. It is built from a baseline `Module` + a list of `Mutation`s.
- Mutations are atomic diffs:
  - `ParamMutation`: changes to `module.config` (temperature, top_p, max_tokens, etc.).
  - `PromptMutation`: changes to `instructions`, `system` prompt, or templates.
  - `DemoMutation`: changes to demo pool; add/remove/order suggestions.

### Metrics and Objectives

- `MetricSpec`: name, direction (maximize/minimize), scorer callable, aggregator (mean/median/quantile), reliability settings (repeats/bootstrap), optional weight.
- `Objective`: composes metric specs into a single scalar fitness, with optional constraints. Multi‑objective supports Pareto/lexicographic reductions.

### Budgets and Early Stopping

- `Budget`: limits on max trials, tokens, cost ($), calls, wall‑time.
- Early stopping: plateau/patience policies and confidence‑based stopping when improvements are negligible.

### Evaluator and Datasets

- `Evaluator`: executes `(module, dataset)` and computes metrics via `Objective`.
- `DatasetSource`: list of items `[{inputs, outputs?, weight?, group?}, ...]` supporting split strategies.

### Persistence and Observability

- Persist `OptimizationSession`: config, trials, best candidate, dataset hashes, seeds.
- Emit callbacks for OptimizationStart/End, TrialStart/End, MetricComputed, and leverage Provider/Module events.

---

## Modules, Protocols, ABCs, Concrete Classes, Enums

### optimizers/base.py

Key types and abstract interfaces.

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Protocol, Callable, Iterable, Mapping

# Enums
class MetricDirection(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"

class AggregatorType(str, Enum):
    MEAN = "mean"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"  # param p
    QUANTILE = "quantile"          # param q

class ReliabilityMode(str, Enum):
    NONE = "none"
    REPEATED = "repeated"
    BOOTSTRAP = "bootstrap"

class ConstraintType(str, Enum):
    LTE = "lte"
    GTE = "gte"
    EQ = "eq"

@dataclass(frozen=True)
class Mutation:
    kind: str
    payload: dict[str, Any]

@dataclass(frozen=True)
class ParamMutation(Mutation):
    kind: str = "param"

@dataclass(frozen=True)
class PromptMutation(Mutation):
    kind: str = "prompt"

@dataclass(frozen=True)
class DemoMutation(Mutation):
    kind: str = "demo"

@dataclass
class Trial:
    id: str
    parent_id: str | None
    mutations: list[Mutation]
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class TrialResult:
    trial: Trial
    fitness: float
    metrics: dict[str, float]
    constraints: dict[str, bool]
    predictions: list[Any] = field(default_factory=list)
    cost: float | None = None
    tokens: dict[str, int] = field(default_factory=dict)  # input/output/total
    duration_sec: float | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)

@dataclass
class Budget:
    max_trials: int | None = None
    max_cost: float | None = None
    max_tokens: int | None = None
    max_calls: int | None = None
    max_time_sec: float | None = None
    patience: int | None = None  # early stop on no improvement

@dataclass
class OptimizationResult:
    optimized_module: Any
    best_fitness: float
    best_metrics: dict[str, float]
    trials: list[TrialResult]
    budget_used: Budget
    metadata: dict[str, Any] = field(default_factory=dict)

# Protocols
class Scorer(Protocol):
    def __call__(self, *, y_pred: Any, y_true: Any | None, item: dict[str, Any] | None = None) -> float: ...

class Aggregator(Protocol):
    def __call__(self, values: list[float]) -> float: ...

class Constraint(Protocol):
    def __call__(self, metrics: Mapping[str, float]) -> bool: ...

# ABCs
class Optimizer(ABC):
    def prepare(self, *, module: Any, dataset: Iterable[dict], objective: Any, budget: Budget) -> None: ...
    def suggest(self, n: int = 1) -> list[Trial]: ...
    def evaluate(self, trial: Trial) -> TrialResult: ...
    def observe(self, result: TrialResult) -> None: ...
    def best(self) -> OptimizationResult: ...
    def run(self, *, max_trials: int | None = None) -> OptimizationResult: ...

class Evaluator(ABC):
    def evaluate(self, *, module: Any, dataset: Iterable[dict], objective: Any) -> TrialResult: ...
```

Notes:
- Mutations are intentionally minimal; concrete tuners will construct and apply them.
- `suggest/observe` mirrors common optimizer APIs (e.g., Bayesian/search libs), enabling adapters.

### optimizers/metrics/

- `spec.py`
  - `MetricSpec`: name, direction, scorer, aggregator, reliability, weight (optional).
  - `MetricDirection`, `AggregatorType`, `ReliabilityMode` (re‑export).
- `scorers.py` (concrete)
  - `ExactMatch`, `F1`, `BLEU`, `ROUGE`, `NormEditDistance`, `LengthPenalty`, `Latency`, `Cost`, etc.
  - Each scorer is a `Scorer` protocol impl.
- `aggregators.py` (concrete)
  - `mean`, `median`, `trimmed_mean(p)`, `quantile(q)`.
- `reliability.py`
  - Repeats and bootstrap utilities; returns value + CI.

### optimizers/objectives/

- `objective.py`
  - `Objective` (single):
    - fields: `metrics: list[MetricSpec]`, `weights: dict[str, float] | None`, `constraints: list[Constraint]`.
    - method: `score(item_results: list[dict[str, float]]) -> (fitness, metrics_by_name, constraints_passed)`.
  - `MultiObjective`:
    - strategies: Pareto front, lexicographic with constraints.
- `constraints.py`
  - Helpers to build metric bounds: `lte("Cost", 0.50)`, `gte("ExactMatch", 0.80)`.

### optimizers/budget/

- `controller.py`
  - Tracks tokens/cost/time/calls; enforces limits.
  - Early stopping (patience on no improvement, confidence thresholds).
  - Signals to optimizer loop to stop.

### optimizers/search/

- `grid.py` → `GridSearch`: yields Cartesian product of discrete param spaces.
- `random.py` → `RandomSearch`: samples from distributions; cheap and effective.
- `adapter_optuna.py` (optional) → `BayesSearch`: wraps Optuna (or similar); optional dependency.

### optimizers/parameters/

- `tuner.py`
  - `ParamTuner(Optimizer)`: base for param optimization; composes with `search` strategies.
    - Inputs: param space, search strategy, evaluator, objective, budget.
    - Applies `ParamMutation` to create candidates.
  - `GridParamTuner`, `RandomParamTuner`, `BayesParamTuner` (adapter).

### optimizers/prompt/

- `template_tuner.py`
  - `TemplateTuner(Optimizer)`: tunes system/instructions/format template.
  - Sources: catalog enumeration; heuristic edits; (optional) LLM proposals under budget.
  - Applies `PromptMutation`.
- `prompt_tuner.py`
  - `PromptTuner(Optimizer)`: instruction‑only or full prompt segment tuning.

### optimizers/demos/

- `curator.py`
  - `DemoCurator(Optimizer)`: selects/order K demos from pool.
    - Policies: Top‑K by performance, MMR/diversity, coverage, cost/length gating.
    - Applies `DemoMutation`.
- `bootstrap.py`
  - `BootstrappedDemoCurator(Optimizer)`: self‑solves unlabeled items to form a demo bank; filters by confidence, then selects with policies above.

### optimizers/workflow.py

- `SequentialPipeline(Optimizer)`
  - Runs a list of optimizers in order; the best candidate from stage i becomes the baseline for stage i+1.
- `LoopPipeline(Optimizer)`
  - Repeats a sequence of stages until convergence or budget exhaustion; supports patience.
- (Later) `BranchPipeline(Optimizer)`
  - Runs branches in parallel and picks the best result.

### optimizers/persistence.py

- `OptimizationSession`
  - Save: config, baseline module hash, dataset hash, trials (JSONL), best trial, budget usage, seeds.
  - Load/resume: continue from last trial index.

### optimizers/adapters/

- Optional integrations with external libraries (Optuna, Nevergrad).
  - Provide thin wrappers mapping `suggest/observe` to external APIs.

---

## Integration Points

- Modules/Predict
  - Param optimizers mutate `module.config`; provider `clean_params()` (already implemented) adds benign defaults.
  - Prompt/template optimizers update `Predict.signature.instructions` or adapter prompts/templates, respecting core formatting.
  - Demo optimizers operate via `DemoManager` APIs (to_list/from_list/add/clear/select).
- Callbacks
  - Emit `OptimizationStart/End`, `TrialStart/End`, `MetricComputed` events. Reuse existing Provider/Module callback flow for observability.
- Config + Budgets
  - Respect `Budget` constraints by halting or skipping trials.
- Persistence
  - Reuse JSONL logging and persist best artifacts for reproducibility.

---

## Testing Plan

- Unit tests
  - `metrics`: scorers, aggregators, reliability; constraints; objective reductions.
  - `search`: grid and random enumerations with seeded reproducibility.
  - `parameters`: ParamTuner’s suggest/observe loop; grid/random coverage.
  - `prompt`: TemplateTuner enumerations and basic improvements in trivial tasks.
  - `demos`: DemoCurator selection policies (Top‑K/MMR/coverage), ordering stability, cost gating.
  - `workflow`: SequentialPipeline and LoopPipeline composition semantics.
  - `budget`: early stopping, patience on plateau.
  - `persistence`: session save/resume, best artifact recovery.
- Integration tests
  - Small datasets, stable metrics, deterministic seeds; validate improvements under budget caps.

---

## Migration Plan

- Phase 1: Introduce atomic layer alongside current optimizers
  - Add new modules under `logillm/optimizers/` with clear names and ABCs.
  - Implement minimal viable: `RandomParamTuner`, `GridParamTuner`, `DemoCurator(TopK)`, `TemplateTuner(catalog)`, `SequentialPipeline`.
  - Provide examples and basic docs.
- Phase 2: Port monoliths
  - Re‑express few‑shot bootstrap and instruction optimizers as compositions of DemoCurator + TemplateTuner + ParamTuner.
  - Add adapters for Bayesian search if desired.
- Phase 3: Consolidate
  - Deprecate older brittle optimizers; keep thin shims for back‑compat.
  - Raise test coverage and add multi‑objective workflows.

---

## Examples

### Parameter Tuning (Random)

```python
from logillm.optimizers.parameters.tuner import RandomParamTuner
from logillm.optimizers.metrics.spec import MetricSpec, MetricDirection
from logillm.optimizers.objectives.objective import Objective
from logillm.optimizers.budget.controller import Budget

space = {
  "temperature": (0.0, 1.0),
  "top_p": (0.7, 1.0),
  "max_tokens": [128, 256, 512],
}
objective = Objective(metrics=[MetricSpec(name="ExactMatch", direction=MetricDirection.MAXIMIZE)], weights={"ExactMatch": 1.0})
budget = Budget(max_trials=30, max_cost=2.0)

opt = RandomParamTuner(space=space, seed=42)
result = opt.run(module=predict, dataset=dev_set, objective=objective, budget=budget)
best = result.optimized_module
```

### Few‑Shot Curation + Params (Sequential)

```python
from logillm.optimizers.workflow import SequentialPipeline
from logillm.optimizers.demos.curator import DemoCurator
from logillm.optimizers.parameters.tuner import RandomParamTuner

pipeline = SequentialPipeline([
  DemoCurator(k=3, policy="mmr", pool=demo_bank),
  RandomParamTuner(space=space, seed=123),
])
res = pipeline.run(module=predict, dataset=dev_set, objective=objective, budget=budget)
```

### Looping Pipeline (Refine‑then‑Tune)

```python
from logillm.optimizers.workflow import LoopPipeline
from logillm.optimizers.prompt.template_tuner import TemplateTuner
from logillm.optimizers.parameters.tuner import GridParamTuner

loop = LoopPipeline(stages=[TemplateTuner(catalog=templates), GridParamTuner(space=grid)], max_cycles=3, patience=1)
res = loop.run(module=predict, dataset=dev_set, objective=objective, budget=budget)
```

---

## Notes

- All names intentionally describe the “knob” being tuned. Avoid overloaded/buzzy names.
- Prefer immutable artifacts (Trials) and explicit provenance.
- Keep optional integrations optional; core remains zero/low‑dependency.

