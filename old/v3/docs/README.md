# LogiLLM Documentation Book — Table of Contents and Plan

This file is the living plan for the new LogiLLM documentation “book”. It consolidates lessons from `reference/dspy/` and `old/v1/`, and maps directly to the current LogiLLM v3 modules and APIs. Each entry lists the target path and a one‑line description to guide implementation.

Status convention: unless noted otherwise, pages are TODO.

## Overview
- [ ] `docs/overview/what-is-logillm.md` — What LogiLLM is, how it differs from DSPy and others, and where it shines.
- [x] `docs/overview/installation.md` — Install via `pip`, supported Python versions, and optional extras.
- [ ] `docs/overview/quickstart.md` — 5–10 minute path using `llm.configure`, `llm.text`, and `llm.struct`.
- [ ] `docs/overview/concepts-map.md` — Visual map of primitives (Predict, Signatures, Adapters, Providers, Modules).

## Getting Started
- [ ] `docs/getting-started/your-first-program.md` — Build a tiny QA app with `Predict` and a class signature.
- [ ] `docs/getting-started/starter-api.md` — The ergonomic helpers: `llm.text`, `llm.struct`/`llm.extract`, `llm.classify`, `llm.agent`, `llm.parallel`, `llm.image_caption`, `llm.explain_last`.
- [ ] `docs/getting-started/providers-and-config.md` — Using `llm.configure`, `llm.with_default`, default model params, `.env`.
- [ ] `docs/getting-started/streaming.md` — Simple output token streaming via `provider.predict_stream` and `Predict.stream`.
- [ ] `docs/getting-started/troubleshooting.md` — Common errors (no provider, auth, rate limits) and quick fixes.

## Core Concepts
- [ ] `docs/core/predict.md` — The `Predict` class: sync/async, `n` completions, demos/examples, `with_instructions`, batch.
- [ ] `docs/core/signatures.md` — Class‑based signatures, `Input`/`Output`, `create_signature`, decorator `@signature`, parsing.
- [ ] `docs/core/adapters.md` — Chat/JSON/XML/Markdown/YAML adapters, two‑step parsing, how adapters format prompts.
- [ ] `docs/core/chain-of-thought.md` — `ChainOfThought`: augmenting signatures with a `reasoning` output.
- [ ] `docs/core/program-of-thought.md` — `ProgramOfThought`: plan then extract with guided CoT.
- [ ] `docs/core/react-tools.md` — `ReAct`: iterative tool use, tool schema/args, trajectory, finish tool, error handling.
- [ ] `docs/core/parallel-and-aggregation.md` — `Parallel` executor and ensembling with `majority` and `majority_of_n`.
- [ ] `docs/core/serialization.md` — Saving/loading programs via `save_program`/`load_program` and portability notes.
- [ ] `docs/core/types.md` — `Prediction`, `AdapterFormat`, `StructuredOutputMode`, usage/metadata fields.
- [ ] `docs/core/streaming-advanced.md` — Streaming listeners (`stream_with_listeners`), multi-field, cross‑provider expectations.

## Agents & Tools
- [ ] `docs/agents-tools/tools.md` — Tool basics with `ToolAdapter`: naming, arg spec, defaults, validation/coercion.
- [ ] `docs/agents-tools/building-agents.md` — Building agents with `ReAct` and tool orchestration patterns.
- [ ] `docs/agents-tools/memory-and-retrievers.md` — Lightweight `SimpleRetriever`, when/how to add memory to ReAct.

## Multimodal
- [ ] `docs/multimodal/images.md` — `ImageInput`, `llm.image_caption`, vision QA, URLs vs paths vs bytes.
- [ ] `docs/multimodal/audio.md` — Audio inputs overview and planned `AudioInput`/transcription helper (roadmap + examples).

## Providers
- [ ] `docs/providers/overview.md` — Provider model: `BaseProvider`, capabilities, generation params, cache.
- [ ] `docs/providers/openai.md` — OpenAI specifics: models, adapters, streaming, structured output caveats.
- [ ] `docs/providers/anthropic.md` — Anthropic specifics: models, constraints, tool calls, streaming.
- [ ] `docs/providers/google.md` — Google (Gemini) specifics: models, multimodal notes, streaming.
- [ ] `docs/providers/registry.md` — Model registry: querying by provider/tier, `get_latest_models`, pricing metadata.
- [ ] `docs/providers/defaults.md` — Defaults registry: `configure`, `with_default`, default adapter and generation params.
- [ ] `docs/providers/capabilities.md` — Auto‑generated capability matrix; how to regenerate via `scripts/generate_capability_matrix.py`.

## Optimization & Evaluation
- [ ] `docs/optimization/overview.md` — Optimizer philosophy, orchestrator concepts, and data flow.
- [ ] `docs/optimization/quickstart.md` — One‑call recipe via `optimizers.quickstart.optimize` with defaults.
- [ ] `docs/optimization/pipelines.md` — Pipelines and stages: sequential/branching, adapters/provider/model/hparam variation.
- [ ] `docs/optimization/prompt-tuning.md` — Prompt optimizers: instruction tuning, bootstrapped prompts, recipes.
- [ ] `docs/optimization/examples-bootstrap.md` — Seeding/bootstrapping examples, reflective example generation.
- [ ] `docs/optimization/provider-compare.md` — Provider/model compare pipelines and cost/quality trade‑offs.
- [ ] `docs/optimization/hparam-search.md` — Grid/random/LHS/Bayesian search interfaces and usage.
- [ ] `docs/optimization/observability.md` — Optimizer JSONL logs, events, stages, replay and reproducibility.
- [ ] `docs/optimization/evaluation.md` — Quick evaluation with `Evaluate`, metrics, judges, and dataset tips.

## Tutorials (Project-Based)
- [ ] `docs/tutorials/01-text-generation.md` — Generate/transform text with `llm.text` and `Predict` basics.
- [ ] `docs/tutorials/02-structured-extraction.md` — Extract typed data with dataclasses/Pydantic/signatures.
- [ ] `docs/tutorials/03-classification.md` — Label selection and confidence with `llm.classify`.
- [ ] `docs/tutorials/04-image-captioning.md` — Vision captioning and describing images.
- [ ] `docs/tutorials/05-react-toolkits.md` — Build a tool‑using agent (search + calculator) with `ReAct`.
- [ ] `docs/tutorials/06-program-of-thought.md` — Plan‑then‑solve using `ProgramOfThought`.
- [ ] `docs/tutorials/07-parallel-ensembling.md` — Run `n` and aggregate with `majority_of_n`.
- [ ] `docs/tutorials/08-rag-minimal.md` — Minimal RAG with `SimpleRetriever` and `Predict`/CoT.
- [ ] `docs/tutorials/09-streaming-ui.md` — Stream tokens and statuses; hook up listeners to a simple TTY UI.
- [ ] `docs/tutorials/10-optimizer-quickstart.md` — Optimize a small dataset end‑to‑end and read the logs.

## Cookbook
- [ ] `docs/cookbook/recipes.md` — Index of concise recipes (summarization, QA, tagging, grading, code review).
- [ ] `docs/cookbook/summarization.md` — Summarization with constraints and references.
- [ ] `docs/cookbook/qa-judge.md` — QA with judges and simple metrics.
- [ ] `docs/cookbook/rag-patterns.md` — RAG prompt patterns and retrieval tuning.
- [ ] `docs/cookbook/agent-patterns.md` — Tool selection prompts, safe fallback, argument validation tricks.

## Reference
- [ ] `docs/reference/api-llm.md` — `llm` starter API reference for each helper with signatures and examples.
- [ ] `docs/reference/api-predict.md` — Full `Predict` reference including stream, batch, and multi‑sample.
- [ ] `docs/reference/api-signatures.md` — Signature APIs: classes, decorator, parser, factory, examples.
- [ ] `docs/reference/api-modules.md` — Core modules (`act`, `learn`, `explain`, `refine`, `retry`) and utilities.
- [ ] `docs/reference/api-adapters.md` — Adapter implementations and extension points.
- [ ] `docs/reference/api-providers.md` — Provider base, concrete providers, registry, defaults, and credentials.
- [ ] `docs/reference/api-optimizers.md` — Optimizer components: pipelines, stages, metrics, judges, replay.
- [ ] `docs/reference/api-types.md` — All public types and data structures surfaced to users.

## Production
- [ ] `docs/production/logging.md` — Logging setup, request/response logging, correlation IDs, performance timing.
- [ ] `docs/production/caching.md` — Cache behavior, when to disable, cache keys and invalidation.
- [ ] `docs/production/error-handling.md` — Exceptions taxonomy, retries/backoff, user vs system errors.
- [ ] `docs/production/pricing.md` — Pricing metadata, budgeting, and cost‑aware pipeline tips.
- [ ] `docs/production/testing.md` — Unit/integration testing patterns and provider fakes.

## Migration & Crosswalks
- [ ] `docs/migration/from-v1.md` — V1 → V3 mapping for signatures, modules, adapters, and APIs.
- [ ] `docs/migration/from-dspy.md` — DSPy → LogiLLM crosswalk: Predict, CoT, ReAct/tools, PoT, streaming, parallel.

## Contributing (Docs)
- [ ] `docs/contributing/docs-style.md` — Voice, tone, examples, code blocks, and verification expectations.
- [ ] `docs/contributing/run-examples.md` — How to run examples safely (API keys, rate‑limits), linting/links checks.

---

## Notes on Scope and Priorities
- Prioritize Overview, Getting Started, Core Concepts, and Tutorials 01–06 first to cover 80% of developer journeys.
- In parallel, ship Providers section with `capabilities.md` auto‑generated by `scripts/generate_capability_matrix.py`.
- Multimodal/audio: document current image support; include an audio page with roadmap and basic interface overview.
- Optimization & Evaluation pages should mirror the current `logillm/optimizers/*` and `logillm/evaluate/` features.

## Alignment With Codebase
- Starter API (`logillm/llm.py`): text, struct/extract, classify, agent, parallel, image_caption, explain_last, configure, with_default.
- Core primitives (`logillm/core/*`): Predict, ChainOfThought, ProgramOfThought, ReAct, Parallel, aggregation.majority/majority_of_n, streaming listeners, signatures/adapters.
- Providers (`logillm/providers/*`): OpenAI, Anthropic, Google; registry, defaults, credentials.
- Multimodal: `ImageInput` is supported; audio is planned and referenced as roadmap.
- Optimization: pipelines, recipes, metrics/judges, quickstart; evaluation helper in `logillm/evaluate/`.

## Implementation Checklist (Meta)
- [ ] Add page stubs with frontmatter, example blocks, and links to tests/examples.
- [ ] Cross‑link “Reference” from tutorial pages at the first use of each API.
- [ ] Keep examples runnable; prefer signatures/classes that mirror `tests/unit/*` and `tests/integration/*`.
- [ ] Regenerate `docs/providers/capabilities.md` on release and after registry updates.
