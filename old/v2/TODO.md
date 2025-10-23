LogiLLM Docs/Examples/Notebooks Rewrite Plan

Goals
- Clarity: Provide a coherent learning path from “hello” to advanced usage.
- Accuracy: Align content to the current API (no references to missing classes).
- Realism: All examples and notebooks use OpenAI models (`gpt-4.1-nano`, `gpt-4.1-mini`, or `gpt-4.1`). No mock providers.
- Maintainability: Reuse and migrate content from old/ where valuable; reduce duplication.

Non‑Goals
- Full API auto‑docs generation. We will link key classes/functions and document usage in prose/examples.
- Publishing infrastructure. This plan focuses on content and structure; publishing can follow (e.g., mkdocs).

Top‑Level Structure
- docs/
- examples/
- notebooks/

Key API Reality Check (align content to current code)
- Core modules available: `Predict`, `ChainOfThought`, signatures, adapters (chat/json/xml/markdown), providers (OpenAI/Anthropic/Google via optional extras), persistence, callbacks, debugging/logging.
- Optimizers available: reflective optimizer, parameter tuner, prompt template/candidate tuner, demo selectors, search strategies, pipelines (sequential/iterative/branching), evaluators/objectives.
- Evaluation metrics: in `logillm.evaluate.metrics` (Accuracy, ExactMatch, F1, BLEU, ROUGE). Old “AccuracyMetric” naming doesn’t exist.
- “HybridOptimizer” class is NOT present. We must present hybrid optimization via pipelines composing prompt + parameter tuners (and/or reflective), not as a single class.

Information Architecture (docs/)
1) Getting Started
   - installation.md
   - quickstart.md (hello world with `Predict`, using OpenAI `gpt-4.1-nano` by default; model fallback to `gpt-4.1-mini` then `gpt-4.1`)
   - first-program.md (inputs→outputs, single vs multi‑output, types)
   - troubleshooting.md (common errors, debugging mode, provider setup)

2) Core Concepts
   - signatures.md (string syntax + class‑based; Input/Output fields, types, Optional/Union, multimodal types)
   - modules.md (Module, `Predict`, `ChainOfThought`, parameters, demos)
   - adapters.md (Chat/JSON/XML/Markdown; auto‑selection behavior; progressive parsing)
   - providers.md (registry: `create_provider`, `register_provider`, default provider, MockProvider)
   - persistence.md (save/load modules; serialized structure)
   - logging-debugging.md (debug=True, `jsonl_logger`, callbacks high‑level)

3) Optimization
   - overview.md (objectives, metrics, trials; when to optimize)
   - metrics.md (Accuracy/ExactMatch/F1/ROUGE/BLEU; `evaluate` basics)
   - strategies.md (parameter tuner, prompt tuners, reflective optimizer)
   - pipelines.md (sequential/iterative/branching; composing prompt+parameter ≈ “hybrid”)
   - demos.md (managing demos, bootstrapped selection)

4) Multimodal & Tools
   - multimodal.md (Image/Audio types; simple tasks; OpenAI model notes/capabilities caveats)
   - tools.md (schema forwarding, when to use Avatar/agents vs Predict)

5) Advanced
   - callbacks.md (event model overview; practical hooks)
   - configuration.md (provider kwargs merging, adapter hints, validation level)
   - performance.md (streaming, progressive parsing, batching patterns)

6) Guides & Migration
   - migration-from-dspy.md (updated from old comparisons; focus on equivalent patterns without non‑existent classes)
   - patterns.md (retry/refine/react; composing modules)

7) Reference Index
   - index of key classes/functions with links to source: Predict, ChainOfThought, Signature, adapters, providers, metrics, pipelines.

Example Mapping (old → new)
- old/docs/getting-started/*.md → Merge into getting started + quickstart; update examples to OpenAI provider with models `gpt-4.1-nano`/`mini`/`4.1`; remove references to “HybridOptimizer”.
- old/docs/core-concepts/* → Port content into signatures.md, modules.md, adapters.md, providers.md, persistence.md; update names/imports.
- old/docs/optimization/* → Consolidate into overview.md, strategies.md, pipelines.md; show pipeline composition for “hybrid”.
- old/docs/features/jsonl-logging.md → logging-debugging.md, keep JSONL, update code samples.
- old/docs/comparisons/vs-dspy.md → migration-from-dspy.md; remove claims about classes not present; preserve value proposition comparisons.
- old/docs/tutorials/* → Fold into getting started and guides where appropriate; elevate “hello-world”, “llms-txt-generation”, memory‑enhanced react into examples/notebooks as runnable assets (using OpenAI models).

Examples (examples/)
- Philosophy: Use OpenAI provider exclusively. Default model is `gpt-4.1-nano`; fallback order: `gpt-4.1-mini` → `gpt-4.1`. Require `OPENAI_API_KEY`.
- Layout:
  - examples/basic/
    - hello_world.py (Predict, single output; OpenAI `gpt-4.1-nano`)
    - multi_output.py (multiple outputs + types)
    - class_signatures.py (class‑based Signature)
  - examples/debugging/
    - debug_prompts.py (debug=True, prompt capture; request/response demo)
    - jsonl_logging_basic.py (JSONL usage)
  - examples/optimization/
    - parameter_tuning.py (ParameterTuner with `Accuracy(field=...)`)
    - prompt_template_tuning.py (PromptTemplateTuner)
    - reflective_instruction.py (ReflectiveOptimizer on simple dataset)
    - pipelines_hybrid.py (Sequential/Iterative pipeline combining prompt+param tuners as “hybrid”)
  - examples/multimodal/
    - image_caption.py (OpenAI model notes; use appropriate API/model if needed)
    - audio_transcribe.py (provider/model caveats)
  - examples/persistence/
    - save_load.py (save optimized or configured module and reload)
  - examples/patterns/
    - retry_refine_react.py (use core.retry/refine/react where applicable)
  - examples/demos/
    - few_shot_selection.py (DemoManager basics)

- Support files:
  - examples/README.md (env vars, uv/pip commands, model fallback order)
  - scripts/test_examples.sh (run smoke tests using OpenAI only; skips if `OPENAI_API_KEY` missing)

Notebooks (notebooks/)
- 01_hello_logillm.ipynb: Quick intro using OpenAI (`gpt-4.1-nano`); show single/multi‑output.
- 02_signatures.ipynb: String vs class signatures; types, Optional/Union, lists/dicts.
- 03_modules_adapters.ipynb: Predict, ChainOfThought; chat/json/xml/markdown adapters; auto‑selection.
- 04_debugging_logging.ipynb: debug=True traces; JSONL logger analysis cell.
- 05_optimization_basics.ipynb: small synthetic dataset; Accuracy metric; ParameterTuner and PromptTemplateTuner; summarize results.
- 06_pipelines_hybrid.ipynb: Compose tuners via Sequential/Iterative pipeline to achieve “hybrid” behavior; visualize scores per trial.
- 07_multimodal_intro.ipynb: Image/Audio types walkthrough; provider support notes and fallbacks.
- 08_providers.ipynb (optional): OpenAI setup patterns with model fallback order and safety notes.

Migration Notes (API updates required in ported content)
- Metrics: replace `from logillm.core.optimizers import AccuracyMetric` with `from logillm.evaluate.metrics import Accuracy` (and other metrics accordingly).
- Optimizers: replace `HybridOptimizer` references with either:
  - `ReflectiveOptimizer` example, or
  - a composed pipeline: ParameterTuner + PromptTemplateTuner via `SequentialOptimizationPipeline` or `IterativeOptimizationPipeline`.
- Provider imports: use `from logillm.providers import create_provider, register_provider`. All examples use OpenAI with models `gpt-4.1-nano`/`mini`/`4.1`.
- Adapters: ensure references point to `logillm.core.adapters` (ChatAdapter, JSONAdapter, XMLAdapter, MarkdownAdapter).
- Chain of Thought: `from logillm.core.predict import ChainOfThought`.

Page‑by‑Page Draft Outlines
- docs/getting-started/installation.md
  - pip install core; extras for providers; Python version; optional pydantic extra.
  - Minimal verification snippet (MockProvider).

- docs/getting-started/quickstart.md
  - Hello world with `Predict` (single output) using OpenAI (`gpt-4.1-nano`).
  - Multi‑output + types; show parsed outputs.
  - Sidebar: model fallback order (`nano` → `mini` → `4.1`), token/cost tips.

- docs/core-concepts/signatures.md
  - String syntax; type support; Optional/Union; multimodal; field descriptions.
  - Class‑based Signature with InputField/OutputField; validation behavior.

- docs/core-concepts/modules.md
  - `Predict` lifecycle; demos; parameters; streaming; progressive parsing overview.
  - `ChainOfThought`: adding reasoning field and token budget considerations.

- docs/core-concepts/adapters.md
  - Chat vs JSON auto‑selection; when JSON is forced; XML/Markdown use cases.
  - Provider kwargs handoff (structured output hints) and precedence.

- docs/core-concepts/providers.md
  - Registry (`create_provider`, `register_provider`, `get_provider`); environment setup for OpenAI.
  - Model selection: prefer `gpt-4.1-nano`, then `gpt-4.1-mini`, then `gpt-4.1`.

- docs/core-concepts/persistence.md
  - `module.save(path)` / `Predict.load(path)`; what’s serialized; version caveats.

- docs/core-concepts/logging-debugging.md
  - `debug=True` details; captured metadata; JSONL logger usage and analysis example (with OpenAI requests/responses).

- docs/optimization/overview.md
  - When to optimize; dataset shape; objective and fitness concepts.

- docs/optimization/metrics.md
  - Accuracy/ExactMatch/F1/ROUGE/BLEU with short examples; custom metric note.

- docs/optimization/strategies.md
  - ParameterTuner, PromptTemplateTuner, ReflectiveOptimizer; when to choose which.

- docs/optimization/pipelines.md
  - Sequential/Iterative/Branching; “hybrid” via composition; examples.

- docs/optimization/demos.md
  - DemoManager; bootstrapped selectors; best practices.

- docs/multimodal/multimodal.md
  - Image/Audio; tool schemas; provider support notes and fallbacks.

- docs/advanced/callbacks.md
  - Event lifecycle; common hooks; minimal examples.

- docs/advanced/configuration.md
  - Config merge logic; validation levels; adapter/provider precedence.

- docs/advanced/performance.md
  - Streaming/progressive parsing; batching patterns; latency/cost tracking.

- docs/guides/migration-from-dspy.md
  - Side‑by‑side concepts; updated examples without `HybridOptimizer`; pros/cons.

Acceptance Criteria
- No references to non‑existent classes/functions (e.g., `HybridOptimizer`, `AccuracyMetric`).
- All examples in examples/basic, debugging, persistence, patterns, optimization run with OpenAI using `gpt-4.1-nano` by default (fallback `mini` → `4.1`) and pass a smoke test script.
- If `OPENAI_API_KEY` is missing, scripts print a clear message and exit non‑zero (no mock fallbacks).
- Notebooks 01–06 run top‑to‑bottom using OpenAI `gpt-4.1-nano` (or fallback) with reproducible cells (not guaranteed identical tokens, but structure validated).
- docs/ cross‑links resolve locally; README links updated to new locations where applicable.

Implementation Plan & Tasks
1) Scaffolding
   - Create `docs/`, `examples/`, `notebooks/` directories.
   - Add `examples/README.md` and `scripts/test_examples.sh` (uses OpenAI; checks `OPENAI_API_KEY`; model fallback order `nano` → `mini` → `4.1`).

2) Getting Started
   - Draft installation.md and quickstart.md with OpenAI setup and code using `gpt-4.1-nano`.
   - Port “first program” from old/docs/getting-started/*, updating imports and provider usage.

3) Core Concepts
   - Port and consolidate old/docs/core-concepts/* to signatures.md, modules.md, adapters.md, providers.md, persistence.md, logging-debugging.md.
   - Update code to current APIs.

4) Optimization
   - Draft overview.md and metrics.md from `logillm/evaluate/metrics.py` semantics.
   - Replace HybridOptimizer narrative with pipelines.md + strategies.md using existing tuners and reflective optimizer.
   - Port demos.md content from old demos/optimization pages.

5) Multimodal & Advanced
   - Port and update old multimodal/tutorial content; ensure examples use correct multimodal types.
   - Draft callbacks/configuration/performance with minimal but accurate examples.

6) Examples
   - Implement basic/debugging/persistence/patterns examples using OpenAI (`gpt-4.1-nano` default, fallback `mini` → `4.1`).
   - Implement optimization examples (parameter_tuning, prompt_tuning, reflective, pipelines) with tiny synthetic datasets.
   - Ensure clear error messages when `OPENAI_API_KEY` not set; no mock fallbacks.

7) Notebooks
   - Recreate 01–05 from old/notebooks with updated APIs and add 06 (pipelines_hybrid) and 07 (multimodal).
   - Ensure all rely on OpenAI `gpt-4.1-nano` by default with fallback order.

8) Cross‑linking and README
   - Update README references to docs paths; remove direct references to HybridOptimizer; describe hybrid via pipelines.

9) QA
   - Run `scripts/test_examples.sh` locally; validate notebook execution order.
   - Spot‑check docs code snippets by copy‑pasting into a REPL.

Open Questions / Follow‑ups
- Do we want mkdocs (searchable site) now or keep plain Markdown? If yes, add mkdocs.yml and a simple theme later.
- API reference generation: consider pdoc/pydoctor later; for now, curated reference index in docs.
- Include a small sample dataset file for optimization examples or generate inline in code?
