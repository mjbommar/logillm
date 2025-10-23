# Glossary

Short definitions for key terms used throughout the book.

| Term | Meaning |
|---|---|
| Module | Executable unit (e.g., `Predict`) that takes inputs, calls a provider, and returns structured outputs. |
| Signature | Declarative I/O specification for a module: input fields, output fields, and optional instructions. |
| Adapter | Component that formats prompts and parses responses (Chat/JSON/XML/Markdown). |
| Provider | Bridge to an LLM backend (OpenAI). Handles requests, responses, and errors. |
| Demo | Few‑shot training example attached to a module (`inputs` and expected `outputs`). |
| Callback | Event subscriber that records module/provider/optimizer events (JSONL logging). |
| Objective | Optimization target composed of metrics and aggregation. |
| Metric | A single scoring function returning a float (0..1 or higher), e.g., accuracy. |
| Trial | A single candidate configuration evaluated by an optimizer. |
| Budget | Limits on an optimization run (e.g., max trials, time). |
| OptimizationResult | Aggregate of trials, best fitness, and the optimized module. |
