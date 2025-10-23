# Performance

Tips to balance speed, cost, and quality.

Streaming
- `await mod.stream(**inputs)` yields raw text chunks.
- `await mod.progressive_stream(**inputs)` yields partial structured outputs if adapter supports it.

Batching and concurrency
- Use `DatasetEvaluator(max_concurrency=N)` to parallelize evaluation during optimization.
- Keep `N` modest to avoid rate limits.

Token/cost management
- Prefer `gpt-4.1-nano` for prototyping; switch up for final quality.
- Control `max_tokens` and concise instructions.

Tuning knobs

| Area | Knob | Typical values | Notes |
|---|---|---|---|
| Generation | `temperature` | 0.0–1.0 | Higher = more diverse |
| Generation | `top_p` | 0.7–1.0 | Nucleus sampling cutoff |
| Generation | `max_tokens` | 32–512 | Cap output length |
| Requests | `stop` | list[str] | Early stop sequences |
| Optimization | `max_trials` | 5–50 | Limit trials per stage |
| Optimization | `Budget` | `time`, `patience` | Early stop controls |
| Concurrency | `max_concurrency` | 2–8 | In evaluators; mind rate limits |

Caching
- Enable simple LRU caching via module `config={"cache": True, "cache_size": 128}` when inputs repeat.

Usage metrics
- Predictions include token usage metadata when available. Log optimization runs with `OptimizationJSONLCallback` to compute aggregate cost metrics offline.

Links
- Previous: [Configuration](../advanced/configuration.md)
- Next: [Migration from DSPy](../guides/migration-from-dspy.md)
