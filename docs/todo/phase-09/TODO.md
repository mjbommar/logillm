# Phase 09 — Core Execution

Design source: docs/design/09-core-execution.md

- Phase Acceptance Criteria
  - Predict API (sync/async), parallel execution, and streaming implemented.
  - Advanced patterns operational; infrastructure (retry/callbacks/context) wired.
  - Usage/cost tracking verified; tests pass; docs updated.

- Testing Scope
  - Unit: predict paths, parallel schedulers, streaming hooks, callbacks.
  - Integration: providers/adapters/tools interplay; cost tracking.
  - Performance: overhead, concurrency limits, streaming latency.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Predict API (sync/async) (task-001-predict-api.md)
- [ ] 002 — Parallel execution (task-002-parallel.md)
- [ ] 003 — Streaming (task-003-streaming.md)
- [ ] 004 — Advanced patterns (n-completions/batch) (task-004-advanced-patterns.md)
- [ ] 005 — Infrastructure (retry/callbacks/context) (task-005-infrastructure.md)
- [ ] 006 — Usage/cost tracking (task-006-usage-cost.md)
- [ ] 007 — Testing & docs (task-007-testing-docs.md)
