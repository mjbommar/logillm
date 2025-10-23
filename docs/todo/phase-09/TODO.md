# Phase 09 — Core Execution

Design source: docs/design/09-core-execution.md

- Phase Acceptance Criteria
  - Predict API (sync/async) and parallel execution implemented.
  - Advanced patterns operational; infrastructure (retry/callbacks/context) wired.
  - Usage/cost tracking verified; tests pass; docs updated.

- Testing Scope
  - Unit: predict paths, parallel schedulers, callbacks.
  - Integration: providers/adapters/tools interplay; cost tracking.
  - Performance: overhead, concurrency limits.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Predict API (sync/async) (task-001-predict-api.md)
- [ ] 002 — Parallel execution (task-002-parallel.md)
- [ ] 003 — Advanced patterns (n-completions/batch) (task-003-advanced-patterns.md)
- [ ] 004 — Infrastructure (retry/callbacks/context) (task-004-infrastructure.md)
- [ ] 005 — Usage/cost tracking (task-005-usage-cost.md)
- [ ] 006 — Testing & docs (task-006-testing-docs.md)
