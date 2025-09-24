# Task 005: LLM I/O Logging & Masking

Goal
- Add `LLMLogger` helpers to log request/response/error with masking and sampling.

Acceptance Criteria
- Redacts secrets; links events to execution context; emits usage metrics.

References
- docs/design/02-logging.md §2.5, §2.7
- docs/design/03-exception-errors.md §6 Observability

