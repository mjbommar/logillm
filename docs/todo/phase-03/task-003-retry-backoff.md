# Task 003: Retry & Backoff Policies

Goal
- Implement `RetryHandler` (tenacity-based) and `create_wait_retry_after` with provider-aware policies.

Acceptance Criteria
- Honors configured retryable exceptions and status codes; never retries quota/usage limit.

References
- docs/design/03-exception-errors.md §3, §4
- AGENTS.md: Retry and Streaming

