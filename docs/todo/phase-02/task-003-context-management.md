# Task 003: Context Management (sync/async)

Goal
- Provide `logging_context` and `async_logging_context` to attach request/session/user context.

Acceptance Criteria
- Context propagates across threads/async tasks; released on scope exit.

References
- docs/design/02-logging.md §2.2, §8 Shared Context

