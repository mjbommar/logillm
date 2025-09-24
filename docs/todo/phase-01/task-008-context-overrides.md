# Task 008: Scoped/Context Overrides

Goal
- Temporarily override config via context manager that automatically rolls back.

Deliverables
- `logging_context` compatible scope for config fields; thread/async safe.

Steps
- Implement context/async-context managers applying diff; register change callbacks.

Acceptance Criteria
- Overrides limited to scope; concurrent scopes isolated.

References
- docs/design/01-configuration.md §2.4
- docs/design/02-logging.md §8 Shared Context

