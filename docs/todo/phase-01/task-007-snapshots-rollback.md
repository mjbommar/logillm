# Task 007: Snapshots & Rollback

Goal
- Provide `create_snapshot(...)` and `rollback_to_snapshot(...)` with validation.

Deliverables
- Snapshot store (memory + optional file); atomic rollback.

Steps
- Serialize validated config to bytes/hash; persist metadata.
- Implement rollback checks and events.

Acceptance Criteria
- Snapshot/rollback round-trips exact state; emits lifecycle events.

References
- docs/design/01-configuration.md §2.5
- AGENTS.md: Snapshot guidance

