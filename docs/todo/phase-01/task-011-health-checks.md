# Task 011: Health Checks

Goal
- Implement health check endpoints/utilities for config, providers, and logging.

Deliverables
- `logillm/config/health.py` with checks and aggregated status.

Steps
- Create checks for config loaded, provider credentials present, logging sinks operational.

Acceptance Criteria
- Single API returns OK/DEGRADED/ERROR with reasons; logs events.

References
- docs/design/01-configuration.md §11 System Health Monitoring
- docs/design/04-providers.md §10 Resource Lifecycle

