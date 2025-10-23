# Example: Complete Phase 01 Orchestration

This document demonstrates the complete orchestration workflow for Phase 01 (Configuration) using our test-driven, parallel-execution development process.

## Phase 01 Overview

- **Design Document**: `docs/design/01-configuration.md`
- **Tasks**: 13 tasks (001-013)
- **Dependencies**: None (first phase)
- **Key Components**: ConfigManager, Settings Schema, Environment Variables, Multi-source Loading

## Orchestration Execution

### Stage 1: Parallel Test Specification (All 13 Tasks)

```markdown
# Launch Test Specifications for Phase 01

We need to create comprehensive test specifications for all 13 configuration tasks. These will be developed in parallel for maximum efficiency.

<Task name="Test Spec Config Manager" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-001-config-manager.

Requirements from docs/design/01-configuration.md §2.1, §2.2:
- ConfigManager with single-load semantics
- Thread-safe operations
- Change history tracking
- Atomic load operations
- Idempotent initialization

Test Coverage Required:
- Unit: Lifecycle, concurrency, singleton pattern
- Integration: Bootstrap, dependency injection
- Performance: Load time < 100ms, concurrent access
</Task>

<Task name="Test Spec Settings Schema" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-002-settings-schema.

Requirements from docs/design/01-configuration.md §3:
- Pydantic BaseSettings models
- Nested configuration support
- Type validation
- Default values
- Secret masking

Test Coverage Required:
- Unit: Schema validation, type coercion, defaults
- Integration: Environment variable mapping
- Edge cases: Invalid types, missing required fields
</Task>

<Task name="Test Spec Env Var Mapping" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-003-env-var-mapping.

Requirements from docs/design/01-configuration.md §4:
- Environment variable parsing
- Prefix support (LOGILLM_*)
- Type conversion
- Nested object support via __ separator

Test Coverage Required:
- Unit: Parsing logic, type conversion
- Integration: OS environment reading
- Edge cases: Missing vars, invalid formats
</Task>

<Task name="Test Spec Multi-Source Loading" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-004-source-loading.

Requirements:
- Load from files (YAML, JSON, TOML)
- Environment variable override
- Code-based configuration
- Merge strategies

Test Coverage Required:
- Unit: File parsing, merge logic
- Integration: Multi-source priority
- Performance: Large config files
</Task>

<Task name="Test Spec Validation Strategy" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-005-validation-strategy.

Requirements:
- Schema validation
- Business rule validation
- Validation error aggregation
- Clear error messages

Test Coverage Required:
- Unit: Validation rules
- Integration: Full config validation
- Error scenarios: Multiple validation failures
</Task>

<Task name="Test Spec Change Tracking" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-006-change-tracking.

Requirements:
- Change history with timestamps
- Change source tracking
- Diff generation
- History limits

Test Coverage Required:
- Unit: History recording, diff calculation
- Integration: Multi-source changes
- Performance: History with 1000+ changes
</Task>

<Task name="Test Spec Snapshots" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-007-snapshots-rollback.

Requirements:
- Configuration snapshots
- Rollback to previous state
- Named snapshots
- Snapshot persistence

Test Coverage Required:
- Unit: Snapshot creation, rollback logic
- Integration: Persistence layer
- Edge cases: Rollback failures
</Task>

<Task name="Test Spec Context Overrides" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-008-context-overrides.

Requirements:
- Scoped configuration overrides
- Context managers
- Thread-local storage
- Override stacking

Test Coverage Required:
- Unit: Override logic, context management
- Integration: Async context support
- Concurrency: Thread safety
</Task>

<Task name="Test Spec Export/Import" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-009-export-import.

Requirements:
- Export to YAML/JSON/TOML
- Import with validation
- Format detection
- Schema migration

Test Coverage Required:
- Unit: Serialization, deserialization
- Integration: Round-trip testing
- Edge cases: Format mismatches
</Task>

<Task name="Test Spec Bootstrap" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-010-bootstrap-init.

Requirements:
- Application bootstrap sequence
- Dependency injection setup
- Configuration validation on startup
- Graceful failure handling

Test Coverage Required:
- Unit: Bootstrap steps
- Integration: Full application startup
- Error scenarios: Missing config, invalid setup
</Task>

<Task name="Test Spec Health Checks" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-011-health-checks.

Requirements:
- Configuration health status
- Validation status reporting
- Missing required fields detection
- Health check endpoint

Test Coverage Required:
- Unit: Health check logic
- Integration: HTTP endpoint
- Monitoring: Metrics emission
</Task>

<Task name="Test Spec Performance SLAs" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-012-performance-sla.

Requirements:
- Load time < 100ms
- Update time < 10ms
- Memory usage < 10MB
- Concurrent access support

Test Coverage Required:
- Performance: Benchmark tests
- Load: 1000+ concurrent reads
- Memory: Profiling tests
</Task>

<Task name="Test Spec Documentation" subagent_type="general-purpose">
Use the test-developer-agent to create test specifications for task-013-tests-docs.

Requirements:
- API documentation
- Usage examples
- Migration guide
- Configuration reference

Test Coverage Required:
- Documentation: Completeness checks
- Examples: All run without errors
- Integration: Doc generation
</Task>
```

### Stage 2: Test Infrastructure Setup

After test specifications are complete:

```markdown
# Set Up Test Infrastructure for Phase 01

<Task name="Test Infrastructure" subagent_type="general-purpose">
Create the test infrastructure for configuration module testing.

Required Setup:
1. Create tests/conftest.py with fixtures:
   - mock_config_files (YAML, JSON, TOML samples)
   - mock_environment (controlled env vars)
   - temp_config_dir (isolated file system)
   - mock_providers (for integration tests)

2. Create tests/resources/config/:
   - valid_config.yaml
   - invalid_config.yaml
   - nested_config.json
   - env_override.toml

3. Set up pytest.ini:
   - Mark categories: unit, integration, performance
   - Coverage targets: 90%
   - Test paths configuration

4. Create performance benchmark baselines:
   - Load time benchmarks
   - Memory usage baselines
   - Concurrency test setup
</Task>
```

### Stage 3: Test Implementation (Parallel)

Implement all test files based on specifications:

```markdown
# Implement All Test Suites

<Task name="Implement Config Manager Tests" subagent_type="general-purpose">
Implement tests/test_config_manager.py based on specifications.

Must include:
- test_singleton_pattern()
- test_thread_safety()
- test_atomic_load()
- test_change_history()
- test_concurrent_access()
</Task>

<Task name="Implement Settings Schema Tests" subagent_type="general-purpose">
Implement tests/test_settings_schema.py based on specifications.

Must include:
- test_pydantic_validation()
- test_nested_config()
- test_type_coercion()
- test_secret_masking()
- test_default_values()
</Task>

[... Continue for all 13 test files ...]
```

### Stage 4: Sequential Implementation

Implement components in dependency order:

```markdown
# Task 001: Implement ConfigManager Core

<Task name="Implement ConfigManager" subagent_type="general-purpose">
Use the implementation-agent to implement ConfigManager.

Current state:
- Tests written: tests/test_config_manager.py (all failing)
- Design spec: docs/design/01-configuration.md §2

Implementation requirements:
1. Make all tests in tests/test_config_manager.py pass
2. File location: logillm/config/manager.py
3. Must be under 500 lines
4. Full type annotations
5. Thread-safe singleton pattern

Run tests continuously:
```bash
# Watch tests while implementing
watch -n 2 'uv run pytest tests/test_config_manager.py --tb=short'
```
</Task>

# After Task 001 passes, continue with Task 002

<Task name="Implement Settings Schema" subagent_type="general-purpose">
Use the implementation-agent to implement Settings Schema.

Current state:
- Tests written: tests/test_settings_schema.py (all failing)
- ConfigManager implemented and working
- Design spec: docs/design/01-configuration.md §3

Implementation requirements:
1. Make all tests in tests/test_settings_schema.py pass
2. File location: logillm/config/schema.py
3. Use Pydantic BaseSettings
4. Support nested configuration
5. Integrate with ConfigManager from task-001
</Task>

[... Continue sequentially through all tasks ...]
```

### Stage 5: Parallel Quality Assurance

Run all QA checks in parallel after implementation:

```markdown
# Comprehensive QA for Phase 01

<Task name="QA Unit Tests" subagent_type="general-purpose">
Run all unit tests for configuration module:

```bash
uv run pytest tests/unit/configuration/ -v --cov=logillm.config --cov-report=term-missing
```

Required: >90% coverage, all tests passing
</Task>

<Task name="QA Integration Tests" subagent_type="general-purpose">
Run integration tests:

```bash
uv run pytest tests/integration/config/ -v
```

Verify: All integration points working
</Task>

<Task name="QA Performance Tests" subagent_type="general-purpose">
Run performance benchmarks:

```bash
uv run pytest tests/performance/ --benchmark-only
```

Verify: Meets SLAs from task-012
</Task>

<Task name="QA Type Checking" subagent_type="general-purpose">
Run type checker:

```bash
uvx ty check logillm/config/
```

Required: No type errors
</Task>

<Task name="QA Security Scan" subagent_type="general-purpose">
Run security analysis:

```bash
uvx bandit -r logillm/config/
uvx safety check
```

Required: No high/critical vulnerabilities
</Task>
```

### Stage 6: Review Board (Parallel)

Final review by specialized agents:

```markdown
# Review Board for Phase 01

<Task name="Architecture Review" subagent_type="general-purpose">
Review configuration module architecture:

Checklist:
- [ ] Follows design document
- [ ] Clean separation of concerns
- [ ] Proper abstraction levels
- [ ] Dependency injection ready
- [ ] Extension points available

Focus areas:
- ConfigManager singleton implementation
- Settings schema organization
- Validation strategy pattern
- Change tracking mechanism
</Task>

<Task name="Production Readiness Review" subagent_type="general-purpose">
Verify production readiness:

Checklist:
- [ ] Error handling comprehensive
- [ ] Logging appropriate
- [ ] Monitoring hooks present
- [ ] Documentation complete
- [ ] Migration path clear
- [ ] Backward compatibility maintained

Critical checks:
- Graceful degradation
- Secret handling
- Performance under load
</Task>

<Task name="Security Review" subagent_type="general-purpose">
Security audit of configuration module:

Checklist:
- [ ] No secrets in logs
- [ ] Environment variable sanitization
- [ ] File permission checks
- [ ] Injection attack prevention
- [ ] Sensitive data masking

Specific concerns:
- Config file parsing vulnerabilities
- Environment variable injection
- YAML deserialization safety
</Task>
```

## Success Metrics

### Phase-Level Metrics
```yaml
Phase 01 Completion:
  Tasks Completed: 13/13
  Test Coverage: 94.2%
  Performance:
    Config Load Time: 47ms (target: <100ms) ✓
    Update Time: 3ms (target: <10ms) ✓
    Memory Usage: 4.3MB (target: <10MB) ✓
  Quality:
    Type Errors: 0
    Linting Issues: 0
    Security Issues: 0
  Documentation:
    API Docs: Complete
    Examples: 12 working examples
    Migration Guide: Complete
```

### Task-Level Tracking
```markdown
| Task | Test Dev | Test Impl | Implementation | QA Pass | Review | Time |
|------|----------|-----------|----------------|---------|--------|------|
| 001  | ✓ 45min  | ✓ 30min   | ✓ 90min        | ✓       | ✓      | 3.5h |
| 002  | ✓ 30min  | ✓ 25min   | ✓ 60min        | ✓       | ✓      | 2.5h |
| 003  | ✓ 35min  | ✓ 20min   | ✓ 45min        | ✓       | ✓      | 2.0h |
| ...  | ...      | ...       | ...            | ...     | ...    | ...  |
| 013  | ✓ 20min  | ✓ 15min   | ✓ 30min        | ✓       | ✓      | 1.5h |

Total Phase Time: 28 hours (parallel execution reduced from ~50 hours sequential)
```

## Lessons Learned

### What Worked Well
1. **Parallel test specification** - 13x speedup for test design
2. **Test-first approach** - Clear contracts, fewer bugs
3. **Incremental implementation** - Steady progress, easy debugging
4. **Parallel QA** - Fast feedback, comprehensive coverage

### Areas for Improvement
1. **Dependency management** - Need better tracking of inter-task dependencies
2. **Test data sharing** - Could reuse fixtures across test files
3. **Review automation** - Some review checks could be automated

## Reproducibility Checklist

To reproduce Phase 01 development:

- [ ] Design document reviewed (01-configuration.md)
- [ ] All 13 test specifications created
- [ ] Test infrastructure set up
- [ ] All test files implemented (initially failing)
- [ ] Components implemented in dependency order
- [ ] Each component makes its tests pass
- [ ] All QA checks pass
- [ ] Review board approvals obtained
- [ ] Documentation complete
- [ ] Phase marked complete in TODO.md

## Commands for Quick Execution

```bash
# Full phase test suite
uv run pytest tests/config/ -v

# Coverage report
uv run pytest tests/config/ --cov=logillm.config --cov-report=html

# Type checking
uvx ty check logillm/config/

# Quality checks
uvx ruff check logillm/config/
uvx ruff format logillm/config/

# Performance
uv run pytest tests/performance/ --benchmark-only

# Documentation build
uv run sphinx-build docs/ docs/_build/

# Full validation
./scripts/validate_phase_01.sh
```

This example demonstrates the complete workflow for a single phase. The same pattern applies to all phases, with adjustments for phase-specific requirements and dependencies.
