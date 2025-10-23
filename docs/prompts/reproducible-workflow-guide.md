# Reproducible Software Development Workflow Guide

## Executive Summary

This guide provides a step-by-step, reproducible workflow for developing LogiLLM v5 using parallel agent orchestration, test-driven development, and comprehensive quality assurance.

## Core Principles

1. **Test-First**: Tests are written before any implementation
2. **Parallel Execution**: Maximize efficiency through parallel agent work
3. **Incremental Progress**: Small, verifiable steps forward
4. **Continuous Validation**: Every change is tested immediately
5. **Comprehensive Review**: Multiple perspectives before completion

## Workflow Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      PHASE PLANNING                          │
│  Review design docs → Identify tasks → Set dependencies     │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 PARALLEL TEST SPECIFICATION                  │
│     Launch N agents to specify tests for all N tasks        │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                   TEST INFRASTRUCTURE                        │
│    Set up pytest.ini, conftest.py, fixtures, test data     │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 PARALLEL TEST IMPLEMENTATION                 │
│        Write all test files (they will fail initially)      │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│               SEQUENTIAL IMPLEMENTATION                      │
│   Implement each task in dependency order to pass tests     │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    PARALLEL QA SUITE                        │
│  Run all quality checks simultaneously across all tasks     │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                   PARALLEL REVIEW BOARD                     │
│     Architecture, Security, Performance, Production reviews  │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    PHASE COMPLETION                         │
│        Update TODO.md, document lessons, celebrate!         │
└─────────────────────────────────────────────────────────────┘
```

## Step-by-Step Execution Guide

### Step 1: Phase Planning (30 minutes)

```bash
# 1. Review the design document
cat docs/design/[PHASE]-[name].md

# 2. List all tasks for the phase
ls docs/todo/phase-[PHASE]/task-*.md

# 3. Identify dependencies
grep -h "Dependencies" docs/todo/phase-[PHASE]/*.md

# 4. Create execution plan
echo "Phase [PHASE] Execution Plan" > phase_[PHASE]_plan.md
```

### Step 2: Parallel Test Specification (2-3 hours)

Launch all test specification agents simultaneously:

```markdown
# Single command to launch all test specs
Use Task tool with multiple parallel invocations:
- One test-specification agent per task
- All running simultaneously
- Each produces a test specification document
```

Expected output:
- `docs/specs/task-001-spec.md`
- `docs/specs/task-002-spec.md`
- ... (one per task)

### Step 3: Test Infrastructure Setup (1 hour)

Single agent to set up testing foundation:

```bash
# Create test structure
mkdir -p tests/{unit,integration,performance,resources}

# Create pytest configuration
cat > pytest.ini << EOF
[tool:pytest]
testpaths = tests
python_files = test_*.py
addopts = -v --strict-markers --cov=logillm --cov-report=term-missing
markers =
    unit: Unit tests
    integration: Integration tests
    performance: Performance tests
EOF

# Create shared fixtures
cat > tests/conftest.py << EOF
import pytest
from unittest.mock import Mock

@pytest.fixture
def mock_provider():
    return Mock()

@pytest.fixture
def test_config():
    return {"test": "config"}
EOF
```

### Step 4: Parallel Test Implementation (2-3 hours)

Launch all test implementation agents simultaneously:

```markdown
# Parallel test file creation
Each agent creates one test file based on specification
All tests will initially FAIL (no implementation yet)
This is expected and correct
```

Validation:
```bash
# Verify all tests fail appropriately
uv run pytest tests/ --tb=no | grep FAILED
# Should see all tests failing
```

### Step 5: Sequential Implementation (6-8 hours)

Implement tasks in dependency order:

```markdown
FOR each task in dependency_order:
    1. Run tests for this task (all fail)
    2. Implement minimal code to pass first test
    3. Run tests again (some pass)
    4. Continue until all tests pass
    5. Refactor if needed (tests still pass)
    6. Move to next task
```

Progress tracking:
```bash
# Watch test progress
watch -n 2 'uv run pytest tests/test_[component].py --tb=no'

# See coverage improving
uv run pytest tests/ --cov=logillm --cov-report=term-missing
```

### Step 6: Parallel Quality Assurance (1 hour)

Launch all QA checks simultaneously:

```bash
# Parallel QA execution
parallel -j 5 ::: \
    "uv run pytest tests/unit/" \
    "uv run pytest tests/integration/" \
    "uvx ty check logillm/" \
    "uvx ruff check logillm/" \
    "uvx bandit -r logillm/"

# Collect results
cat qa_results_*.log > qa_summary.log
```

### Step 7: Parallel Review Board (1-2 hours)

Launch all reviewers simultaneously:

```markdown
# Four parallel reviews
1. Architecture Review - Design compliance, patterns
2. Security Review - Vulnerability assessment
3. Performance Review - Benchmarks, efficiency
4. Production Review - Reliability, monitoring
```

### Step 8: Phase Completion (30 minutes)

Final steps:
```bash
# Update TODO.md
sed -i 's/\[ \] Phase [N]/[x] Phase [N]/' docs/todo/TODO.md

# Document lessons learned
cat >> docs/lessons/phase_[N].md << EOF
## What Worked
- [Success points]

## Challenges
- [Issues faced]

## Improvements for Next Phase
- [Recommendations]
EOF

# Generate metrics
python scripts/generate_phase_metrics.py --phase [N]
```

## Orchestration Templates

### Template 1: Simple Task

```markdown
<Task name="[Task Name]" subagent_type="general-purpose">
Implement [component] according to specification.

Requirements:
- Design: docs/design/[X].md §[Y]
- Tests: tests/test_[component].py
- Location: logillm/[module]/[component].py

Success Criteria:
- All tests pass
- Type checking passes
- Coverage > 90%
</Task>
```

### Template 2: Parallel Batch

```markdown
# Launch N tasks in parallel
<Task name="Task 1" subagent_type="general-purpose">
[Task 1 details]
</Task>

<Task name="Task 2" subagent_type="general-purpose">
[Task 2 details]
</Task>

... [Continue for all N tasks]
```

### Template 3: Sequential Chain

```markdown
# Task A (no dependencies)
<Task name="Task A" subagent_type="general-purpose">
[Implement foundation component]
</Task>

# Wait for Task A to complete, then:

# Task B (depends on A)
<Task name="Task B" subagent_type="general-purpose">
[Implement component that uses A]
</Task>
```

## Quality Gates

### Gate 1: Test Specification Complete
- [ ] All tasks have test specifications
- [ ] Test coverage planned > 90%
- [ ] Edge cases identified

### Gate 2: Tests Written
- [ ] All test files created
- [ ] Tests are comprehensive
- [ ] Tests initially fail (no implementation)

### Gate 3: Implementation Complete
- [ ] All tests pass
- [ ] No files > 500 lines
- [ ] Type annotations complete

### Gate 4: QA Passed
- [ ] Coverage > 90%
- [ ] No type errors
- [ ] No security issues
- [ ] Performance acceptable

### Gate 5: Reviews Approved
- [ ] Architecture approved
- [ ] Security approved
- [ ] Production readiness confirmed

## Metrics and Monitoring

### Phase Metrics
```yaml
Phase:
  Number: [X]
  Name: [Name]
  Tasks: [N]
  Duration:
    Test Specification: [X] hours
    Test Implementation: [Y] hours
    Code Implementation: [Z] hours
    QA & Review: [W] hours
    Total: [Sum] hours
  Quality:
    Test Coverage: [X]%
    Tests Passing: [Y]/[Total]
    Type Errors: [N]
    Security Issues: [N]
  Efficiency:
    Parallel Speedup: [X]x
    Rework Rate: [X]%
```

### Task Metrics
```yaml
Task:
  Number: [XXX]
  Name: [Name]
  Test-to-Code Ratio: [X]:1
  Implementation Iterations: [N]
  Review Cycles: [N]
  Time to Completion: [X] hours
```

## Troubleshooting Guide

### Problem: Tests Won't Pass
```bash
# 1. Check test expectations
uv run pytest tests/test_[component].py -xvs

# 2. Add debug output
import pdb; pdb.set_trace()

# 3. Verify implementation matches design
diff implementation.py design_requirements.md
```

### Problem: Circular Dependencies
```python
# Use dependency injection
class Component:
    def __init__(self, dependency=None):
        self.dependency = dependency or DefaultDependency()
```

### Problem: Performance Issues
```bash
# Profile the code
python -m cProfile -s cumtime component.py

# Find bottlenecks
uvx py-spy record -o profile.svg -- python script.py
```

## Best Practices

### 1. Parallel by Default
- Run independent tasks in parallel
- Use sequential only when dependencies require it
- Batch similar operations together

### 2. Test-First Always
- Never write implementation before tests
- Tests define the specification
- Use tests to drive design

### 3. Incremental Progress
- Small, verifiable steps
- Commit after each test passes
- Regular integration points

### 4. Continuous Validation
- Run tests continuously during development
- Check types and formatting frequently
- Monitor coverage trends

### 5. Comprehensive Documentation
- Document decisions in code
- Update API docs immediately
- Include examples that work

## Quick Reference Commands

```bash
# Development cycle
uvx ruff format .                      # Format code
uvx ruff check .                       # Lint code
uvx ty check .                         # Check types
uv run pytest                          # Run tests
uv run pytest --cov=logillm           # Check coverage

# Parallel execution
parallel -j 4 ::: "cmd1" "cmd2" "cmd3" "cmd4"

# Continuous testing
watch -n 2 'uv run pytest tests/test_current.py'

# Performance profiling
python -m cProfile -s cumtime script.py
python -m memory_profiler script.py

# Documentation
uv run sphinx-build docs/ docs/_build/

# Full validation
./scripts/validate_phase.sh [PHASE_NUMBER]
```

## Success Checklist

Before marking a phase complete:

- [ ] All tasks have test specifications
- [ ] Test infrastructure is set up
- [ ] All tests are written and initially fail
- [ ] All implementations make tests pass
- [ ] Test coverage exceeds 90%
- [ ] All type checks pass
- [ ] All linting passes
- [ ] Performance benchmarks met
- [ ] Security scan clean
- [ ] Architecture review approved
- [ ] Production readiness confirmed
- [ ] Documentation complete
- [ ] Examples working
- [ ] Phase TODO.md updated
- [ ] Lessons learned documented

## Conclusion

This workflow ensures:
1. **Reliability**: Comprehensive testing catches issues early
2. **Efficiency**: Parallel execution maximizes throughput
3. **Quality**: Multiple review stages ensure excellence
4. **Reproducibility**: Clear process can be followed by anyone
5. **Traceability**: Every decision and change is documented

Following this workflow, a 10-phase project with ~100 tasks can be completed efficiently with high quality and confidence.
