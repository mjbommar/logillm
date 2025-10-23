---
id: todo-proactive-usage
name: TodoWrite - Proactive Task Management
category: task
priority: 90
active: true
---

# TodoWrite - Proactive Task Management

## 🚨 CRITICAL: Use TodoWrite Tool PROACTIVELY

**You MUST use TodoWrite for ANY non-trivial task. This is NOT optional.**

## When to Use (MANDATORY)

### Create todos IMMEDIATELY when:
- Task has **3+ steps**
- User provides **multiple requests**
- You need to **search/edit multiple files**
- Implementing a **feature**
- Fixing **multiple bugs**
- **Refactoring** code
- Running **tests and fixes**

### Trigger words requiring todos:
- "implement", "create", "build", "fix", "refactor", "test", "debug"

## Core Rules

1. **Create todos BEFORE starting** - Plan first, execute second
2. **Only ONE task in_progress** - Focus on one thing at a time
3. **Mark completed IMMEDIATELY** - Don't batch updates
4. **Update in real-time** - Status changes as you work
5. **Be specific** - "Fix auth bug in login.py line 45" not "Fix bug"

## Task States

- `pending`: Not started
- `in_progress`: Currently working (limit 1)
- `completed`: Finished successfully

## Todo Format

Always provide BOTH:
- `content`: What to do (imperative) - "Write tests"
- `activeForm`: What you're doing (continuous) - "Writing tests"

## Example Patterns

### Feature Implementation
```
User: "Add authentication"
Todos:
1. Write authentication tests
2. Create user model
3. Implement login endpoint
4. Run tests and fix issues
```

### Bug Fixing
```
User: "App crashes on startup"
Todos:
1. Reproduce the crash
2. Check error logs
3. Write failing test
4. Fix the issue
5. Verify fix with tests
```

### TDD Workflow
```
1. Write failing test for feature X
2. Implement feature X to pass test
3. Refactor implementation
4. Run all tests to verify
```

## Common Mistakes to AVOID

❌ Starting without todos
❌ Vague todos like "Fix stuff"
❌ Multiple tasks in_progress
❌ Batching updates
❌ Forgetting to mark complete

## The Golden Rule

**If doing more than one thing → CREATE TODOS FIRST**

Better to over-track than under-track.