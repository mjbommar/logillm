# Task 003: Context Management (sync/async) ✅

Goal
- Provide `logging_context` and `async_logging_context` to attach request/session/user context. ✅

Deliverables
- Context managers for sync and async operations ✅
- Context variables that propagate across async boundaries ✅
- Automatic context inclusion in log records ✅

Implementation
- Created `logillm/logging/context.py` with:
  - 12 context variables (request_id, correlation_id, user_id, session_id, etc.) ✅
  - LogiLLMContext class with request/correlation management ✅
  - logging_context() - Synchronous context manager ✅
  - async_logging_context() - Asynchronous context manager ✅
  - module_context() - Module execution stack tracking ✅
  - enhance_with_context() - Automatic context enrichment ✅
- Integrated with StructuredLogger:
  - Automatically includes context in all log records ✅
  - Context values added to "extra" field ✅
  - Works seamlessly with both sync and async code ✅
- Thread safety:
  - Context variables are thread-local (no leakage) ✅
  - Each thread/async task has isolated context ✅
- Created comprehensive test suite (21 tests passing) ✅

Acceptance Criteria
- Context propagates across threads/async tasks; released on scope exit. ✅
- Context automatically included in log records ✅
- Thread-safe with no context leakage between threads ✅

Key Features
- **Request tracking**: Auto-generate or use custom request IDs
- **Correlation IDs**: Track related operations within requests
- **User/session context**: Attach user, session, and tenant information
- **Module stack**: Track execution flow through modules
- **Feature flags**: Override configuration per context
- **Async-first**: Full support for async/await patterns

Example Usage
```python
# Synchronous context
with logging_context(request_id="req_123", user_id="user_456"):
    logger.info("Processing request")  # Includes context

# Asynchronous context
async with async_logging_context(request_id="req_123"):
    await process_async()  # Context available in async tasks

# Module tracking
with LogiLLMContext.module_context("MyModule"):
    # Module added to execution stack
    pass
```

References
- docs/design/02-logging.md §2.2, §8 Shared Context

