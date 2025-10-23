# Task 004: Handlers — JSONL/Text/OpenTelemetry ✅

Goal
- Implement output handlers; JSONL preferred for ingestion; text for local dev; optional OTLP exporter. ✅

Deliverables
- Pluggable formatters for different output formats ✅
- Improved handlers with rotation, compression, and async support ✅
- OpenTelemetry integration (optional) ✅
- Full test coverage for handlers and formatters ✅

Implementation
- Created `logillm/logging/formatters.py` with:
  - TextFormatter with customizable templates ✅
  - JSONFormatter for structured output ✅
  - CompactFormatter for space-constrained environments ✅
  - ColorFormatter with ANSI color support ✅
  - TemplateFormatter for custom formats ✅
  - StructuredFormatter for key=value output ✅
  - FormatterChain for composing formatters ✅
- Created `logillm/logging/handlers.py` with:
  - Base Handler class with level filtering ✅
  - ConsoleHandler with color and format options ✅
  - FileHandler with rotation support via RotatingFileHandler ✅
  - JSONLHandler with rotation and compression ✅
  - AsyncHandler for high-throughput with queue management ✅
  - OpenTelemetryHandler (optional, with graceful degradation) ✅
  - Factory functions for configuration-based creation ✅
- Integrated new handlers with StructuredLogger in base.py ✅
- Added add_handler() method to StructuredLogger for custom handlers ✅
- Created comprehensive test suite (50 tests passing) ✅

Acceptance Criteria
- Switchable via config; performance within budgets; safe shutdown. ✅
- All handlers support level filtering ✅
- FileHandler and JSONLHandler support rotation ✅
- AsyncHandler provides queue management with backpressure ✅
- Formatters are pluggable and composable ✅
- OpenTelemetry is optional with graceful fallback ✅

Key Features
- **Flexible Formatting**: Multiple formatters for different use cases
- **Rotation Support**: Both file handlers support size-based rotation
- **Async Support**: AsyncHandler for high-throughput scenarios
- **Color Output**: Automatic TTY detection for colored console output
- **Thread Safety**: All handlers are thread-safe
- **Graceful Degradation**: OpenTelemetry works when available, falls back gracefully
- **Configuration-Driven**: Handlers can be created from config dictionaries

Example Usage
```python
# Console with colors
from logillm.logging import get_logger, ConsoleHandler

logger = get_logger("myapp")
logger.add_handler(ConsoleHandler(use_colors=True, format_style="compact"))

# JSONL with rotation
from logillm.logging.handlers import JSONLHandler

handler = JSONLHandler(
    "/var/log/app.jsonl",
    max_size_mb=100,
    max_files=5,
    compress_on_rotation=True
)
logger.add_handler(handler)

# Async handler for high throughput
from logillm.logging.handlers import AsyncHandler

async_handler = AsyncHandler(
    JSONLHandler("/var/log/async.jsonl"),
    queue_size=10000
)
await async_handler.start()
logger.add_handler(async_handler)
```

References
- docs/design/02-logging.md §2.5, §2.7, §11