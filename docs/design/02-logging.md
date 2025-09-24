# Logging and Observability: Requirements and Design

## Document Version
- **Version**: 1.0.0
- **Date**: 2025-09-23
- **Status**: Draft

## Executive Summary

This document defines the requirements and design for LogiLLM v5's logging and observability system, synthesized from research across DSPy and LogiLLM v1-v4. The proposed design combines an event-driven callback architecture with structured logging, comprehensive observability features, and production-ready security and performance optimizations. The system will provide complete visibility into LLM operations while maintaining high performance and minimal overhead.

## 1. Requirements

### 1.1 Functional Requirements

#### Core Logging Capabilities
- **FR-1.1**: Support multiple log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL) with environment-based control
- **FR-1.2**: Enable structured logging with multiple output formats (JSON, JSONL, text, compact)
- **FR-1.3**: Provide thread-safe and async-compatible logging operations
- **FR-1.4**: Support multiple output destinations (console, file, JSONL, external systems)
- **FR-1.5**: Enable log rotation, archival, and retention policies
- **FR-1.6**: Provide context propagation across operations (request IDs, correlation IDs)

#### Event and Callback System
- **FR-2.1**: Implement comprehensive event-driven callback system for all major operations
- **FR-2.2**: Support both synchronous and asynchronous callbacks
- **FR-2.3**: Enable priority-based callback execution
- **FR-2.4**: Provide callback registration at global and instance levels
- **FR-2.5**: Support event filtering and selective callback execution
- **FR-2.6**: Ensure callback failures don't affect main execution

#### Observability Features
- **FR-3.1**: Track complete LLM request/response cycles with metadata
- **FR-3.2**: Monitor token usage and calculate costs per provider
- **FR-3.3**: Capture execution traces with parent-child relationships
- **FR-3.4**: Record optimization runs with reproducible configuration
- **FR-3.5**: Support distributed tracing with correlation IDs
- **FR-3.6**: Enable real-time streaming observability

#### Performance Monitoring
- **FR-4.1**: Track operation latencies and throughput
- **FR-4.2**: Monitor system resources (CPU, memory, I/O)
- **FR-4.3**: Detect and log slow operations
- **FR-4.4**: Support adaptive sampling based on system load
- **FR-4.5**: Provide performance metrics aggregation

#### Security and Privacy
- **FR-5.1**: Mask sensitive data (API keys, PII) in logs
- **FR-5.2**: Support audit logging for compliance
- **FR-5.3**: Enable encryption for log storage
- **FR-5.4**: Provide configurable data retention policies
- **FR-5.5**: Support role-based log access control

### 1.2 Non-Functional Requirements

#### Performance
- **NFR-1.1**: Logging overhead must be less than 2% of operation time
- **NFR-1.2**: Support 10,000+ log events per second
- **NFR-1.3**: Async logging must not block main execution
- **NFR-1.4**: Memory usage for buffered logs must be bounded

#### Reliability
- **NFR-2.1**: Logging failures must not crash the application
- **NFR-2.2**: Support graceful degradation under high load
- **NFR-2.3**: Provide guaranteed delivery for critical logs
- **NFR-2.4**: Enable crash-safe log persistence

#### Usability
- **NFR-3.1**: Zero-configuration defaults that work out-of-the-box
- **NFR-3.2**: Simple API for common logging tasks
- **NFR-3.3**: Rich context in log messages for debugging
- **NFR-3.4**: Easy integration with external monitoring tools

#### Scalability
- **NFR-4.1**: Support horizontal scaling with log aggregation
- **NFR-4.2**: Handle multi-process and distributed deployments
- **NFR-4.3**: Efficient log storage with compression
- **NFR-4.4**: Support streaming and batch processing

### 1.3 Constraints

- Must integrate with Python's standard logging module
- Must support Python 3.10+ async/await patterns
<!-- Removed: no v4 backward-compatibility requirement for JSONL format. -->
- Must have minimal dependencies (only standard library for core)

## 2. Design

### 2.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Application Layer                      │
│              (User code emitting events)                  │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│               Event & Callback System                      │
│   - Event emission from all components                     │
│   - Callback registration and execution                    │
│   - Context propagation and enhancement                    │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│              Structured Logging Core                       │
│   - Log record creation and enrichment                     │
│   - Format adaptation (JSON, JSONL, text)                  │
│   - Sensitive data masking                                 │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│                  Output Handlers                           │
│   - Console handler with colors                            │
│   - File handlers with rotation                            │
│   - JSONL handler for structured logs                      │
│   - Async handler for high throughput                      │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│              External Integrations                         │
│   - OpenTelemetry export                                   │
│   - Monitoring systems (Prometheus, Grafana)               │
│   - Log aggregators (ELK, Splunk)                         │
└────────────────────────────────────────────────────────────┘
```

### 2.2 Core Components

#### 2.2.1 Event System

```python
from enum import Enum
from dataclasses import dataclass
from typing import Any, Optional
from datetime import datetime

class EventType(str, Enum):
    """Unified event types across all components"""

    # Lifecycle events (present tense for actions)
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    COMPONENT_START = "component_start"
    COMPONENT_STOP = "component_stop"

    # Module execution events
    MODULE_START = "module_start"         # Execution begins
    MODULE_END = "module_end"             # Execution completes
    MODULE_ERROR = "module_error"         # Execution error

    # Provider events
    PROVIDER_REQUEST = "provider_request"
    PROVIDER_RESPONSE = "provider_response"
    PROVIDER_ERROR = "provider_error"
    PROVIDER_RETRY = "provider_retry"

    # Optimization events
    OPTIMIZATION_START = "optimization_start"
    OPTIMIZATION_TRIAL = "optimization_trial"
    OPTIMIZATION_UPDATE = "optimization_update"
    OPTIMIZATION_END = "optimization_end"
    OPTIMIZATION_ERROR = "optimization_error"

    # Adapter events
    ADAPTER_PARSE_START = "adapter_parse_start"
    ADAPTER_PARSE_SUCCESS = "adapter_parse_success"
    ADAPTER_PARSE_FAILURE = "adapter_parse_failure"
    ADAPTER_FALLBACK = "adapter_fallback"

    # Error and validation events
    ERROR = "error"
    WARNING = "warning"
    VALIDATION_ERROR = "validation_error"

    # Performance and metrics
    PERFORMANCE_METRIC = "performance_metric"
    RESOURCE_USAGE = "resource_usage"

    # Configuration events
    CONFIG_CHANGE = "config_change"
    CONFIG_RELOAD = "config_reload"

    # Tool events
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"

@dataclass
class Event:
    """Base event structure"""
    type: EventType
    timestamp: datetime
    context_id: str
    parent_context_id: Optional[str]
    source: str
    data: dict[str, Any]
    metadata: dict[str, Any]
```

#### 2.2.2 Callback System

```python
from abc import ABC, abstractmethod
from enum import IntEnum

class Priority(IntEnum):
    """Callback execution priority"""
    LOWEST = 0
    LOW = 25
    NORMAL = 50
    HIGH = 75
    HIGHEST = 100

class Callback(ABC):
    """Base callback interface"""

    @abstractmethod
    async def on_event(self, event: Event) -> None:
        """Handle an event"""
        pass

    @property
    def priority(self) -> Priority:
        return Priority.NORMAL

    @property
    def event_types(self) -> set[EventType]:
        """Events this callback handles"""
        return set(EventType)
```

#### 2.2.3 Structured Logger

```python
from logging import LogRecord
import contextvars

# Context variables for async support
request_id_var = contextvars.ContextVar('request_id', default=None)
correlation_id_var = contextvars.ContextVar('correlation_id', default=None)

class StructuredLogger:
    """Thread-safe structured logger with context"""

    def __init__(self, name: str):
        self.name = name
        self._handlers: list[Handler] = []
        self._context_enhancers: list[ContextEnhancer] = []

    def log(self, level: str, message: str, **kwargs):
        """Log with structured data"""
        record = self._create_record(level, message, kwargs)
        record = self._enhance_context(record)
        record = self._mask_sensitive(record)
        self._emit(record)

    def _enhance_context(self, record: LogRecord) -> LogRecord:
        """Add context like request_id, correlation_id"""
        record.request_id = request_id_var.get()
        record.correlation_id = correlation_id_var.get()
        return record
```

### 2.3 Public API

#### 2.3.1 Logger Factory

```python
from typing import Optional

_logger_cache: dict[str, StructuredLogger] = {}

def get_logger(name: str = "logillm") -> StructuredLogger:
    """Get or create a logger instance.

    Args:
        name: Logger name for categorization (e.g., "errors", "optimization", "llm")

    Returns:
        StructuredLogger instance configured for the given name

    Examples:
        >>> logger = get_logger("errors")
        >>> logger.error("Something went wrong", extra={"context": "details"})
    """
    if name not in _logger_cache:
        _logger_cache[name] = StructuredLogger(name=name)
    return _logger_cache[name]
```

#### 2.3.2 Logger Methods

```python
class StructuredLogger:
    """Enhanced logger with event emission support."""

    def emit_event(self, event: Event) -> None:
        """Emit a structured event through the callback system.

        Args:
            event: Event object to emit

        Examples:
            >>> from logillm.logging import Event, EventType
            >>> event = Event(
            ...     type=EventType.ERROR,
            ...     timestamp=datetime.now(timezone.utc),
            ...     context_id=correlation_id_var.get(),
            ...     source="error_handler",
            ...     data={"error": str(exception)},
            ...     metadata={"severity": "error"}
            ... )
            >>> logger.emit_event(event)
        """
        # Process through callback system
        self.callback_manager.process_event(event)

        # Also log as structured record
        self.log(
            level=self._event_type_to_level(event.type),
            message=f"Event: {event.type}",
            extra=event.to_dict()
        )

    def _event_type_to_level(self, event_type: EventType) -> str:
        """Map event types to log levels."""
        mapping = {
            EventType.ERROR: "ERROR",
            EventType.PROVIDER_ERROR: "ERROR",
            EventType.VALIDATION_ERROR: "WARNING",
            EventType.OPTIMIZATION_ERROR: "ERROR",
            EventType.MODULE_START: "DEBUG",
            EventType.MODULE_END: "DEBUG",
            EventType.PROVIDER_REQUEST: "INFO",
            EventType.PROVIDER_RESPONSE: "INFO",
        }
        return mapping.get(event_type, "INFO")
```

### 2.4 Key Design Patterns

#### 2.4.1 Observer Pattern for Events
- **Pattern**: Event emitters and callback listeners
- **Benefit**: Loose coupling between components
- **Implementation**: Event bus with priority-based execution

#### 2.4.2 Chain of Responsibility for Log Processing
- **Pattern**: Pipeline of log processors and formatters
- **Benefit**: Flexible log enrichment and transformation
- **Implementation**: Handler chain with configurable processors

#### 2.4.3 Strategy Pattern for Output Formats
- **Pattern**: Pluggable formatters for different output types
- **Benefit**: Support multiple log formats without code changes
- **Implementation**: Formatter interface with JSON, JSONL, text implementations

#### 2.4.4 Context Pattern for Correlation
- **Pattern**: Context variables for async-safe context propagation
- **Benefit**: Automatic context enhancement across async boundaries
- **Implementation**: contextvars for request/correlation IDs

### 2.5 Logging Features

#### 2.5.1 LLM Observability

```python
class LLMLogger:
    """Specialized logger for LLM interactions"""

    def log_request(self,
                   provider: str,
                   model: str,
                   messages: list,
                   **kwargs):
        """Log LLM request with masking"""

    def log_response(self,
                    response: Any,
                    usage: dict,
                    latency_ms: float):
        """Log response with usage tracking"""

    def log_error(self,
                 error: Exception,
                 retry_count: int):
        """Log errors with context"""
```

#### 2.5.2 Optimization Tracking

```python
class OptimizationLogger:
    """JSONL logger for optimization runs"""

    def log_run_start(self, config: dict):
        """Log optimization run initialization"""

    def log_trial(self,
                  trial_id: str,
                  mutations: dict,
                  score: float,
                  metadata: dict):
        """Log individual trial results"""

    def log_run_end(self,
                   best_score: float,
                   best_config: dict):
        """Log optimization completion"""
```

#### 2.5.3 Performance Monitoring

```python
from dataclasses import dataclass

@dataclass
class PerformanceMetrics:
    """System performance metrics"""
    cpu_percent: float
    memory_mb: float
    latency_p50: float
    latency_p95: float
    latency_p99: float
    throughput_rps: float

class PerformanceMonitor:
    """Real-time performance monitoring"""

    def start_operation(self, operation_name: str) -> str:
        """Start timing an operation"""

    def end_operation(self, operation_id: str):
        """Complete operation and log metrics"""

    def get_metrics(self) -> PerformanceMetrics:
        """Get current performance metrics"""
```

### 2.6 Security and Privacy

#### 2.6.1 Data Masking

```python
class SensitiveDataMasker:
    """Mask PII and secrets in logs"""

    # Patterns to mask
    PATTERNS = {
        'api_key': r'(api[_-]?key|token|secret)["\s]*[:=]["\s]*([a-zA-Z0-9_-]+)',
        'email': r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
    }

    def mask(self, data: Any) -> Any:
        """Recursively mask sensitive data"""
        if isinstance(data, str):
            return self._mask_string(data)
        elif isinstance(data, dict):
            return {k: self.mask(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self.mask(item) for item in data]
        return data
```

#### 2.6.2 Audit Logging

```python
class AuditLogger:
    """Security audit trail logging"""

    def log_access(self, user_id: str, resource: str, action: str):
        """Log resource access"""

    def log_configuration_change(self, user_id: str, changes: dict):
        """Log configuration modifications"""

    def log_security_event(self, event_type: str, details: dict):
        """Log security-relevant events"""
```

### 2.7 Integration Patterns

#### 2.7.1 OpenTelemetry Integration

```python
class OTelExporter(Callback):
    """Export events to OpenTelemetry"""

    def __init__(self, endpoint: str):
        self.tracer = trace.get_tracer(__name__)
        self.meter = metrics.get_meter(__name__)

    async def on_event(self, event: Event):
        """Convert events to OTel spans/metrics"""
        if event.type in [EventType.MODULE_START, EventType.MODULE_END]:
            # Create span
            pass
        elif event.type == EventType.PERFORMANCE_METRIC:
            # Record metric
            pass
```

#### 2.7.2 Standard Library Integration

```python
import logging

class StandardLoggerBridge:
    """Bridge to Python's logging module"""

    def __init__(self, structured_logger: StructuredLogger):
        self.structured_logger = structured_logger
        self.logger = logging.getLogger(structured_logger.name)

    def emit(self, record: logging.LogRecord):
        """Convert standard log record to structured"""
        self.structured_logger.log(
            level=record.levelname,
            message=record.getMessage(),
            **record.__dict__
        )
```

## 3. Implementation Plan

### Phase 1: Core Foundation
- [ ] Implement Event and Callback base classes
- [ ] Create StructuredLogger with context support
- [ ] Implement basic handlers (console, file)
- [ ] Add sensitive data masking

### Phase 2: Event System
- [ ] Implement comprehensive event types
- [ ] Create callback manager with priorities
- [ ] Add async callback support
- [ ] Implement event filtering

### Phase 3: Observability Features
- [ ] Add LLM request/response logging
- [ ] Implement optimization tracking
- [ ] Create performance monitoring
- [ ] Add usage and cost tracking

### Phase 4: Output Handlers
- [ ] Implement JSONL handler with rotation
- [ ] Add async handler for high throughput
- [ ] Create formatter implementations
- [ ] Add compression and archival

### Phase 5: Integration & Testing
- [ ] OpenTelemetry integration
- [ ] Standard library bridge
- [ ] Comprehensive testing
- [ ] Performance benchmarking
- [ ] Documentation

## 4. Testing Strategy

### 4.1 Unit Tests
- Event emission and callback execution
- Context propagation across async boundaries
- Data masking effectiveness
- Handler and formatter functionality
- Performance monitoring accuracy

### 4.2 Integration Tests
- End-to-end logging flow
- Multi-handler output consistency
- Async operation handling
- External system integration
- Load and stress testing
- Use default integration models for emitting LLM events: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### 4.3 Performance Tests
- Logging overhead measurement
- Throughput benchmarking
- Memory usage validation
- Async performance verification

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## 6. Conclusion

The proposed logging and observability design combines the best patterns from DSPy and LogiLLM v1-v4, providing a comprehensive solution for LLM application monitoring. Key improvements include:

1. **Event-Driven Architecture**: Flexible callback system inspired by DSPy
2. **Structured Logging**: Rich context and metadata from v4
3. **Performance Monitoring**: Real-time metrics from v3-v4
4. **Security Features**: PII masking and audit logging from v4
5. **Modern Python**: Async-first design with contextvars
6. **Production Ready**: Thread-safe, performant, and reliable

This design provides the observability foundation needed for production LLM deployments while maintaining simplicity and extensibility.

## 7. References

- DSPy Callback and Logging System (reference/dspy)
- LogiLLM v1-v4 Logging Evolution (old/v1-v4)
- OpenTelemetry Python Documentation
- Python Logging Best Practices

## 8. Shared Context Management

### Unified Context Variables

All components share a common set of context variables for correlation and state management:

```python
# logillm/core/context.py
from contextvars import ContextVar
from typing import Optional
import uuid

# Request and correlation tracking
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)
correlation_id_var: ContextVar[Optional[str]] = ContextVar('correlation_id', default=None)
trace_id_var: ContextVar[Optional[str]] = ContextVar('trace_id', default=None)
span_id_var: ContextVar[Optional[str]] = ContextVar('span_id', default=None)

# User and session context
user_id_var: ContextVar[Optional[str]] = ContextVar('user_id', default=None)
session_id_var: ContextVar[Optional[str]] = ContextVar('session_id', default=None)
tenant_id_var: ContextVar[Optional[str]] = ContextVar('tenant_id', default=None)

# Execution context
module_stack_var: ContextVar[list[str]] = ContextVar('module_stack', default_factory=list)
provider_var: ContextVar[Optional[str]] = ContextVar('provider', default=None)
model_var: ContextVar[Optional[str]] = ContextVar('model', default=None)

# Feature flags and configuration
feature_flags_var: ContextVar[dict] = ContextVar('feature_flags', default_factory=dict)
config_overrides_var: ContextVar[dict] = ContextVar('config_overrides', default_factory=dict)

class LogiLLMContext:
    """Unified context management"""

    @classmethod
    def new_request(cls, request_id: str | None = None) -> str:
        """Start a new request context"""
        request_id = request_id or str(uuid.uuid4())
        request_id_var.set(request_id)
        correlation_id_var.set(request_id)  # Initially same as request
        return request_id

    @classmethod
    def new_correlation(cls) -> str:
        """Create a new correlation ID for sub-operations"""
        correlation_id = str(uuid.uuid4())
        correlation_id_var.set(correlation_id)
        return correlation_id

    @classmethod
    def get_context(cls) -> dict[str, Any]:
        """Get all context variables as dict"""
        return {
            'request_id': request_id_var.get(),
            'correlation_id': correlation_id_var.get(),
            'trace_id': trace_id_var.get(),
            'span_id': span_id_var.get(),
            'user_id': user_id_var.get(),
            'session_id': session_id_var.get(),
            'tenant_id': tenant_id_var.get(),
            'module_stack': list(module_stack_var.get()),
            'provider': provider_var.get(),
            'model': model_var.get(),
            'feature_flags': dict(feature_flags_var.get()),
            'config_overrides': dict(config_overrides_var.get()),
        }

    @classmethod
    @contextmanager
    def module_context(cls, module_name: str):
        """Context manager for module execution tracking"""
        stack = module_stack_var.get()
        new_stack = stack + [module_name]
        token = module_stack_var.set(new_stack)
        try:
            yield
        finally:
            module_stack_var.reset(token)
```

## 10. Appendix

### A. Event Type Reference

```python
# Complete event type hierarchy
EventType.MODULE_START       # Module execution begins
EventType.MODULE_END         # Module execution completes
EventType.PROVIDER_REQUEST   # LLM API request sent
EventType.PROVIDER_RESPONSE  # LLM API response received
EventType.PROVIDER_ERROR     # LLM API error occurred
EventType.OPTIMIZATION_START # Optimization run begins
EventType.OPTIMIZATION_TRIAL # Single trial executed
EventType.OPTIMIZATION_END   # Optimization completes
EventType.PERFORMANCE_METRIC # Performance data collected
EventType.ERROR             # General error event
```

### B. JSONL Output Example

```json
{"timestamp": "2025-09-23T10:15:30Z", "event_type": "module_start", "context_id": "abc123", "module": "Predict"}
{"timestamp": "2025-09-23T10:15:30Z", "event_type": "provider_request", "context_id": "abc123", "provider": "openai", "model": "gpt-4"}
{"timestamp": "2025-09-23T10:15:31Z", "event_type": "provider_response", "context_id": "abc123", "usage": {"total_tokens": 150}, "latency_ms": 1234}
{"timestamp": "2025-09-23T10:15:31Z", "event_type": "module_end", "context_id": "abc123", "success": true, "duration_ms": 1250}
```

### C. Configuration Example

## 9. Performance SLAs

### Component-Specific Performance Requirements

The logging system must meet stringent performance requirements to avoid impacting application performance:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| Log event emission | < 0.1ms (p50), < 1ms (p95) | < 5ms | Async, non-blocking |
| Callback execution | < 0.5ms (p50), < 2ms (p95) | < 10ms | Per callback |
| Event serialization | < 0.1ms (p50), < 0.5ms (p95) | < 2ms | JSON/JSONL formatting |
| PII masking | < 0.2ms (p50), < 1ms (p95) | < 5ms | When enabled |
| **Throughput** |
| Events per second | > 50,000 | > 10,000 | Sustained rate |
| Batch write rate | > 100,000 events/sec | > 50,000 | Buffered writes |
| **Resource Usage** |
| Memory footprint | < 50MB | < 100MB | Including buffers |
| Buffer size | < 10MB | < 50MB | Event queue |
| CPU usage | < 2% | < 5% | During normal operation |
| **Reliability** |
| Event loss rate | < 0.001% | < 0.01% | Under normal load |
| Callback failure tolerance | 100% | 99.9% | Isolated failures |

### Performance Optimizations

1. **Async Processing**: All logging operations are non-blocking with async I/O
2. **Ring Buffer**: Lock-free ring buffer for high-throughput event queuing
3. **Batch Writing**: Events batched for efficient disk/network writes
4. **Lazy Formatting**: Message formatting deferred until write time
5. **Sampling**: Automatic sampling for high-frequency events
6. **Zero-Copy**: Minimize data copying in hot paths

### Monitoring

```python
class LoggingMetrics:
    """Track logging system performance"""

    def record_event_latency(self, duration_ms: float):
        metrics.histogram("logging.event.latency", duration_ms)

    def record_throughput(self, events_per_sec: float):
        metrics.gauge("logging.throughput", events_per_sec)

    def record_buffer_usage(self, percent: float):
        metrics.gauge("logging.buffer.usage", percent)

    def record_dropped_events(self, count: int):
        metrics.increment("logging.events.dropped", count)
```

```yaml
# Logging configuration (logging.yaml)
logging:
  level: INFO
  format: jsonl

  console:
    enabled: true
    level: WARNING

  file:
    enabled: true
    path: /var/log/logillm/app.log
    rotation:
      max_size_mb: 100
      max_files: 10

  jsonl:
    enabled: true
    path: /var/log/logillm/events.jsonl
    include_metadata: true

  performance:
    track_metrics: true
    slow_operation_threshold_ms: 1000
    sampling_strategy: adaptive

  security:
    mask_sensitive_data: true
    audit_logging: true
```

## 11. Metrics Collection Interface

### Unified Metrics System

```python
# logillm/core/metrics.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol
import time

@dataclass
class Metric:
    """A single metric measurement"""
    name: str
    value: float
    unit: str = ""
    tags: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

class MetricsCollector(Protocol):
    """Protocol for metrics collection backends"""

    def record(self, metric: Metric) -> None:
        """Record a single metric"""
        ...

    def increment(self, name: str, value: float = 1, tags: dict = None) -> None:
        """Increment a counter"""
        ...

    def gauge(self, name: str, value: float, tags: dict = None) -> None:
        """Set a gauge value"""
        ...

    def histogram(self, name: str, value: float, tags: dict = None) -> None:
        """Record a histogram value"""
        ...

    def timer(self, name: str, tags: dict = None):
        """Context manager for timing operations"""
        ...

class MetricsManager:
    """Central metrics management"""

    def __init__(self):
        self._collectors: list[MetricsCollector] = []
        self._metrics_buffer: list[Metric] = []
        self._flush_interval = 60  # seconds

    def add_collector(self, collector: MetricsCollector) -> None:
        """Add a metrics backend"""
        self._collectors.append(collector)

    def record(self, metric: Metric) -> None:
        """Record metric to all collectors"""
        # Add context tags
        metric.tags.update(LogiLLMContext.get_context())

        for collector in self._collectors:
            collector.record(metric)

        # Buffer for batch processing
        self._metrics_buffer.append(metric)

    @contextmanager
    def timer(self, name: str, tags: dict = None):
        """Time an operation"""
        start = time.perf_counter()
        try:
            yield
        finally:
            duration = time.perf_counter() - start
            self.record(Metric(
                name=f"{name}.duration",
                value=duration * 1000,  # Convert to ms
                unit="ms",
                tags=tags or {}
            ))

    def get_system_metrics(self) -> dict:
        """Get current system metrics"""
        import psutil

        process = psutil.Process()
        return {
            'memory_mb': process.memory_info().rss / 1024 / 1024,
            'cpu_percent': process.cpu_percent(),
            'thread_count': process.num_threads(),
            'open_files': len(process.open_files()),
        }
```
