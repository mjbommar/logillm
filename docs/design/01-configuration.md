# Configuration Management: Requirements and Design

## Document Version
- **Version**: 1.0.0
- **Date**: 2025-09-23
- **Status**: Draft

## Executive Summary

This document defines the requirements and design for LogiLLM v5's configuration management system, synthesized from comprehensive research across DSPy and LogiLLM v1-v4. The proposed design combines the best patterns observed while addressing identified weaknesses to create a production-ready, type-safe, and developer-friendly configuration system.

## 1. Requirements

### 1.1 Functional Requirements

#### Core Configuration Capabilities
- **FR-1.1**: Support hierarchical configuration with clear separation of concerns (app, providers, hyperparameters)
- **FR-1.2**: Enable configuration from multiple sources (files, environment variables, runtime)
- **FR-1.3**: Provide thread-safe concurrent access to configuration values
- **FR-1.4**: Support configuration profiles for different environments (development, testing, production)
- **FR-1.5**: Enable dynamic runtime configuration updates with validation
- **FR-1.6**: Provide configuration persistence and serialization (JSON, YAML, TOML)

#### Type Safety and Validation
- **FR-2.1**: Enforce type safety at compile-time and runtime using Pydantic v2
- **FR-2.2**: Validate all configuration values with field-level and model-level validators
- **FR-2.3**: Provide clear, actionable error messages for configuration issues
- **FR-2.4**: Support complex validation rules including cross-field dependencies
- **FR-2.5**: Enable custom validation functions for domain-specific constraints

#### Provider Management
- **FR-3.1**: Support multiple LLM provider configurations (OpenAI, Anthropic, Google, custom)
- **FR-3.2**: Handle provider-specific parameter mappings and constraints
- **FR-3.3**: Manage API keys securely without exposure in logs or serialization
- **FR-3.4**: Support provider health checking and failover configurations
- **FR-3.5**: Enable provider capability detection and constraint enforcement

#### Change Management
- **FR-4.1**: Track all configuration changes with complete audit trail
- **FR-4.2**: Support configuration snapshots for point-in-time restoration
- **FR-4.3**: Enable rollback to previous configuration states
- **FR-4.4**: Provide change notification callbacks for reactive updates
- **FR-4.5**: Record change source attribution (file, env, runtime, default)

### 1.2 Non-Functional Requirements

#### Performance
- **NFR-1.1**: Configuration access must be O(1) for read operations
- **NFR-1.2**: Configuration loading must complete within 100ms for typical configs
- **NFR-1.3**: Thread-safe operations must minimize lock contention
- **NFR-1.4**: Memory overhead must be less than 10MB for typical configurations

#### Usability
- **NFR-2.1**: Simple, intuitive API with minimal boilerplate
- **NFR-2.2**: IDE-friendly with full type hints and autocomplete support
- **NFR-2.3**: Self-documenting configuration with field descriptions
- **NFR-2.4**: Sensible defaults that work out-of-the-box

#### Reliability
- **NFR-3.1**: Graceful degradation when optional configurations are missing
- **NFR-3.2**: Atomic configuration updates (all-or-nothing)
- **NFR-3.3**: Configuration validation before application startup
- **NFR-3.4**: Recovery from corrupted configuration files

#### Security
- **NFR-4.1**: API keys and secrets must never appear in logs or exports
- **NFR-4.2**: Support for encrypted configuration values
- **NFR-4.3**: Validation of security constraints in production environments
- **NFR-4.4**: Audit logging for security-critical configuration changes

### 1.3 Constraints

- Must use Pydantic v2 for configuration models (aligns with Pydantic AI)
- Must support Python 3.10+ (modern Python requirement)
- Must have minimal dependencies (core principle of LogiLLM)
 - No backward-compatibility or migration requirement to LogiLLM v4 or DSPy

## 2. Design

### 2.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    Application Layer                      │
│         (User code accessing configuration)               │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│                Configuration Manager                       │
│   (Thread-safe singleton with property access)             │
│   - Global instance management                             │
│   - Change tracking and notifications                      │
│   - Snapshot and rollback capabilities                     │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│              Configuration Models (Pydantic)               │
│   - ApplicationConfig                                      │
│   - HyperparameterConfig                                   │
│   - ProviderRegistry                                       │
│   - Validation and type safety                             │
└────────────────────────┬──────────────────────────────────┘
                         │
┌────────────────────────▼──────────────────────────────────┐
│                 Multi-Source Loader                        │
│   - ProfileLoader (built-in profiles)                      │
│   - FileLoader (YAML, JSON, TOML)                         │
│   - EnvironmentLoader (env vars + .env)                    │
│   - Priority-based merging                                 │
└────────────────────────────────────────────────────────────┘
```

### 2.2 Core Components

#### 2.2.1 Base Configuration Foundation

```python
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Any, Optional
from datetime import datetime, timezone
from enum import Enum

class Environment(str, Enum):
    """Deployment environments"""
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"

class ConfigurationProfile(str, Enum):
    """Built-in configuration profiles"""
    DEFAULT = "default"
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"
    HIGH_PERFORMANCE = "high_performance"
    LOW_RESOURCE = "low_resource"

class BaseLogillmSettings(BaseSettings):
    """Base configuration class for all LogiLLM settings"""

    model_config = SettingsConfigDict(
        env_prefix="LOGILLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        validate_assignment=True,  # Runtime validation
        arbitrary_types_allowed=True,
        extra="ignore"  # Ignore unknown fields from .env
    )

    # Metadata fields
    profile: ConfigurationProfile = Field(
        default=ConfigurationProfile.DEFAULT,
        description="Configuration profile for preset values"
    )
    environment: Environment = Field(
        default=Environment.DEVELOPMENT,
        description="Deployment environment"
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode"
    )
    config_version: str = Field(
        default="5.0.0",
        description="Configuration schema version"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Configuration creation timestamp"
    )
```

#### 2.2.2 Error Handling Configuration

```python
from dataclasses import dataclass

@dataclass
class RetryConfig:
    """Configuration for retry behavior"""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
    backoff_strategy: str = "exponential"  # "immediate", "linear", "exponential"

@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker"""
    enabled: bool = True
    failure_threshold: int = 5
    timeout: float = 60.0
    half_open_attempts: int = 3

class ErrorHandlingConfig(BaseLogillmSettings):
    """Error handling configuration"""

    mask_secrets: bool = Field(
        default=True,
        description="Automatically mask secrets in error contexts"
    )
    max_context_size: int = Field(
        default=10000,
        description="Maximum size of error context data"
    )
    include_traceback_in_production: bool = Field(
        default=False,
        description="Include full traceback in production errors"
    )

    # Retry configuration
    retry: RetryConfig = Field(
        default_factory=RetryConfig,
        description="Default retry configuration"
    )

    # Circuit breaker configuration
    circuit_breaker: CircuitBreakerConfig = Field(
        default_factory=CircuitBreakerConfig,
        description="Circuit breaker configuration"
    )

    # PII fields to mask
    pii_fields: set[str] = Field(
        default={"api_key", "password", "token", "secret", "email", "phone"},
        description="Fields to automatically mask in errors"
    )
```

#### 2.2.3 Application Configuration

```python
class ApplicationConfig(BaseLogillmSettings):
    """Application-level configuration"""

    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration"
    )
    security: SecurityConfig = Field(
        default_factory=SecurityConfig,
        description="Security settings"
    )
    performance: PerformanceConfig = Field(
        default_factory=PerformanceConfig,
        description="Performance tuning"
    )
    error_handling: ErrorHandlingConfig = Field(
        default_factory=ErrorHandlingConfig,
        description="Error handling configuration"
    )
    features: dict[str, bool] = Field(
        default_factory=dict,
        description="Feature flags"
    )
```

#### 2.2.3 Configuration Manager

```python
from threading import RLock
from contextlib import contextmanager
from typing import Protocol

class ConfigurationManager:
    """Thread-safe singleton configuration manager"""

    _instance: Optional['ConfigurationManager'] = None
    _lock: RLock = RLock()

    def __new__(cls) -> 'ConfigurationManager':
        """Singleton pattern with double-checked locking"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize only once"""
        if not hasattr(self, '_initialized'):
            self._initialized = True
            self._app_config = ApplicationConfig()
            self._hyperparameters = HyperparameterConfig()
            self._providers = ProviderRegistry()
            self._change_history: list[ConfigurationChange] = []
            self._snapshots: dict[str, ConfigurationSnapshot] = {}
            self._callbacks: list[ChangeCallback] = []
            self._reader_writer_lock = ReaderWriterLock()

    @property
    def app(self) -> ApplicationConfig:
        """Thread-safe read access to application config"""
        with self._reader_writer_lock.read():
            return self._app_config

    @contextmanager
    def context(self, **overrides):
        """Context manager for temporary configuration changes"""
        # Similar to DSPy but with better type safety
        original = self._create_snapshot()
        try:
            self._apply_overrides(overrides)
            yield self
        finally:
            self._restore_snapshot(original)
```

### 2.3 Key Design Patterns

#### 2.3.1 Singleton with Thread Safety
- **Pattern**: Double-checked locking singleton for global configuration
- **Benefit**: Single source of truth with optimal performance
- **Implementation**: Thread-safe initialization with reader-writer locks for concurrent access

#### 2.3.2 Builder Pattern for Complex Configurations
- **Pattern**: Step-by-step configuration construction
- **Benefit**: Validates partial configurations during construction
- **Implementation**: Fluent API for configuration building

#### 2.3.3 Strategy Pattern for Loading
- **Pattern**: Pluggable loaders with priority-based merging
- **Benefit**: Extensible configuration sources
- **Implementation**: LoaderProtocol with multiple implementations

#### 2.3.4 Observer Pattern for Changes
- **Pattern**: Callbacks for configuration change notifications
- **Benefit**: Reactive updates to configuration changes
- **Implementation**: ChangeCallback protocol with event dispatching

### 2.4 Configuration Flow

#### 2.4.1 Initialization Flow

```mermaid
graph TD
    A[Application Start] --> B[Create ConfigurationManager]
    B --> C[Load Default Profile]
    C --> D[Load Configuration Files]
    D --> E[Apply Environment Variables]
    E --> F[Validate Complete Configuration]
    F --> G{Validation OK?}
    G -->|Yes| H[Configuration Ready]
    G -->|No| I[Report Errors and Exit]
```

#### 2.4.2 Runtime Update Flow

```mermaid
graph TD
    A[Update Request] --> B[Acquire Write Lock]
    B --> C[Create Snapshot]
    C --> D[Apply Changes]
    D --> E[Validate New Configuration]
    E --> F{Valid?}
    F -->|Yes| G[Record Change]
    F -->|No| H[Rollback to Snapshot]
    G --> I[Notify Callbacks]
    H --> J[Raise Validation Error]
    I --> K[Release Lock]
    J --> K
```

### 2.5 API Design

#### 2.5.1 Simple Usage API

```python
from logillm import config

# Global access (most common)
temperature = config.hyperparameters.model.temperature
provider = config.providers.get_default()

# Runtime updates
config.update(model__temperature=0.8)

# Context manager for temporary changes
with config.context(model__temperature=0.0):
    # Use different temperature temporarily
    result = await agent.run(...)
```

#### 2.5.2 Advanced Usage API

```python
# Load from custom sources
config.load_from_file("custom_config.yaml")
config.load_from_env(prefix="MYAPP_")

# Change tracking
config.on_change("hyperparameters.model.*", callback)

# Snapshots and rollback
snapshot_id = config.create_snapshot("before_experiment")
# ... make changes ...
config.rollback_to_snapshot(snapshot_id)

# Export configuration
config.export("config_backup.json", exclude_secrets=True)
```

### 2.6 Validation Strategy

#### 2.6.1 Multi-Level Validation

1. **Schema Validation**: Pydantic model validation at parse time
2. **Business Logic Validation**: Custom validators for domain constraints
3. **Environment Validation**: Environment-specific rules (e.g., no debug in production)
4. **Provider Validation**: Provider-specific parameter constraints
5. **Cross-Field Validation**: Dependencies between configuration fields

#### 2.6.2 Validation Error Handling

```python
class ConfigurationError(Exception):
    """Base exception for configuration errors"""

    def __init__(self, message: str, field_path: str = None, details: dict = None):
        super().__init__(message)
        self.field_path = field_path
        self.details = details or {}

    def __str__(self):
        parts = [self.args[0]]
        if self.field_path:
            parts.append(f"Field: {self.field_path}")
        if self.details:
            parts.append(f"Details: {self.details}")
        return " | ".join(parts)
```

### 2.7 Security Considerations

#### 2.7.1 Secret Management
- API keys stored using Pydantic's `SecretStr` type
- Secrets excluded from serialization and logging
- Support for external secret providers (environment, vaults)

#### 2.7.2 Production Constraints
- Enforce security settings in production environment
- Require API key rotation policies
- Audit logging for configuration changes

### 2.8 Performance Optimizations

#### 2.8.1 Caching Strategy
- Cache validated configuration objects
- Lazy loading for expensive configurations
- Memoization of computed properties

#### 2.8.2 Lock Optimization
- Reader-writer locks for concurrent read access
- Lock-free reads for immutable configurations
- Fine-grained locking for independent sections

## 3. Implementation Plan

### Phase 1: Core Foundation
- [ ] Implement BaseLogillmSettings with Pydantic v2
- [ ] Create basic ApplicationConfig, HyperparameterConfig
- [ ] Implement singleton ConfigurationManager
- [ ] Add basic validation framework

### Phase 2: Multi-Source Loading
- [ ] Implement LoaderProtocol and base loaders
- [ ] Add ProfileLoader with built-in profiles
- [ ] Add FileLoader for YAML/JSON/TOML
- [ ] Add EnvironmentLoader with .env support
- [ ] Implement priority-based merging

### Phase 3: Advanced Features
- [ ] Add thread-safe reader-writer locks
- [ ] Implement change tracking and callbacks
- [ ] Add snapshot and rollback functionality
- [ ] Create context manager for temporary changes

### Phase 4: Provider Integration
- [ ] Implement ProviderRegistry
- [ ] Add provider-specific configurations
- [ ] Add provider validation and constraints
- [ ] Implement secure secret handling

### Phase 5: Testing and Documentation
 - [ ] Comprehensive unit tests
 - [ ] Integration tests with real configurations
 - [ ] Performance benchmarks
 - [ ] Complete API documentation

## 4. Testing Strategy

### 4.1 Unit Tests
- Configuration model validation
- Loader functionality
- Thread safety verification
- Change tracking accuracy
- Validation error handling

### 4.2 Integration Tests
- Multi-source configuration loading
- Provider configuration validation
- End-to-end configuration flow
- Performance under concurrent access

### 4.3 Property-Based Tests
- Configuration merging properties
- Serialization round-trips
- Validation boundary conditions

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## 6. Conclusion

The proposed configuration management design combines the best patterns from DSPy and LogiLLM v1-v4 while addressing their limitations. Key improvements include:

1. **Type Safety**: Complete Pydantic v2 integration
2. **Thread Safety**: Production-ready concurrent access
3. **Flexibility**: Multi-source loading with clear precedence
4. **Observability**: Comprehensive change tracking and audit trail
5. **Developer Experience**: Simple API with powerful capabilities
6. **Production Readiness**: Security, validation, and error handling

This design provides a solid foundation for LogiLLM v5's configuration needs while maintaining the framework's core principles of simplicity, type safety, and production readiness.

## 7. References

- DSPy Configuration Analysis (reference/dspy)
- LogiLLM v1-v4 Configuration Evolution (old/v1-v4)
- Pydantic v2 Settings Documentation
- Pydantic AI Configuration Patterns (reference/pydantic-ai)

## 8. Appendix

### A. Configuration Schema Examples

```yaml
# Example configuration file (config.yaml)
profile: production
environment: production

app:
  logging:
    level: INFO
    console_enabled: true
    file_enabled: true
    file_path: /var/log/logillm/app.log

  security:
    require_api_key: true
    api_key_rotation_days: 90
    audit_logging_enabled: true

  performance:
    cache_backend: redis
    cache_max_size_mb: 512
    max_workers: 16

  error_handling:
    mask_secrets: true
    max_context_size: 10000
    include_traceback_in_production: false
    pii_fields: ["api_key", "password", "token", "secret", "email", "phone"]

    retry:
      max_attempts: 3
      initial_delay: 1.0
      max_delay: 60.0
      exponential_base: 2.0
      jitter: true
      backoff_strategy: exponential

    circuit_breaker:
      enabled: true
      failure_threshold: 5
      timeout: 60.0
      half_open_attempts: 3

hyperparameters:
  model:
    temperature: 0.7
    top_p: 0.9
    max_tokens: 2048

  optimization:
    strategy: bayesian
    max_iterations: 100
    early_stopping_patience: 10

providers:
  default_provider: openai

  openai:
    api_key: ${OPENAI_API_KEY}  # From environment
    default_model: gpt-4
    max_retries: 3
    timeout: 30.0
```

### B. Environment Variable Mapping

```bash
# Example .env file
LOGILLM_ENVIRONMENT=production
LOGILLM_DEBUG=false

# Nested configuration via double underscore
LOGILLM_APP__LOGGING__LEVEL=INFO
LOGILLM_APP__SECURITY__REQUIRE_API_KEY=true

# Hyperparameters
LOGILLM_HYPERPARAMETERS__MODEL__TEMPERATURE=0.7
LOGILLM_HYPERPARAMETERS__MODEL__MAX_TOKENS=2048

# Provider configuration
LOGILLM_PROVIDERS__DEFAULT_PROVIDER=openai
LOGILLM_PROVIDERS__OPENAI__API_KEY=sk-...
LOGILLM_PROVIDERS__OPENAI__DEFAULT_MODEL=gpt-4
```

### C. Type Definitions

```python
# Key type definitions for reference
ConfigValue = Union[str, int, float, bool, list, dict]
ConfigDict = dict[str, ConfigValue]
FieldPath = str  # Dot-separated path like "model.temperature"
ChangeCallback = Callable[[ConfigurationChange], None]
LoaderPriority = Literal["low", "medium", "high", "critical"]
```

## 9. Performance SLAs

### Component-Specific Performance Requirements

The configuration system must meet the following Service Level Agreements:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| Configuration read (cached) | < 1ms (p50), < 5ms (p95) | < 10ms | In-memory access |
| Configuration read (uncached) | < 10ms (p50), < 50ms (p95) | < 100ms | File/network access |
| Configuration update | < 5ms (p50), < 20ms (p95) | < 50ms | Includes validation |
| Environment variable resolution | < 1ms (p50), < 5ms (p95) | < 10ms | String interpolation |
| **Throughput** |
| Reads per second | > 100,000 | > 10,000 | Cached reads |
| Updates per second | > 1,000 | > 100 | With change notifications |
| **Resource Usage** |
| Memory footprint | < 10MB | < 50MB | For typical configuration |
| CPU usage (idle) | < 0.1% | < 1% | No active operations |
| CPU usage (active) | < 5% | < 10% | During updates |
| **Reliability** |
| Availability | 99.999% | 99.99% | Configuration must always be available |
| Validation success rate | > 99.9% | > 99% | For valid configurations |

### Performance Optimizations

1. **Caching Strategy**: All configuration values cached in memory with lazy invalidation
2. **Lock-Free Reads**: Read operations use lock-free data structures for maximum concurrency
3. **Batch Updates**: Configuration changes batched to reduce notification overhead
4. **Lazy Loading**: Large configuration sections loaded on-demand
5. **Memory Pooling**: Reuse configuration objects to reduce GC pressure

### Monitoring and Alerting

```python
class ConfigurationMetrics:
    """Track configuration performance metrics"""

    def record_read_latency(self, duration_ms: float):
        """Record configuration read latency"""
        metrics.histogram("config.read.latency", duration_ms)

    def record_update_latency(self, duration_ms: float):
        """Record configuration update latency"""
        metrics.histogram("config.update.latency", duration_ms)

    def record_cache_hit_rate(self, hit_rate: float):
        """Record cache hit rate"""
        metrics.gauge("config.cache.hit_rate", hit_rate)
```

## 10. Bootstrap and Initialization

### Initialization Sequence

The LogiLLM system initializes components in a specific order to respect dependencies:

```python
class LogiLLMBootstrap:
    """System bootstrap coordinator"""

    def __init__(self, config_path: str | None = None):
        self.config_path = config_path
        self.components: dict[str, Any] = {}
        self.initialized = False

    async def initialize(self) -> None:
        """Initialize all components in dependency order"""
        if self.initialized:
            return

        try:
            # Phase 1: Foundation Layer
            await self._init_configuration()
            await self._init_logging()
            await self._init_exceptions()

            # Phase 2: Core Services
            await self._init_providers()
            await self._init_signatures()

            # Phase 3: Execution Layer
            await self._init_modules()
            await self._init_adapters()

            # Phase 4: Extensions
            await self._init_optimizers()
            await self._init_tools()

            self.initialized = True

        except Exception as e:
            await self.shutdown()
            raise LogiLLMBootstrapError(f"Initialization failed: {e}")

    async def _init_configuration(self):
        """Initialize configuration first - no dependencies"""
        from logillm.config import ConfigurationManager

        self.components['config'] = ConfigurationManager.get_instance()
        if self.config_path:
            self.components['config'].load_from_file(self.config_path)

        # Validate configuration completeness
        self.components['config'].validate()

    async def _init_logging(self):
        """Initialize logging - depends on configuration"""
        from logillm.logging import LoggingManager

        config = self.components['config']
        self.components['logging'] = LoggingManager(
            config=config.logging,
            correlation_provider=self._get_correlation_provider()
        )

        # Register system callbacks
        self._register_logging_callbacks()

    async def _init_exceptions(self):
        """Initialize exception handling - depends on config and logging"""
        from logillm.exceptions import ExceptionManager

        config = self.components['config']
        logging = self.components['logging']

        self.components['exceptions'] = ExceptionManager(
            config=config.error_handling,
            logger=logging
        )

    async def shutdown(self) -> None:
        """Graceful shutdown in reverse order"""
        # Shutdown in reverse initialization order
        shutdown_order = [
            'tools', 'optimizers', 'adapters', 'modules',
            'signatures', 'providers', 'exceptions', 'logging', 'config'
        ]

        for component_name in shutdown_order:
            if component_name in self.components:
                component = self.components[component_name]
                if hasattr(component, 'shutdown'):
                    await component.shutdown()
```

### Dependency Injection Container

```python
from typing import TypeVar, Generic, Protocol

T = TypeVar('T')

class ComponentProtocol(Protocol):
    """Protocol for injectable components"""
    async def initialize(self) -> None: ...
    async def shutdown(self) -> None: ...

class DIContainer:
    """Dependency injection container for LogiLLM components"""

    def __init__(self):
        self._components: dict[type, Any] = {}
        self._singletons: dict[type, Any] = {}
        self._initializers: dict[type, Callable] = {}

    def register(
        self,
        interface: type[T],
        implementation: type[T] | Callable[[], T],
        singleton: bool = True
    ) -> None:
        """Register a component"""
        if singleton:
            self._singletons[interface] = None
        self._initializers[interface] = implementation

    def get(self, interface: type[T]) -> T:
        """Get a component instance"""
        if interface in self._singletons:
            if self._singletons[interface] is None:
                self._singletons[interface] = self._create_instance(interface)
            return self._singletons[interface]
        return self._create_instance(interface)

    def _create_instance(self, interface: type[T]) -> T:
        """Create component instance with dependency resolution"""
        initializer = self._initializers.get(interface)
        if not initializer:
            raise ValueError(f"No implementation registered for {interface}")

        if isinstance(initializer, type):
            # Inspect constructor for dependencies
            sig = inspect.signature(initializer.__init__)
            kwargs = {}
            for param_name, param in sig.parameters.items():
                if param_name != 'self' and param.annotation != param.empty:
                    # Recursively resolve dependencies
                    kwargs[param_name] = self.get(param.annotation)
            return initializer(**kwargs)
        else:
            return initializer()
```

## 11. System Health Monitoring

### Health Check System

```python
# logillm/config/health.py
from enum import Enum
from dataclasses import dataclass, field
import time

class HealthStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"

@dataclass
class ComponentHealth:
    """Health status of a component"""
    name: str
    status: HealthStatus
    message: str = ""
    metrics: dict = field(default_factory=dict)
    checked_at: float = field(default_factory=time.time)

class HealthMonitor:
    """System health monitoring"""

    def __init__(self, bootstrap: LogiLLMBootstrap):
        self.bootstrap = bootstrap
        self.components = bootstrap.components

    async def check_health(self) -> dict:
        """Check health of all components"""
        results = {}

        # Check each component
        for name, component in self.components.items():
            if hasattr(component, 'health_check'):
                health = await component.health_check()
                results[name] = health
            else:
                # Basic health check - component exists
                results[name] = ComponentHealth(
                    name=name,
                    status=HealthStatus.HEALTHY if component else HealthStatus.UNHEALTHY,
                    message="Component loaded" if component else "Component not loaded"
                )

        # Aggregate system health
        statuses = [h.status for h in results.values()]
        if all(s == HealthStatus.HEALTHY for s in statuses):
            system_status = HealthStatus.HEALTHY
        elif any(s == HealthStatus.UNHEALTHY for s in statuses):
            system_status = HealthStatus.UNHEALTHY
        else:
            system_status = HealthStatus.DEGRADED

        return {
            'status': system_status,
            'components': results,
            'timestamp': time.time()
        }

    async def get_metrics(self) -> dict:
        """Get system metrics"""
        import psutil

        process = psutil.Process()
        return {
            'memory_mb': process.memory_info().rss / 1024 / 1024,
            'cpu_percent': process.cpu_percent(),
            'thread_count': process.num_threads(),
            'open_files': len(process.open_files()) if hasattr(process, 'open_files') else 0,
            'connections': len(process.connections()) if hasattr(process, 'connections') else 0,
        }
```
