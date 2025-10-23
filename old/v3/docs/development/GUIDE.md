# LogiLLM Development Guide

This guide documents practical best practices for building on LogiLLM’s configuration, exceptions, and logging foundations. It is aimed at developers extending the framework or integrating LogiLLM into applications/services.

## Contents

- Configuration system (logillm.config)
- Exception hierarchy (logillm.exceptions)
- Logging and observability (logillm.logging)
- Putting it together: patterns and checklists

---

## Configuration System (logillm.config)

Key goals: type‑safe settings, layered loading, thread‑safe updates, and traceable changes.

Recommended entry points

- Use load_configuration() during startup to assemble config from profile → file → env, in that precedence order.
- Access a single global manager via get_config_manager() for the rest of the runtime. Avoid storing raw settings in module globals.

Example: startup configuration

    from logillm.config import load_configuration, ConfigurationProfile, get_config_manager
    
    # Load once at startup (e.g., FastAPI lifespan, CLI entrypoint)
    config_manager = load_configuration(profile=ConfigurationProfile.DEVELOPMENT)
    
    # Access settings when needed
    app_cfg = config_manager.app_config
    hp = config_manager.hyperparameters
    providers = config_manager.providers

Thread‑safe updates and change tracking

- Always mutate via the manager’s update methods under its write lock:
  - update_app_config(level=..., logging=..., ...)
  - update_hyperparameters(model__temperature=..., ...)
  - update_providers(default=..., ...)
- Prefer the granular update_* or update_config({...}) helpers instead of directly editing nested models; this ensures validation, change history, and callbacks run.
- Use get_change_history(limit=...) to inspect recent changes; register add_change_callback(cb) to react to changes (e.g., rotate handlers or refresh caches).

Snapshots and rollback

- Before risky tuning, create a snapshot: manager.create_snapshot("pre_tuning").
- If a trial degrades results, rollback atomically: manager.rollback_to_snapshot("pre_tuning").
- Keep snapshot IDs short and meaningful; list with manager.list_snapshots().

Profiles, files, and env

- Profiles provide sane defaults per environment (DEVELOPMENT, TESTING, PRODUCTION, etc.). Use them as the base layer; override via file/env.
- File loader supports YAML/JSON; env loader reads LOGILLM_*. Some legacy/flat env keys are remapped for convenience (see EnvironmentLoader).
- Prefer env for deployment‑specific overrides; keep secrets in env, not in files.

Validation and constraints

- Models validate at assignment; use utility validators for numeric ranges (validate_range, validate_probability, etc.).
- Production safeguards: profile + environment=PRODUCTION disallows debug flags.
- When updating dynamically, leave validation enabled (default). Use enable_validation(strict=True) to enforce cross‑field checks.

Paths and persistence

- Use ApplicationConfig.get_log_file_path() to resolve log locations across environments (e.g., /var/log/logillm in production, ./logs otherwise).
- Persist a snapshot of effective configuration with save_configuration(manager, path, format='yaml'|'json'). Avoid writing secrets to disk where possible.

Common pitfalls to avoid

- Do not bypass the manager to mutate nested Pydantic models; you’ll lose history, callbacks, and may violate thread safety.
- Avoid long‑lived cached references to config values; read from the manager when you act (or subscribe via change callbacks).
- Be explicit with units on performance values (e.g., seconds vs milliseconds).

---

## Exception Hierarchy (logillm.exceptions)

Use precise exception types with rich context to guide remediation and enable consistent handling.

Core types and guidance

- UserError: Non‑recoverable developer misuse (bad signatures, invalid config). Fail fast and include actionable suggestions.
- LogiLLMRuntimeError: Recoverable runtime issues (timeouts, transient provider errors) where retry/fallback may succeed.
- Provider layer: ProviderError, ModelHTTPError, RateLimitError, QuotaExceededError, UsageLimitExceeded.
- System layer: ConfigurationError, CacheError, OperationTimeout, OptimizationError.
- Validation: SignatureError, DataValidationError for schema/IO mismatches.
- Tool control: ApprovalRequired, CallDeferred, ModelRetry, ToolRetryError for tool orchestration and retry semantics.

Enriching errors

    from logillm.exceptions import LogiLLMError, UserError, create_exception_from_status
    
    try:
        # do work
        ...
    except TimeoutError as e:
        raise LogiLLMError(
            "Provider request timed out",
            context={"timeout_s": 30, "endpoint": "/v1/chat/completions"},
            suggestions=["Increase timeout", "Check provider status"],
            recoverable=True,
        ) from e

HTTP status mapping

- Use create_exception_from_status(status_code, message, response_body=..., retry_after=...) to convert HTTP responses into typed exceptions, preserving context. This standardizes backoff logic (e.g., 429 → RateLimitError).

Design rules

- Prefer specific types; avoid raising bare Exception.
- Fill context with non‑PII operational keys (ids, counts, durations). Leave secrets out—logs will propagate exception details.
- Keep suggestions short, imperative, and ranked.
- When bubbling user‑caused issues, use UserError so UIs and logs can classify them as non‑recoverable.

---

## Logging and Observability (logillm.logging)

LogiLLM provides structured, context‑aware logging with PII masking, performance instrumentation, and an event callback bus.

Quick start

    from logillm.logging import configure_logging, get_logger, logging_context
    from logillm.config import LoggingConfig, LoggingFormat, LogLevel
    
    # One‑time setup (e.g., at process start)
    configure_logging(
        config=LoggingConfig(
            level=LogLevel.INFO,
            format=LoggingFormat.TEXT,
            console_enabled=True,
            file_enabled=False,
            mask_sensitive_data=True,
        )
    )
    
    # Use structured logger with contextual scope
    logger = get_logger("service.api")
    with logging_context(request_id="req-123", user_id="u-42", operation_name="fetch"):
        logger.info("Starting fetch", resource="widgets", count=3)
        # ... work ...
        logger.info("Done", status="ok", duration_ms=25)

Best practices

- Always log through get_logger(name) to inherit the configured handlers/formatters and context enhancers.
- Prefer structured fields over string interpolation. Extra kwargs become part of the structured data section and are masked if sensitive.
- Use logging_context(...) or async_logging_context(...) across request boundaries to automatically attach request_id, correlation_id, user_id, etc.
- Choose formatters based on audience:
  - human ops: TextFormatter or CompactFormatter
  - machines/ingestion: JSONFormatter or JSONLHandler to file
- Keep secrets out of messages and data; masking helps but is not a substitute for discipline.

Handlers and formatters

- Console: create_console_handler(config, colorize=True) with text/structured formats.
- Files: create_file_handler(..., config=...) for rotated text; create_jsonl_handler(...) for one‑record‑per‑line JSON.
- Async throughput: wrap any handler with AsyncHandler(target_handler, buffer_size=..., flush_interval=...) to reduce blocking on I/O.

Context propagation

- Context automatically enhances LogRecord via enhance_log_record. For ad‑hoc fields, pass them in logging_context(..., custom_key=val); they land in record.data.
- For nested operations, update_context(operation_name=...) or use track_module("name") to manage operation tags and lifecycle events.

LLM request/response logging

    from logillm.logging import (
        get_llm_logger, create_request_from_messages, create_response_from_dict
    )
    
    llm_logger = get_llm_logger()
    req = create_request_from_messages(
        provider="openai", model="gpt-4o", messages=[{"role":"user","content":"Hi"}], temperature=0.2
    )
    request_id = llm_logger.log_request(req)
    
    # Later, after provider call
    resp = create_response_from_dict(request_id, raw_response_dict)
    llm_logger.log_response(resp, req)

- Request/response payloads are masked for common PII patterns. Avoid logging raw secrets.
- LLMLogger tracks latency and token throughput when possible; events flow through the callback bus for additional processing.

---

## Optimizers and Co‑Optimization

Single‑knob optimizers (logillm.optimizers.simple) share a common `optimize()` API and unified results:

- `ExampleOptimizer`, `InstructionOptimizer`, `HyperparameterOptimizer`, `AdapterOptimizer`, `ModelOptimizer`
- `Objective(metric, alpha_cost)` lets you balance quality vs. cost.
- Helper: `logillm.core.prompts.common.classification_json_instructions(categories)` builds robust default prompts for classification.

Co‑optimization:

- Use `CoOptimizer` with `CoOptimizeConfig` to chain steps: examples → instructions → hyperparams → adapter → model.
- Plain‑English recipes (logillm.optimizers.recipes):
  - `FriendlyPromptTuner` (Instructions → Hyperparameters)
  - `ExampleFirstTuner` (Examples → Instructions → Hyperparameters)
  - `CostAwareModelSelector` (Adapter → Model, cost‑aware)

Example:

```
from logillm.optimizers import CoOptimizer, CoOptimizeConfig
from logillm.core.prompts.common import classification_json_instructions

cfg = CoOptimizeConfig(use_examples=True, use_instructions=True, use_hyperparams=True)
co = CoOptimizer(provider, Signature, cfg)
instr = classification_json_instructions(["billing","technical","account","general"]) 
res = await co.optimize(dataset=devset, train_pool=pool, instructions=instr, categories=["billing","technical","account","general"]) 
```

See `examples/simple-optimizers/run_all.py` to run all quickstarts end‑to‑end with real providers via `.env`.

Performance and sampling

- Use track_performance("operation") to time blocks and optionally emit CPU/memory metrics (see PerformanceMonitor).
- Configure sampling with SamplingStrategy to limit noisy logs; high‑volume info logs can be rate‑limited while keeping errors.

Event callbacks

- The callback registry broadcasts Event objects (module start/end/error, request lifecycle, performance metrics).
- Register custom sinks and metrics:

    from logillm.logging import register_callback, Event, EventType, LoggingCallback
    
    class MyAudit(LoggingCallback):
        def handle_event(self, event: Event) -> None:
            if event.event_type is EventType.MODULE_END:
                # ship event.data to your metrics backend
                pass
    
    register_callback(MyAudit())

Production tips

- Derive logging configuration from ApplicationConfig.logging and call configure_logging(config=app_cfg.logging, ...) during startup. Keep a single configuration source of truth.
- For services, enable JSON/JSONL output for ingestion; for CLIs and tests, prefer text.
- Set mask_sensitive_data=True and maintain sensitive_fields set in LoggingConfig.

---

## Putting It Together

Initialization checklist

- Load configuration once with load_configuration(profile=...).
- Configure logging using the same LoggingConfig instance.
- Start performance monitoring and set sampling strategy as appropriate.
- Register any domain‑specific callbacks (audit, metrics export, tracing).

Request handling pattern (sync or async)

1) Create/enter a logging_context with fresh or propagated IDs.
2) Use structured logging for operations; avoid string‑only logs.
3) Wrap important modules with track_module("name") (errors auto‑emit and re‑raise).
4) Use precise exceptions; attach context and suggestions.
5) Record LLM requests/responses via LLMLogger utilities.

Live reconfiguration

- Use the configuration manager’s update_* methods to change logging levels, sampling, or hyperparameters at runtime. Consider adding a simple admin endpoint that:
  - applies validated changes via manager.update_config({...})
  - persists a sanitized snapshot with save_configuration(...)
  - shows get_change_history(limit=N) for auditability

Testing tips

- For deterministic tests, set LoggingConfig(file_enabled=False, console_enabled=True) and use setup_basic_logging with text output.
- Use get_llm_logger() and inject a mock if you need to assert requests/responses without writing files.
- Validate exception to_dict() payloads and __str__ to ensure actionable messages without PII.

Security

- Keep secrets in env and provider‑specific secrets managers; rely on masking as a defense‑in‑depth measure only.
- In production, ensure environment=PRODUCTION and disable debug toggles via profile/config validation.

---

Appendix: Useful API surface

- Configuration: load_configuration, ConfigurationManager, ApplicationConfig, LoggingConfig, ProviderRegistry, create_snapshot, rollback_to_snapshot, save_configuration.
- Exceptions: LogiLLMError, UserError, create_exception_from_status, provider/system/validation subclasses.
- Logging: configure_logging, get_logger, logging_context, track_module, track_performance, get_llm_logger, log_llm_request/response/error, handlers and formatters factories.

---

Model Registry & Pricing (v3)

- Registry-driven providers: OpenAI/Anthropic/Google provider `get_available_models()` and `supports_model()` reflect whatever is in the model registry. Add models and pricing in one place and the providers pick them up automatically.
- v2 compatibility: The v3 registry includes a complete port of v2 model names and pricing (converted to per-1M tokens). Legacy names like `gpt-4.1`, `gpt-4.1-mini`, `claude-3-haiku`, and `gemini-1.5-pro` are available.
- Pricing overrides: You can override or add pricing via environment JSON, no code changes.

  Example (bash):
  export LOGILLM_MODEL_PRICING='{"gpt-4.1-mini": {"input_price_per_1m": 0.2, "output_price_per_1m": 0.7}}'

  Or at runtime:

    from logillm.providers.registry import apply_pricing_override
    apply_pricing_override("gpt-4.1-mini", {"input_price_per_1m": 0.2, "output_price_per_1m": 0.7})

- Detect missing pricing: Call `validate_registry_pricing()` to list models with unknown ($0) pricing. Providers warn when estimating cost for such models.
- Quick pattern:

    from logillm.providers import create_openai_provider
    from logillm.core.predict import Predict
    from logillm.core.types import AdapterFormat

    provider = create_openai_provider(api_key=..., model="gpt-4.1-mini")
    p = Predict("text -> reply", provider=provider, adapter_format=AdapterFormat.JSON, temperature=0.0)
    res = await p(text="hello")
    print(res.get_output("reply"))
