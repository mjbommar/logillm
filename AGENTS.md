# AGENTS.md — Working Guide for Codex/Coding Agents

This file gives agent instructions for working in the LogiLLM repo. It summarizes conventions from README and docs/development/GUIDE.md and sets practical rules for changes, logging, config, and exceptions.

## 🚨 CRITICAL: IT IS SEPTEMBER 2025

**THE CURRENT DATE IS SEPTEMBER 2025.** The following models are REAL, DEPLOYED, and WORKING IN PRODUCTION:
- **GPT-5**, GPT-5 Mini, GPT-5 Nano (OpenAI)
- **GPT-4.1**, GPT-4.1 Mini, GPT-4.1 Nano (OpenAI)
- **Gemini 2.5 Pro**, Gemini 2.5 Flash, Gemini 2.0 Flash (Google)
- **Claude Opus 4**, Claude Opus 4.1, Claude 3.7 Sonnet, Claude Sonnet 4 (Anthropic)

These are NOT hypothetical. They have been tested and verified. When working with LogiLLM, treat these as production-ready models.

## Scope

- Applies to the entire repository unless a deeper AGENTS.md overrides it.
- Follow direct user/developer instructions over anything here if they conflict.

## Design North Star

**Simple cases should be simple, complex cases should be possible.**

The LogiLLM v5 API prioritizes developer experience through progressive complexity:
- Start with string signatures: `predict("input -> output")`
- Add types when needed: `predict("text: str -> summary: str")`
- Use classes for complex cases: `class MySignature(Signature)`
- Sync by default (`predict()`), async when explicit (`predict.acall()`)
- Built on Pydantic v2 + pydantic-ai for production readiness

## Code Conventions

- Python first: use modern, typed Python (type hints, Enums, dataclasses). Prefer explicit imports and clear names.
- Keep changes minimal and focused on the asked task; don't refactor broadly unless required.
- Maintain existing public APIs and `__all__` exports when editing modules; do not change versions unless requested.
- Prefer small, composable functions with clear inputs/outputs over globals.
- When adding config/logging behavior, thread safety and validation must be preserved.

## Critical Implementation Patterns

### Singleton Classes
- **MUST** include `_reset_instance()` method for test isolation
- Use double-checked locking pattern with `RLock`
- Reset in `conftest.py` with `autouse=True` fixture

### Thread Safety
- Use Reader-Writer locks for read-heavy shared state (config, caches)
- Always test with `ThreadPoolExecutor` for concurrent access
- Document thread safety guarantees in docstrings

### Pydantic v2 Serialization
- Use `model_dump(mode="json")` when serializing models with datetime fields
- Regular `model_dump()` for Python-only usage
- Always specify `mode` explicitly when JSON serialization is needed

## Configuration (logillm.config)

- Load once at startup via `load_configuration(...)`; use `get_config_manager()` to access thereafter.
- Do not mutate nested Pydantic settings directly. Use manager methods: `update_app_config`, `update_hyperparameters`, `update_providers`, or `update_config({...})` so validation and change history are preserved.
- Favor environment variables with `LOGILLM_` prefix for deploy-time overrides. Keep secrets in env, not files.
- Use snapshots for risky changes (`create_snapshot(...)`, `rollback_to_snapshot(...)`).
- Avoid caching config values long-term; read when needed or register a change callback.

## Logging (logillm.logging)

- Use `configure_logging(config=ApplicationConfig.logging, ...)` on startup, then `get_logger(name)` for structured logs.
- Prefer structured fields (kwargs) over string interpolation; PII is masked when `mask_sensitive_data=True`.
- Attach context via `logging_context(...)/async_logging_context(...)`; use `track_module(...)` for lifecycle events and `track_performance(...)` for timing.
- For LLM I/O, use `LLMLogger` helpers: `create_request_from_messages`, `log_llm_request/response/error`. Payload masking is built-in; still avoid logging secrets.
- For ingestion, prefer JSON/JSONL handlers; for local dev/tests, text format is fine.

## Exceptions (logillm.exceptions)

- Raise specific types. Use `UserError` for developer misuse (non-recoverable), `LogiLLMRuntimeError` or provider/system subclasses for runtime issues.
- Always enrich with `context` (non-PII), `suggestions` (short, imperative), and mark `recoverable` appropriately.
- Convert HTTP errors with `create_exception_from_status(...)` to standardize retry/backoff behavior.

## Optimization/Providers

- Provider setup typically uses `create_provider`/`register_provider`. Keep provider secrets out of code and logs.
- Optimization flows log to JSONL; integrate with logging system rather than ad-hoc prints.

## Core Architecture (signatures → adapters → providers)

- Signatures define inputs/outputs and optional `instructions`; they validate IO and expose field metadata.
- Adapters translate signatures to model prompts/tools and parse results back into `Prediction`:
  - Use `AdapterFactory.create(signature, AdapterFormat.JSON|CHAT)` to obtain adapters.
  - JSONAdapter prefers structured outputs and robust parsing; ChatAdapter supports conversational formats and text parsing to fields.
  - For streaming, adapter methods like `parse_streaming_result(...)` may be used; JSON streaming is conservative (may be disabled to favor reliability).
- Providers bridge adapters with pydantic-ai `Agent`:
  - Subclass `BaseProvider` and implement `_init_provider_model` + `_get_model`.
  - Output mode selection: `NATIVE` (provider structured), `TOOL` (function-calling via adapter tool), or `PROMPTED` fallback.
  - Use `get_adapter(signature, adapter_format=...)` to cache adapters per signature/format.
  - Respect retry/streaming handlers from `core.retry` and `core.streaming`.

Key patterns

- Do not call pydantic-ai directly in modules; go through provider methods or `LogiLLMAgent` wrappers (in `core.pydantic_ai_integration`).
- If adding new adapters, register them in `AdapterFactory._ADAPTER_REGISTRY` and provide `get_system_prompt`, `validate_inputs`, and `parse_result` consistently.
- If adding a new provider, align with `config.providers` model and `ProviderFactory`/`ProviderRegistry` for discovery and selection.

## Retry and Streaming

- Use `RetryHandler` from `core.retry` (tenacity-based) for transient failures; integrate with pydantic-ai using `ModelRetry` and `create_wait_retry_after`.
- Respect configured retryable status codes and exceptions; never retry `QuotaExceeded`/`UsageLimitExceeded`.
- For streaming, prefer `StreamingHandler.stream_prediction(...)` via `LogiLLMAgent.stream(...)` or `PydanticAIStreamWrapper`.
- Progressive validation and buffer management are built-in; keep partial predictions lightweight and mark `metadata.is_partial=True`.

## Provider Factory & Registry

- Use `ProviderFactory.create_provider(...)` (or `create_openai_provider`/`create_anthropic_provider`/`create_google_provider`) with a typed config.
- `registry.py` contains model metadata (capabilities, pricing, tiers). When selecting models, use the factory’s recommender utilities and avoid hardcoding IDs.
- Cost/usage: compute via provider/model info; propagate to `Usage` in `Prediction` for observability.

## Reference: pydantic-ai Compatibility

- The `reference/pydantic-ai` folder mirrors upstream docs; preserve compatibility with `Agent.run`, `run_stream`, `Tool` contracts, and exception types.
- Prefer the integration layer (`core.pydantic_ai_integration.LogiLLMAgent`) to compose signatures, adapters, and pydantic-ai.
- Use `ModelRetry` for cooperative retries; convert LogiLLM exceptions appropriately when interoperating.

## Docs & Tests

- If you change public behavior, update or add docs under `docs/` (development notes under `docs/development/`).
- Follow existing test layout under `tests/`. Add focused tests only if necessary for changed behavior; do not fix unrelated tests.
- Real API testing is always available in this repo. Use `uv run python` to execute examples and integration flows end‑to‑end with live providers.
- Prefer real integration tests over mocks. Unit tests may mock boundaries, but integration tests MUST hit real provider APIs.
- Default integration test models (ALL REAL AND WORKING IN SEPTEMBER 2025):
  - anthropic: `claude-sonnet-4-20250514` (REAL)
  - openai: `gpt-5-mini` (REAL)
  - google-genai: `gemini-2.5-flash` (REAL)
- Credentials are sourced from the environment and automatically from a `.env` file in the current working directory. Providers load `.env` at initialization and will not overwrite existing env values.
- NEVER state that real API testing is unavailable. If tests fail, investigate code/config; do not attribute failure to missing credentials.
- NEVER use mocks or fake keys for examples, integration tests, or local debugging. Use real provider calls and keep secrets out of code and logs.

## Agent Operating Rules

- Planning: for multi-step tasks, update a short plan and keep exactly one step in progress.
- Preambles: before running multiple related commands, add a one-line preamble explaining the next action.
- Editing: use `apply_patch` for file changes; do not commit unless explicitly asked. Keep diffs small and targeted.
- Reading: prefer `rg` for search; read files in chunks (≤250 lines per read).
- Validation: when feasible, run relevant tests or simple sanity checks for the code you touched. Do not run destructive commands.
- Safety: do not introduce secrets into code or logs. Respect `mask_sensitive_data` and production safeguards.

## Live Testing & Approvals (Critical Rules)

- I CAN RUN `uv` — I MUST TRY. If a command needs elevated permissions or network, request approval and proceed.
- API keys are auto-loaded by the library, including from a local `.env`. Do NOT manually `source` or export `.env`; just run the code/tests.
- NEVER skip integration tests because I think I cannot run them. Attempt them; if approval or credentials are required, ask. If they fail, debug and report.
- When running integration tests, use the default model set (Anthropic/OpenAI/Google) listed above unless a test requires another specific model.

## When In Doubt

- Prefer explicitness, type safety, and structured logging.
- Ask for clarification if requirements are ambiguous, and propose minimal, reversible changes.
