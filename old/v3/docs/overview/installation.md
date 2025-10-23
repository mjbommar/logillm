# Installation

This guide helps you install LogiLLM, verify the install, and prepare credentials for providers.

## Requirements
- Python >= 3.9 (3.9–3.13 supported)
- macOS, Linux, or Windows

## Install with pip
- Base library (minimal dependencies):

```bash
pip install logillm
```

- Provider clients (install the ones you need):

```bash
# OpenAI (GPT family)
pip install openai tiktoken

# Anthropic (Claude family)
pip install anthropic

# Google (Gemini family)
pip install google-genai
```

Notes:
- The core package is provider-agnostic. Provider client libraries are optional but required at runtime to call the respective APIs.
- If your project uses Pydantic settings, they are already included via `pydantic-settings`.

## Install with uv (recommended for this repo)
If you’re working from this repository, `uv` can manage groups:

```bash
# Sync base + selected provider groups
uv sync -G openai -G anthropic -G google

# Or just base + openai
uv sync -G openai
```

Tip: In sandboxed environments, you may need to point `uv` cache to a local folder:

```bash
UV_CACHE_DIR=.uv_cache XDG_CACHE_HOME=.uv_cache uv run python -c "import logillm; print(logillm.__version__)"
```

## Verify installation
Run a minimal import check:

```bash
UV_CACHE_DIR=.uv_cache XDG_CACHE_HOME=.uv_cache \
uv run python -c "import logillm; print('logillm', logillm.__version__)"
```

Expected output (version may differ):

```
logillm 0.3.0
```

## Configure credentials
You can provide credentials via environment variables or a `.env` file in your project root.

- Environment variables:

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export GEMINI_API_KEY=AIza...
# optional: GOOGLE_API_KEY can also be used for Google
```

- `.env` file (same variables; do not commit secrets):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=AIza...
```

Notes:
- LogiLLM detects providers from environment when you first create or use a provider.
- For quickstarts, you can also set a default provider in code (see Getting Started), but you’ll still need credentials available in the environment.

## Next steps
- Getting Started: learn the `llm.*` helpers and run your first call.
- Providers & Config: how defaults, models, and generation parameters are managed.
