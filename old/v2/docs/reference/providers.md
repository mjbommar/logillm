# Reference — Providers

Providers handle requests to model backends. LogiLLM ships with an OpenAI provider and a consistent interface for others.

## Creating and registering

```python
from logillm.providers import create_provider, register_provider

provider = create_provider("openai", model="gpt-4.1-nano")
register_provider(provider, set_default=True)
```

Common environment variables

| Variable | Meaning | Example |
|---|---|---|
| `OPENAI_API_KEY` | API key (required) | `sk-...` |
| `LOGILLM_MODEL` | Default model name | `gpt-4.1-mini` |

Common generation parameters (pass via module `config={...}`)

| Param | Type | Notes |
|---|---|---|
| `temperature` | float | sampling randomness |
| `top_p` | float | nucleus sampling |
| `max_tokens` | int | output token cap |
| `stop` | list[str] | stop sequences |

Observability
- Register JSONL logging to capture provider request/response events.

```python
from logillm.core.jsonl_callback import JSONLCallback

logger = JSONLCallback("logs/provider.jsonl", include_provider_events=True)
```

Links
- Concepts: [Providers](../core-concepts/providers.md)
- Logging: [Logging & Debugging](../core-concepts/logging-debugging.md)
