# Installation

LogiLLM is a Python library for structured LLM outputs with optimization capabilities. Get started in minutes.

## Prerequisites

- Python 3.10+
- An OpenAI API key in your environment (`OPENAI_API_KEY`)

## Install with pip

```bash
pip install logillm[openai]
```

## Install with uv

```bash
uv run --with openai python -c "import logillm; print('ok')"
```

## Environment variables

| Variable | Purpose | Example |
|---|---|---|
| `OPENAI_API_KEY` | Required for all examples | `sk-...` |
| `LOGILLM_MODEL` | Default model (fallback if nano unavailable) | `gpt-4.1-mini` |

## Smoke test

```bash
export OPENAI_API_KEY=sk-...
uv run --with openai python examples/getting_started/01_quickstart_single.py
```

## Tips

💡 **Tip:** The core library has zero runtime deps; provider extras (like OpenAI) are optional.

💡 **Tip:** You can also install additional extras later, e.g., `pip install logillm[anthropic]`.

## Examples

- `examples/getting_started/01_quickstart_single.py`

## Next Steps

- Continue to [Quickstart](./quickstart.md) for a first prediction with structured outputs

## Links

- Next: [Quickstart](./quickstart.md)
