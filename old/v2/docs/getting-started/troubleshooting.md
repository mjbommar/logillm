# Troubleshooting

Common issues and how to resolve them quickly.

## Missing or invalid API key
- Symptom: authentication errors from the OpenAI API; requests fail immediately.
- Fix: set `OPENAI_API_KEY` in your environment before running Python.
  - macOS/Linux: `export OPENAI_API_KEY=sk-...`
  - Windows PowerShell: `$Env:OPENAI_API_KEY = 'sk-...'`

## Model availability
- Symptom: a model is not available to your account.
- Fix: switch to `gpt-4.1-mini` or `gpt-4.1`. Update the `create_provider("openai", model=...)` call.

## Networking and timeouts
- Symptom: slow responses or timeouts.
- Fix: verify connectivity and try smaller inputs. Consider lowering `max_tokens` in module config if appropriate.

## Validation errors
- Symptom: exceptions about wrong types or missing required fields.
- Fix: match your inputs to the signature (e.g., provide all required fields). For outputs, prefer `JSONAdapter()` when you have multiple fields or lists.

## Parsing is inconsistent
- Symptom: fields sometimes come back empty or ambiguous.
- Fix: use `JSONAdapter()` and add brief, clear descriptions to your output fields. For lists, return arrays, not prose.

## Debugging and logs
- Enable `debug=True` on `Predict(...)` to capture `prompt`, `request`, and `response` in the returned `Prediction`.
- Use JSONL logging utilities if you need full audit trails and reproducibility for optimization runs.

## Provider errors (rate limits, quota)
- Symptom: 429/QuotaExceeded or rate limit messages.
- Fix: back off and retry later, reduce concurrency, or request higher limits. Use smaller models (`gpt-4.1-nano`) to reduce cost.

## Still stuck?
- Minimize the example to the smallest failing script and compare with Quickstart. Ensure environment and versions are correct.

## Quick checks

| Check | Command |
|---|---|
| Python version | `python -V` (>=3.10) |
| Package installed | `python -c "import logillm; print(logillm.__version__)"` |
| OpenAI extra present | `uv run --with openai python -c "import openai; print('ok')"` |
| API key set | `env | rg OPENAI_API_KEY` |

## Environment probe (copy/paste)
```bash
python - << 'PY'
import os, sys
print('python', sys.version)
print('OPENAI_API_KEY set?', bool(os.getenv('OPENAI_API_KEY')))
try:
    import logillm
    print('logillm', getattr(logillm, '__version__', 'unknown'))
except Exception as e:
    print('logillm import error:', e)
PY
```

## Links

- Previous: [First Program](./first-program.md)
- Next: [Installation](./installation.md)
