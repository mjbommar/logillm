# Patterns

Common multi‑module flows beyond a single `Predict` call.

Retry (simple)
```python
async def retry(module, attempts=2, **inputs):
    for i in range(attempts):
        out = await module(**inputs)
        if out and all(getattr(out, k, None) for k in out.__dict__.keys()):
            return out
    return out
```

Refine
```python
from logillm.core.predict import Predict

draft = Predict("text -> draft: str")
polish = Predict("text, draft: str -> final: str")

async def refine(text: str):
    d = await draft(text=text)
    p = await polish(text=text, draft=d.draft)
    return p.final
```

Map-Reduce Summarization
```python
from logillm.core.predict import Predict

map_mod = Predict("chunk: str -> summary: str")
reduce_mod = Predict("summaries: list[str] -> report: str")

async def summarize(chunks: list[str]):
    parts = [await map_mod(chunk=c) for c in chunks]
    return (await reduce_mod(summaries=[p.summary for p in parts])).report
```

Notes
- Keep modules focused; compose them with Python for clarity and testability.
- Use JSON adapters where structure matters; keep inter-module contracts explicit.

Examples
- `examples/getting_started/03_summary_keywords.py`

Links
- Previous: [Performance](../advanced/performance.md)
