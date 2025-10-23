# Datasets

Optimization requires small labeled datasets. Keep items compact, consistent, and easy to extend.

Format
```json
{"inputs": {"text": "Please help with billing"}, "outputs": {"category": "billing"}}
{"inputs": {"text": "My internet is down"}, "outputs": {"category": "technical"}}
```

Tips
- Start with 10–50 examples; iterate as you learn failure modes.
- Keep `inputs` aligned to your signature fields; keep `outputs` only to the fields you score.
- Store as JSONL for easy streaming and version control.

Loading a JSONL dataset
```python
import json

def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
```

Train/validation/holdout split (simple)
```python
data = read_jsonl("examples/datasets/classification.jsonl")
n = len(data)
train = data[: max(2, int(0.5 * n))]
val = data[max(2, int(0.5 * n)) : max(3, int(0.75 * n))]
holdout = data[max(3, int(0.75 * n)) :]
print(len(train), len(val), len(holdout))
```

Notes
- Schema

| Key | Meaning |
|---|---|
| `inputs` | Dict mapping signature input fields to values |
| `outputs` | Dict containing only fields you plan to score |

- For early prototypes, a single set is fine; for more robust results, keep a small validation set and rarely touch the holdout.
- Evaluate the best optimized module on validation and holdout to estimate generalization.
- Enumerate your class list in the instruction (e.g., "one of: billing, technical, sales, support") and normalize synonyms in your scorer to avoid 0.0 metrics from minor wording variations (easy mode).
- To force a challenging baseline (default in the example), hard mode requires exact UPPERCASE canonical labels and starts from a weak prompt. Turn off hard mode with `LOGILLM_HARD=0` if you want the constrained/easy path.

Fixtures
- See `examples/datasets/` for ready-to-run JSONL samples (`classification.jsonl`, `math_words.jsonl`).

Links
- Previous: [Metrics](../optimization/metrics.md)
- Next: [Strategies](../optimization/strategies.md)
