# Metrics

Metrics quantify performance for optimization and evaluation.

## Prerequisites

```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## MetricSpec (for optimization)
```python
from logillm.optimizers.metrics.spec import MetricSpec
from logillm.optimizers.base.runtime import MetricDirection


def accuracy_scorer(*, y_pred, y_true, item):
    return 1.0 if (y_pred or {}).get("label") == (y_true or {}).get("label") else 0.0

metric = MetricSpec(
    name="accuracy",
    direction=MetricDirection.MAXIMIZE,
    scorer=accuracy_scorer,
    aggregator=lambda vals: sum(vals)/max(1, len(vals)),
)
```

## Convenience metrics (ad‑hoc evaluation)
- For quick, ad‑hoc scoring (outside the optimization loop), you can use simple metrics in `logillm.evaluate.metrics` such as `Accuracy`, `ExactMatch`, `F1Score`, `BLEUScore`, `ROUGEScore`.
- These are helpful when writing tests or validating a single run; for optimizers, prefer `MetricSpec` + custom scorer.

## Guidelines for scorers
- Return a float in [0, 1].
- Be tolerant to missing keys or None values.
- Keep it deterministic and simple to reason about.
- Use descriptive names so you can track multiple metrics later.

## Common patterns

| Task | Scorer sketch | Aggregator |
|---|---|---|
| Classification | `(y_pred['label'] == y_true['label']) ? 1.0 : 0.0` | `mean` |
| Numeric | `abs(y_pred - y_true) <= tol` | `mean` |
| Extractive | `ExactMatch(y_pred, y_true)` | `mean` |
| Summarization | `ROUGE(y_pred, ref)` | `mean` or weighted sum with other metrics |

## Examples

- `examples/optimization/06_custom_metrics.py`

## Next Steps

- Read [Strategies](./strategies.md) to learn about different optimization approaches

## Links

- Previous: [Optimization Overview](./overview.md)
- Next: [Strategies](./strategies.md)
