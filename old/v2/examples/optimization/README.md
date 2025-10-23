# Optimization Examples

Each example optimizes a simple model over a shared dataset and prints per‑trial details while writing JSONL logs in `logs/`.

Prerequisites
- `pip install logillm[openai]`
- `export OPENAI_API_KEY=...`
- Optional: `export LOGILLM_MODEL=gpt-4.1-mini`

Examples (recommended order)
- `01_tune_prompt_templates.py`: Tune only prompt instructions; writes `logs/optim_prompt.jsonl`.
- `02_tune_parameters_bayesian.py`: Tune only parameters; writes `logs/optim_params.jsonl`.
- `03_pipeline_prompt_then_params.py`: Two‑stage pipeline (prompt → params); writes `logs/optim_pipeline.jsonl`.
- `04_optimize_reflectively.py`: Reflective optimizer proposes/iterates; writes `logs/optim_reflective.jsonl`.
- `05_select_demos_bootstrapped.py`: Auto‑select few‑shot demos; writes `logs/optim_demos.jsonl`.
- `06_dataset_optimization_classification.py`: Train/test/holdout splits and hard/easy scoring; writes `logs/optim_dataset.jsonl`.

Datasets
- Math word problems: `examples/datasets/math_words.jsonl` (24 items).
- Support ticket classification: `examples/datasets/classification.jsonl` (12 items).

Run
```bash
uv run --with openai python examples/optimization/01_tune_prompt_templates.py
uv run --with openai python examples/optimization/02_tune_parameters_bayesian.py
uv run --with openai python examples/optimization/03_pipeline_prompt_then_params.py
uv run --with openai python examples/optimization/04_optimize_reflectively.py
uv run --with openai python examples/optimization/05_select_demos_bootstrapped.py
uv run --with openai python examples/optimization/06_dataset_optimization_classification.py
```

Tips
- Inspect JSONL logs with tools like `jq` or load into a notebook for analysis.
- Set `LOGILLM_HARD=1` (default) in the dataset optimization example to force stricter scoring and clearer improvements.
