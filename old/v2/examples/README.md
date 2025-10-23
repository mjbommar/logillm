# Examples

These scripts mirror the code shown in the documentation. They use OpenAI models and require `OPENAI_API_KEY`.

Run prerequisites
```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
# Optional: choose a model if nano is unavailable
export LOGILLM_MODEL=gpt-4.1-mini
```

Suggested order
- getting_started/01_quickstart_single.py
- getting_started/02_quickstart_multi.py
- getting_started/03_summary_keywords.py
- getting_started/04_support_ticket_classifier.py
- getting_started/05_customer_email_parser.py
- getting_started/06_chain_of_thought.py
- core_concepts/01_providers_and_defaults.py
- core_concepts/02_streaming_raw.py
- core_concepts/03_logging_jsonl.py
- core_concepts/04_logging_provider_events.py
- core_concepts/05_adapters_json_entities.py
- core_concepts/06_persistence_save_load.py
- core_concepts/07_error_handling.py
- optimization/01_tune_prompt_templates.py
- optimization/02_tune_parameters_bayesian.py
- optimization/03_pipeline_prompt_then_params.py
- optimization/04_optimize_reflectively.py
- optimization/05_select_demos_bootstrapped.py
- optimization/06_dataset_optimization_classification.py

You can run them directly with Python:
```bash
python examples/getting_started/01_quickstart_single.py
```

Or with `uv` to pin the OpenAI extra:
```bash
uv run --with openai python examples/getting_started/01_quickstart_single.py
```

Notes
- All examples read `LOGILLM_MODEL` to select the OpenAI model (default `gpt-4.1-nano`).
- Optimization examples write JSONL logs to `logs/*.jsonl` for easy inspection.
- There are no mock providers; these scripts make real API calls.
