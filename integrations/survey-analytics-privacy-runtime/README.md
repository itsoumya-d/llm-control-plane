# llm-control-plane + survey-analytics-privacy-runtime

Together, `llm-control-plane` and `survey-analytics-privacy-runtime` gate LLM evaluation batches on both quality score thresholds and jurisdiction privacy-runtime rules (`k_anonymity`, `log_retention_days`, `minor_age_years`, plus optional `watch/latest.json` freshness) over `survey-analytics-privacy-runtime`'s public `data/packs/<country>/rules.json` files (`7/12` score-only -> `12/12` privacy-gated across 12 cases).

Run: `python3 integrations/survey-analytics-privacy-runtime/run_example.py --eval` (`pytest -v tests/test_survey_privacy_runtime_integration.py`).
