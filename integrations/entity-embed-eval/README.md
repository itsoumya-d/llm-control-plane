# Entity-Embed-Eval Grounding Adapter

Together, `llm-control-plane` and `entity-embed-eval` score semantic similarity via the `entity_embed_eval.cli` subprocess interface (`compare`, `benchmark`) and gate gateway envelopes (`verify_gateway_output`), printing `rows_in = rows_out + rows_rejected` and `run_ms` per run.

Run: `PYTHONPATH=. python3 integrations/entity-embed-eval/example.py --cli-module entity_embed_eval.cli` (or offline: `pytest -v tests/test_entity_embed_eval_integration.py`).

Limits: offline pytest runs invoke a temporary lexical CLI stub rather than live embedding weights or a running vector database.
