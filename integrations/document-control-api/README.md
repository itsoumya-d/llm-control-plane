# Document Control API Grounding Adapter

Together, `llm-control-plane` and `document-control-api` ground AI gateway responses against hybrid search hits (`POST /retrieval/search`) while blocking unapproved or stale drafts (`GET /documents/:id/approval`) and malformed gateway envelopes (`verify_gateway_output`).

Run: `python3 integrations/document-control-api/example.py` (or against a live server with `--base-url http://127.0.0.1:3000`, and `pytest -v tests/test_document_control_integration.py`).

Limits: offline test runs evaluate a fixed 12-query fixture via an in-process HTTP contract server when `--base-url` is not provided, without hitting live PostgreSQL storage or remote model providers.
