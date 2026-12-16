# AEO/GEO Grounded Gateway Adapter

Together, `llm-control-plane` and `aeo_geo` ground LLM gateway payloads against crawled documentation (`POST /api/ai-audit`, `POST /api/crawl-site`) and rubric checks (`verify_gateway_output`), lifting retrieval `recall@1=0.50->1.00` and `MRR=0.75->1.00`.

Run: `PYTHONPATH=. python3 integrations/aeo_geo/example.py --aeo-geo-url http://127.0.0.1:3000` (or `pytest -v tests/test_aeo_geo_integration.py`).

Limits: offline pytest runs execute an in-process `/api/ai-audit` + `/api/crawl-site` HTTP stub rather than live Jina/Gemini calls.
