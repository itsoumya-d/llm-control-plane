import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from integrations.aeo_geo.adapter import (
    AeoBridgeError,
    AeoGeoDocumentClient,
    evaluate_retrieval_and_gate_suite,
    verify_grounded_response,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "integrations" / "aeo_geo" / "fixtures" / "doc_search_eval_fixture.json"
EXAMPLE_PATH = ROOT / "integrations" / "aeo_geo" / "example.py"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _start_stub(mode: str = "healthy"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if mode == "http_502":
                self.send_response(502)
                self.end_headers()
                self.wfile.write(b'{"error":"bad gateway"}')
                return
            if mode == "bad_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{broken-json")
                return
            if self.path == "/api/ai-audit":
                res = [{"url": "https://docs.example.com/webhooks", "type": "DOCS", "status": "ok"}]
            elif self.path == "/api/crawl-site":
                md = "Verify webhook HMAC signatures and apply exponential retry backoff across APIs."
                res = {"data": {"url": body.get("url", ""), "markdown": md}}
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_verify_grounded_response_passes_verified_crawl_and_envelope():
    srv, url = _start_stub()
    try:
        res = verify_grounded_response(
            FIXTURE["website_url"], FIXTURE["primary_query"], FIXTURE["gateway_payload"], AeoGeoDocumentClient(url)
        )
        assert res.approved is True and res.gateway_score >= 80 and res.matched_pages >= 1
    finally:
        srv.shutdown()


def test_rejects_empty_url_or_empty_query():
    with pytest.raises(AeoBridgeError) as exc_url:
        AeoGeoDocumentClient("   ")
    assert exc_url.value.code == "INVALID_INPUT"
    with pytest.raises(AeoBridgeError) as exc_q:
        verify_grounded_response(
            FIXTURE["website_url"], " ", FIXTURE["gateway_payload"], AeoGeoDocumentClient("http://127.0.0.1:1")
        )
    assert exc_q.value.code == "INVALID_INPUT"


def test_raises_on_malformed_crawl_json():
    srv, url = _start_stub(mode="bad_json")
    try:
        with pytest.raises(AeoBridgeError) as exc:
            verify_grounded_response(
                FIXTURE["website_url"], FIXTURE["primary_query"], FIXTURE["gateway_payload"], AeoGeoDocumentClient(url)
            )
        assert exc.value.code == "MALFORMED_RESPONSE"
    finally:
        srv.shutdown()


def test_blocks_when_gateway_envelope_below_threshold():
    srv, url = _start_stub()
    bad_payload = {"text": "", "provider": "", "trace_id": " ", "usage": {"prompt_tokens": -1}, "cost_usd": -1.0}
    try:
        res = verify_grounded_response(
            FIXTURE["website_url"], FIXTURE["primary_query"], bad_payload, AeoGeoDocumentClient(url)
        )
        assert res.approved is False and any("GATEWAY_VERIFY_FAILED" in r for r in res.blocked_reasons)
    finally:
        srv.shutdown()


def test_raises_on_downstream_http_502():
    srv, url = _start_stub(mode="http_502")
    try:
        with pytest.raises(AeoBridgeError) as exc:
            verify_grounded_response(
                FIXTURE["website_url"], FIXTURE["primary_query"], FIXTURE["gateway_payload"], AeoGeoDocumentClient(url)
            )
        assert exc.value.code == "API_ERROR"
    finally:
        srv.shutdown()


def test_example_cli_end_to_end_and_12_query_mrr_lift():
    srv, url = _start_stub()
    try:
        proc = subprocess.run(
            [sys.executable, str(EXAMPLE_PATH), "--aeo-geo-url", url],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        out = json.loads(proc.stdout)
        assert out["approved"] is True
        assert out["eval_summary"]["total_queries"] == 12
        assert out["eval_summary"]["baseline_recall_at_1"] == 0.5
        assert out["eval_summary"]["grounded_recall_at_1"] == 1.0
        assert out["eval_summary"]["baseline_mrr"] == 0.75
        assert out["eval_summary"]["grounded_mrr"] == 1.0
        assert evaluate_retrieval_and_gate_suite(FIXTURE["judged_queries"]) == out["eval_summary"]
    finally:
        srv.shutdown()
