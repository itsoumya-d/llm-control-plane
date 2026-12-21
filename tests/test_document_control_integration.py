import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "document-control-api" / "adapter.py"
FIXTURE_PATH = ROOT / "integrations" / "document-control-api" / "fixtures" / "doc_rag_eval.json"
EXAMPLE_PATH = ROOT / "integrations" / "document-control-api" / "example.py"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

_SPEC = importlib.util.spec_from_file_location("doc_control_api_adapter_test", ADAPTER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_ADAPTER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _ADAPTER
_SPEC.loader.exec_module(_ADAPTER)

DocControlBridgeError = _ADAPTER.DocControlBridgeError
DocumentControlClient = _ADAPTER.DocumentControlClient
evaluate_doc_rag_suite = _ADAPTER.evaluate_doc_rag_suite
verify_grounded_answer = _ADAPTER.verify_grounded_answer


def _start_server(mode: str = "healthy"):
    by_id = {d["docId"]: d for d in FIXTURE["documents"]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, status: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if mode == "http_502":
                self._send_json(502, {"error": "bad gateway"})
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path.startswith("/documents/") and self.path.endswith("/approval"):
                doc_id = self.path.split("/")[2]
                doc = by_id.get(doc_id)
                if not doc:
                    self._send_json(404, {"error": "not found"})
                    return
                approvable = bool(doc.get("approvable", False))
                self._send_json(200, {"documentId": doc_id, "approvable": approvable})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if mode == "http_502":
                self._send_json(502, {"error": "bad gateway"})
                return
            if mode == "bad_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{not-json")
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            q_toks = set(str(body.get("query", "")).lower().split())
            top_k = int(body.get("topK", 3))
            hits = []
            for doc in body.get("documents", []):
                text = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
                overlap = sum(1 for tok in q_toks if tok in text)
                if overlap > 0:
                    bonus = 0.05 if doc.get("approvable", False) else 0.0
                    hits.append({**doc, "score": overlap / max(1, len(q_toks)) + bonus})
            hits.sort(key=lambda item: float(item["score"]), reverse=True)
            self._send_json(200, {"hits": hits[:top_k]})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_approved_doc_and_valid_envelope_pass():
    srv, url = _start_server()
    try:
        client = DocumentControlClient(url, api_key="dev-key")
        assert client.health()["status"] == "ok"
        case = FIXTURE["cases"][0]
        report = verify_grounded_answer(
            case["query"], FIXTURE["documents"], case["gatewayPayload"], client
        )
        assert report.approved is True
        assert report.gateway_score == 100
        assert "doc-msa-v2" in report.approved_doc_ids
        assert "doc-msa-draft" in report.blocked_doc_ids
    finally:
        srv.shutdown()


def test_unapproved_doc_blocked_even_on_high_retrieval_score():
    srv, url = _start_server()
    try:
        client = DocumentControlClient(url)
        case = FIXTURE["cases"][5]
        report = verify_grounded_answer(
            case["query"], FIXTURE["documents"], case["gatewayPayload"], client
        )
        assert report.approved is False
        assert report.retrieved_count >= 1
        assert report.approved_doc_ids == ()
        assert "no_approved_documents" in report.blocked_reasons
    finally:
        srv.shutdown()


def test_http_error_and_malformed_json_raise_typed_errors():
    with pytest.raises(DocControlBridgeError) as bad_url:
        DocumentControlClient("ftp://invalid")
    assert bad_url.value.code == "INVALID_INPUT"

    srv_502, url_502 = _start_server("http_502")
    try:
        with pytest.raises(DocControlBridgeError) as err:
            DocumentControlClient(url_502).search_retrieval(FIXTURE["documents"], "indemnity")
        assert err.value.code == "API_ERROR"
    finally:
        srv_502.shutdown()

    srv_json, url_json = _start_server("bad_json")
    try:
        with pytest.raises(DocControlBridgeError) as err:
            DocumentControlClient(url_json).search_retrieval(FIXTURE["documents"], "indemnity")
        assert err.value.code == "MALFORMED_RESPONSE"
    finally:
        srv_json.shutdown()


def test_twelve_query_eval_suite_before_after():
    srv, url = _start_server()
    try:
        summary = evaluate_doc_rag_suite(FIXTURE, DocumentControlClient(url))
        assert summary["total"] == 12
        assert summary["gated_correct"] == 12
        assert summary["gated_accuracy"] == 1.0
        assert summary["gated_accuracy"] > summary["baseline_accuracy"]
        assert summary["gated_mrr"] >= summary["baseline_mrr"]
    finally:
        srv.shutdown()


def test_example_script_runs_end_to_end():
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE_PATH)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["total"] == 12
    assert parsed["gated_correct"] == 12
    assert parsed["gated_accuracy"] == 1.0
