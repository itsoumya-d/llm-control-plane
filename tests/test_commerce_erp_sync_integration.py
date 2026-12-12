"""Integration tests for commerce-erp-sync adapter."""

import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ADAPTER_PATH = (
    Path(__file__).parent.parent / "integrations" / "commerce-erp-sync" / "adapter.py"
)


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location("commerce_erp_sync_adapter", ADAPTER_PATH)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Missing adapter module at {ADAPTER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockCommerceErpHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler matching commerce-erp-sync's public FastAPI contract."""

    calls: list[tuple[str, str]] = []

    def do_GET(self) -> None:
        self.__class__.calls.append(("GET", self.path))
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        self.__class__.calls.append(("POST", self.path))
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        if self.path == "/products/sync":
            records = body.get("records", [])
            self._send_json(
                200,
                {
                    "source_system": body.get("source_system", "shopify"),
                    "received": len(records),
                    "created": len(records),
                    "updated": 0,
                    "unchanged": 0,
                    "rejected": 0,
                    "dead_letters": [],
                    "audit": [],
                },
            )
            return
        if self.path == "/orders":
            order = body.get("order", {})
            self._send_json(
                200,
                {
                    "order_id": order.get("order_id", "ord-1"),
                    "status": "accepted",
                    "total": str(order.get("total", "0.00")),
                },
            )
            return
        if self.path == "/reconcile":
            erp = body.get("erp", [])
            discrepancies = [
                row for row in erp if row.get("erp_stock") != row.get("commerce_stock")
            ]
            self._send_json(200, {"discrepancies": discrepancies})
            return
        if self.path == "/fail":
            self._send_json(503, {"detail": "service unavailable"})
            return
        self._send_json(404, {"detail": "not found"})

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


@pytest.fixture
def mock_erp_server():
    _MockCommerceErpHandler.calls = []
    server = HTTPServer(("127.0.0.1", 0), _MockCommerceErpHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", _MockCommerceErpHandler.calls
    finally:
        server.shutdown()
        server.server_close()


def test_governed_catalog_sync_and_reconcile_over_http(mock_erp_server) -> None:
    base_url, calls = mock_erp_server
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter(base_url=base_url)

    assert adapter.check_health() == {"status": "ok"}

    fixture_path = (
        Path(__file__).parent.parent
        / "integrations"
        / "commerce-erp-sync"
        / "fixtures"
        / "sample_catalog_sync.json"
    )
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    result = adapter.govern_and_sync(payload)

    assert result["approved"] is True
    assert result["status"] == "APPROVED"
    assert result["sync_summary"]["created"] == 2
    assert result["reconcile_discrepancies"] == []
    assert result["compliance_flags"] == []
    assert "[Commerce ERP Sync Summary]" in result["agent_context"]
    assert ("POST", "/products/sync") in calls
    assert ("POST", "/orders") in calls
    assert ("POST", "/reconcile") in calls


def test_rejects_negative_price_and_missing_sku_before_api_call(mock_erp_server) -> None:
    base_url, calls = mock_erp_server
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter(base_url=base_url)

    bad_payload = {
        "source_system": "shopify",
        "country": "nl",
        "currency": "EUR",
        "records": [
            {"sku": "", "title": "Broken Item", "price_cents": 1200, "currency": "EUR", "stock": 3},
            {"sku": "SKU-2", "title": "Neg Item", "price_cents": -50, "currency": "EUR", "stock": 1},
        ],
    }
    res = adapter.govern_and_sync(bad_payload)
    assert res["approved"] is False
    assert res["status"] == "REJECTED"
    assert len(res["compliance_flags"]) == 2
    assert not any(method == "POST" for method, _ in calls)


def test_flags_reconciliation_discrepancies_from_erp(mock_erp_server) -> None:
    base_url, _ = mock_erp_server
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter(base_url=base_url)

    payload = {
        "source_system": "shopify",
        "country": "nl",
        "currency": "EUR",
        "records": [
            {"sku": "NL-01", "title": "Widget", "price_cents": 2500, "currency": "EUR", "stock": 10}
        ],
        "erp": [{"sku": "NL-01", "commerce_stock": 10, "erp_stock": 7}],
    }
    res = adapter.govern_and_sync(payload)
    assert res["approved"] is False
    assert res["status"] == "REVIEW_REQUIRED"
    assert len(res["reconcile_discrepancies"]) == 1
    assert any("reconcile mismatch" in flag.lower() for flag in res["compliance_flags"])


def test_http_connection_error_fails_loudly() -> None:
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter(base_url="http://127.0.0.1:1", timeout_s=0.5)
    with pytest.raises(RuntimeError, match="commerce-erp-sync API request failed"):
        adapter.check_health()


def test_cli_end_to_end_with_sample_fixture() -> None:
    repo_root = Path(__file__).parent.parent
    proc = subprocess.run(
        [sys.executable, str(ADAPTER_PATH)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["status"] == "APPROVED"
    assert out["sync_summary"]["created"] == 2
    assert len(out["audit_digest"]) == 64


def test_deterministic_audit_digest_reproducible() -> None:
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter()
    fixture_path = (
        Path(__file__).parent.parent
        / "integrations"
        / "commerce-erp-sync"
        / "fixtures"
        / "sample_catalog_sync.json"
    )
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    first = adapter.govern_and_sync(payload)
    second = adapter.govern_and_sync(payload)
    assert first["audit_digest"] == second["audit_digest"]


def test_malformed_country_currency_blocked() -> None:
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter()
    bad_currency = {
        "source_system": "shopify",
        "country": "nl",
        "currency": "USD",
        "records": [
            {"sku": "NL-99", "title": "Lamp", "price_cents": 4900, "currency": "GBP", "stock": 2}
        ],
    }
    res = adapter.govern_and_sync(bad_currency)
    assert res["approved"] is False
    assert res["status"] == "REJECTED"
    assert any("currency" in f.lower() for f in res["compliance_flags"])


def test_eval_suite_baseline_6_of_12_to_12_of_12() -> None:
    mod = _load_adapter_module()
    adapter = mod.CommerceErpSyncAdapter()
    metrics = adapter.run_eval_suite()
    assert metrics["total_cases"] == 12
    assert metrics["baseline_caught"] == 6
    assert metrics["adapter_caught"] == 12
    assert metrics["adapter_accuracy"] == 1.0
