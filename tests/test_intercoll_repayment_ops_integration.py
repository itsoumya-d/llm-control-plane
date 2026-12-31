"""Integration tests for the intercoll-repayment-ops public HTTP adapter."""

from __future__ import annotations

import importlib.util
import sys
import threading
from http.server import HTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parent.parent
INTEG_DIR = ROOT / "integrations" / "intercoll-repayment-ops"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


adapter = _load_module("repayment_ops_adapter_test", INTEG_DIR / "adapter.py")
example = _load_module("repayment_ops_example_test", INTEG_DIR / "example.py")


@pytest.fixture()
def upstream_server():
    audit: List[Dict[str, Any]] = []
    server = HTTPServer(("127.0.0.1", 0), example.make_handler(audit))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", audit
    finally:
        server.shutdown()
        server.server_close()


def test_normal_affordable_plan_creates_audit_event(upstream_server) -> None:
    url, audit = upstream_server
    client = adapter.RepaymentOpsClient(url)
    assert client.health() == {"status": "ok"}
    res = client.submit_plan("DM-1042", 120.00, "Weekly")
    assert res.allowed is True
    assert res.reason == "plan_created"
    assert res.scheduled_payment_cents == 12000
    assert res.audit_events == 1
    assert len(audit) == 1


def test_empty_and_malformed_inputs_rejected(upstream_server) -> None:
    url, audit = upstream_server
    client = adapter.RepaymentOpsClient(url)
    assert client.submit_plan("", 50).reason == "empty_account_id"
    assert client.submit_plan("DM-1042", "not-a-number").allowed is False
    assert client.submit_plan("DM-1042", -10).reason == "invalid_payment:proposed_payment must be non-negative"
    assert audit == []


def test_boundary_affordability_and_breathing_space(upstream_server) -> None:
    url, _ = upstream_server
    client = adapter.RepaymentOpsClient(url)
    assert client.submit_plan("DM-1042", 260.00).allowed is True
    over = client.submit_plan("DM-1042", 260.01)
    assert over.allowed is False and over.reason == "exceeds_affordability_cap"
    bs = client.submit_plan("DM-3311", 50.00)
    assert bs.allowed is False and bs.reason == "breathing_space_active"


def test_unreachable_upstream_raises_clear_error() -> None:
    client = adapter.RepaymentOpsClient("http://127.0.0.1:9", timeout_s=0.3)
    with pytest.raises(adapter.RepaymentOpsError, match="upstream request failed"):
        client.get_account("DM-1042")


def test_invalid_base_url_and_missing_account(upstream_server) -> None:
    url, _ = upstream_server
    with pytest.raises(adapter.RepaymentOpsError, match="http://"):
        adapter.RepaymentOpsClient("ftp://invalid")
    client = adapter.RepaymentOpsClient(url)
    with pytest.raises(adapter.RepaymentOpsError, match="account not found"):
        client.get_account("DM-9999")


def test_eval_fixtures_baseline_vs_adapter(upstream_server) -> None:
    url, _ = upstream_server
    client = adapter.RepaymentOpsClient(url)
    report = adapter.evaluate_fixtures(
        INTEG_DIR / "fixtures" / "eval_cases.json",
        lambda case: client.submit_plan(case["account_id"], case["proposed_payment"], case["frequency"]),
    )
    assert report["total"] == 8
    assert report["baseline_matched"] == 2
    assert report["adapter_matched"] == 8
