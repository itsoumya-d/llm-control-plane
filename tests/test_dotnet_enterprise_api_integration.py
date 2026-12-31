"""Integration tests for llm-control-plane + dotnet-enterprise-api REST adapter."""
from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path
from typing import Any, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = REPO_ROOT / "integrations" / "dotnet-enterprise-api" / "adapter.py"
FIXTURE_PATH = REPO_ROOT / "integrations" / "dotnet-enterprise-api" / "fixtures" / "dead_letters.json"

_spec = importlib.util.spec_from_file_location("dotnet_api_adapter", ADAPTER_PATH)
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dotnet_api_adapter"] = _mod
_spec.loader.exec_module(_mod)

DotnetBridgeError = _mod.DotnetBridgeError
DotnetEnterpriseApiClient = _mod.DotnetEnterpriseApiClient
gate_and_replay_dead_letters = _mod.gate_and_replay_dead_letters


def _serve(payload: Any, status: int = 200) -> tuple[http.server.ThreadingHTTPServer, str, List[str]]:
    replayed: List[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            replayed.extend(data.get("eventIds", []))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"replayed": len(replayed)}).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = srv.server_address
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{host}:{port}", replayed


def test_normal_batch_replays_only_approved_ids() -> None:
    events = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    srv, url, replayed = _serve(events)
    try:
        rep = gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"), dry_run=False)
        assert rep.events_in == 6
        assert rep.approved_ids == ("evt-001", "evt-002", "evt-003")
        assert rep.replayed_ids == ("evt-001", "evt-002", "evt-003")
        assert replayed == ["evt-001", "evt-002", "evt-003"]
        reasons = {q["id"]: q["reason"] for q in rep.quarantined}
        assert reasons["evt-004"] == "SECRET_LEAK_DETECTED"
        assert reasons["evt-005"].startswith("RUBRIC_FAILED:")
        assert reasons["evt-006"] == "MISSING_GATEWAY_OUTPUT"
        assert rep.conservation_ok is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_empty_dead_letters_skips_replay_post() -> None:
    srv, url, replayed = _serve([])
    try:
        rep = gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"), dry_run=False)
        assert rep.events_in == 0 and rep.approved_ids == () and replayed == []
        assert rep.conservation_ok is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_invalid_inputs_and_malformed_json_raise_typed_error() -> None:
    with pytest.raises(DotnetBridgeError):
        DotnetEnterpriseApiClient("ftp://invalid", "k")
    with pytest.raises(DotnetBridgeError):
        DotnetEnterpriseApiClient("http://127.0.0.1:1", "")
    srv, url, _ = _serve(b"{not-json")
    try:
        with pytest.raises(DotnetBridgeError) as exc:
            gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"))
        assert exc.value.code == "MALFORMED_RESPONSE"
    finally:
        srv.shutdown()
        srv.server_close()


def test_boundary_max_replay_batch_caps_approved() -> None:
    events = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    srv, url, replayed = _serve(events)
    try:
        rep = gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"), max_replay_batch=2, dry_run=False)
        assert rep.approved_ids == ("evt-001", "evt-002")
        assert replayed == ["evt-001", "evt-002"]
        assert any(q["reason"] == "BATCH_CAP_EXCEEDED:2" for q in rep.quarantined)
        assert rep.conservation_ok is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_upstream_http_error_raises_api_error() -> None:
    srv, url, _ = _serve({"error": "boom"}, status=500)
    try:
        with pytest.raises(DotnetBridgeError) as exc:
            gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"))
        assert exc.value.code == "API_ERROR"
    finally:
        srv.shutdown()
        srv.server_close()


def test_dry_run_never_posts_and_redacts_secrets() -> None:
    events = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    srv, url, replayed = _serve(events)
    try:
        rep = gate_and_replay_dead_letters(DotnetEnterpriseApiClient(url, "k"), dry_run=True)
        assert rep.dry_run is True and rep.replayed_ids == () and replayed == []
        sec = next(q for q in rep.quarantined if q["id"] == "evt-004")
        assert "secret12345678" not in sec["lastError"] and "[REDACTED]" in sec["lastError"]
    finally:
        srv.shutdown()
        srv.server_close()
