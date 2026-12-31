"""Runnable end-to-end fixture example combining llm-control-plane and intercoll-repayment-ops."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("repayment_ops_adapter", HERE / "adapter.py")
assert SPEC and SPEC.loader
_mod = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = _mod
SPEC.loader.exec_module(_mod)

ACCOUNTS: Dict[str, Dict[str, Any]] = {
    "DM-1042": {"id": "DM-1042", "monthlyIncome": 980, "monthlyExpenses": 720, "hardship": "None"},
    "DM-3311": {"id": "DM-3311", "monthlyIncome": 1500, "monthlyExpenses": 1100, "hardship": "BreathingSpace"},
}


def make_handler(audit: List[Dict[str, Any]]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, body: Any) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/api/audit":
                self._send(200, audit)
            elif self.path.startswith("/api/accounts/"):
                acct_id = self.path.removeprefix("/api/accounts/")
                acct = ACCOUNTS.get(acct_id)
                self._send(200, acct) if acct else self._send(404, {"error": "not found"})
            else:
                self._send(404, {"error": "unknown route"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.startswith("/api/accounts/") and "/plan" in self.path:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                acct_id = self.path.split("/")[3]
                audit.append({"accountId": acct_id, "event": "plan.created", "payload": payload})
                self._send(200, {"accountId": acct_id, "scheduledPayment": payload.get("proposedPayment")})
            else:
                self._send(404, {"error": "unknown route"})

    return Handler


def main() -> None:
    audit: List[Dict[str, Any]] = []
    server = HTTPServer(("127.0.0.1", 0), make_handler(audit))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = _mod.RepaymentOpsClient(f"http://127.0.0.1:{server.server_port}")
        report = _mod.evaluate_fixtures(
            HERE / "fixtures" / "eval_cases.json",
            lambda case: client.submit_plan(case["account_id"], case["proposed_payment"], case["frequency"]),
        )
        print(json.dumps(report, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
