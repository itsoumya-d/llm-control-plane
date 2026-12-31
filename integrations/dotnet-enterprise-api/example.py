"""Runnable end-to-end example combining llm-control-plane with dotnet-enterprise-api."""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading
from pathlib import Path
from typing import Any, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapter import DotnetEnterpriseApiClient, gate_and_replay_dead_letters  # noqa: E402


def _start_stub(fixture_path: Path) -> tuple[http.server.ThreadingHTTPServer, str, List[str]]:
    events = json.loads(fixture_path.read_text(encoding="utf-8"))
    replayed: List[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/integrations/events/dead-letters":
                body = json.dumps(events).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/api/integrations/events/dead-letters/replay":
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                replayed.extend(payload.get("eventIds", []))
                body = json.dumps({"replayed": len(replayed)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{port}", replayed


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate dotnet-enterprise-api dead-letter replays.")
    parser.add_argument("--api-url", default="", help="Optional live dotnet-enterprise-api URL.")
    parser.add_argument("--api-key", default="dev-key", help="API key header value.")
    parser.add_argument("--apply", action="store_true", help="Issue POST replay for approved IDs.")
    args = parser.parse_args()

    fixture = Path(__file__).parent / "fixtures" / "dead_letters.json"
    server = None
    try:
        if args.api_url:
            base_url = args.api_url
        else:
            server, base_url, _ = _start_stub(fixture)
        client = DotnetEnterpriseApiClient(base_url, args.api_key)
        report = gate_and_replay_dead_letters(client, dry_run=not args.apply)
        print(json.dumps({
            "events_in": report.events_in,
            "approved_ids": list(report.approved_ids),
            "replayed_ids": list(report.replayed_ids),
            "quarantined": list(report.quarantined),
            "dry_run": report.dry_run,
            "conservation_ok": report.conservation_ok,
        }, indent=2))
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
