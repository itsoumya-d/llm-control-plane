#!/usr/bin/env python3
"""End-to-end runnable example pairing llm-control-plane with document-control-api."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_ADAPTER_PATH = Path(__file__).resolve().parent / "adapter.py"
_SPEC = importlib.util.spec_from_file_location("doc_control_api_adapter", _ADAPTER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)
DocumentControlClient = _MOD.DocumentControlClient
evaluate_doc_rag_suite = _MOD.evaluate_doc_rag_suite

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _score_doc(doc: Dict[str, Any], q_toks: set[str]) -> float:
    text = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
    if not q_toks:
        return 0.0
    matched = sum(1 for tok in q_toks if tok in text)
    bonus = 0.05 if doc.get("approvable", False) else 0.0
    return round(matched / len(q_toks) + bonus, 4)


def _start_contract_stub(documents: List[Dict[str, Any]]) -> tuple[ThreadingHTTPServer, str]:
    by_id = {str(d["docId"]): d for d in documents}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok"})
                return
            if self.path.startswith("/documents/") and self.path.endswith("/approval"):
                doc_id = self.path.split("/")[2]
                doc = by_id.get(doc_id)
                if doc is None:
                    self._send(404, {"error": "Document not found"})
                    return
                approvable = bool(doc.get("approvable", False))
                self._send(
                    200,
                    {
                        "documentId": doc_id,
                        "approvable": approvable,
                        "reason": "approved" if approvable else "draft_or_deprecated",
                    },
                )
                return
            self._send(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/retrieval/search":
                self._send(404, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            q_toks = set(_TOKEN_RE.findall(str(body.get("query", "")).lower()))
            top_k = int(body.get("topK", 3))
            ranked = []
            for doc in body.get("documents", []):
                sc = _score_doc(doc, q_toks)
                if sc > 0:
                    ranked.append({**doc, "score": sc})
            ranked.sort(key=lambda item: float(item["score"]), reverse=True)
            self._send(200, {"hits": ranked[:top_k]})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run end-to-end llm-control-plane + document-control-api suite."
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Optional live document-control-api URL; starts local HTTP contract server if omitted.",
    )
    parser.add_argument(
        "--fixture",
        default=str(Path(__file__).resolve().parent / "fixtures" / "doc_rag_eval.json"),
        help="Path to judged eval fixture JSON.",
    )
    args = parser.parse_args(argv)
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))

    srv: ThreadingHTTPServer | None = None
    url = (args.base_url or "").strip()
    if not url:
        srv, url = _start_contract_stub(list(fixture["documents"]))
    try:
        summary = evaluate_doc_rag_suite(fixture, DocumentControlClient(url))
        print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    finally:
        if srv is not None:
            srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
